#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>

#include <mma.h>

#include "core/util.h"
#include "kernels/bnkv.h"
#include "kernels/cutlass_opt.cuh"
#include "kernels/qsa.h"
#include "kernels/kvq.cuh"
#include "kernels/ops.h"

namespace bnk {

__device__ __forceinline__ float qsa_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float qsa_block_sum(float v, float * sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = qsa_warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = threadIdx.x < nw ? sh[threadIdx.x] : 0.f;
    if (wid == 0) v = qsa_warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}
__device__ __forceinline__ float qsa_sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }

// NeoX rotation of x[0..n_rot) in shared memory at cell `cell` (its M-RoPE position); thread i owns element i
__device__ __forceinline__ float qsa_rope(const float * x, int i, int n_rot, float base, int cell, const MRope & mr) {
    if (i >= n_rot) return x[i];
    const int half = n_rot / 2;
    const int p = i < half ? i : i - half;
    const float theta = mrope_pos(mr, cell, p) * powf(base, -2.f * p / n_rot);
    float sn, cs;
    sincosf(theta, &sn, &cs);
    return i < half ? x[i] * cs - x[i + half] * sn : x[i] * cs + x[i - half] * sn;
}

// ------------------------------------------------------------------------------------------- keys
__global__ void qsa_store_k(const float * k, half * kraw, int id, const int * pos0p) {
    const int t = blockIdx.x;
    const int pos = *pos0p + t;
    for (int i = threadIdx.x; i < id; i += blockDim.x) kraw[(int64_t) pos * id + i] = __float2half(k[(int64_t) t * id + i]);
}
void qsa_store_keys(const float * k, half * kraw, int T, int id, const int * pos0, cudaStream_t s) {
    qsa_store_k<<<T, 128, 0, s>>>(k, kraw, id, pos0);
}

// grid: candidate blocks [floor(pos0/r), floor(pos0/r) + gridDim.x); the ones ending inside the window pool
__global__ void qsa_pool_k(const half * kraw, const float * k_norm, float * pooled, int T, int id, int r, int n_rot,
                           float base, float eps, const int * pos0p, MRope mr) {
    __shared__ float sh[32];
    __shared__ float x[512];
    const int pos0 = *pos0p;
    const int b = pos0 / r + blockIdx.x;
    const int end = b * r + r - 1;
    if (end < pos0 || end > pos0 + T - 1) return;
    const int i = threadIdx.x;
    float m = 0.f;
    if (i < id) {
        for (int j = 0; j < r; ++j) m += __half2float(kraw[(int64_t) (b * r + j) * id + i]);
        m /= r;
    }
    const float ss = qsa_block_sum(i < id ? m * m : 0.f, sh);
    if (i < id) x[i] = m * rsqrtf(ss / id + eps) * k_norm[i];
    __syncthreads();
    if (i < id) pooled[(int64_t) b * id + i] = qsa_rope(x, i, n_rot, base, b * r, mr);
}
void qsa_pool(const half * kraw, const float * k_norm, float * pooled, int T, const QsaShape & sh, const int * pos0,
              cudaStream_t s, const MRope & mr) {
    qsa_pool_k<<<T / sh.ratio + 2, 128, 0, s>>>(kraw, k_norm, pooled, T, sh.id, sh.ratio, sh.n_rot, sh.rope_base,
                                                sh.eps, pos0, mr);
}

// grid (T, ih), id threads
__global__ void qsa_q_k(float * q, const float * q_norm, int ih, int id, int n_rot, float base, float eps,
                        const int * pos0p, MRope mr) {
    __shared__ float sh[32];
    __shared__ float x[512];
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float * qp = q + ((int64_t) t * ih + h) * id;
    const float v = i < id ? qp[i] : 0.f;
    const float ss = qsa_block_sum(v * v, sh);
    if (i < id) x[i] = v * rsqrtf(ss / id + eps) * q_norm[i];
    __syncthreads();
    if (i < id) qp[i] = qsa_rope(x, i, n_rot, base, *pos0p + t, mr);
}
void qsa_queries(float * q, const float * q_norm, int T, const QsaShape & sh, const int * pos0, cudaStream_t s,
                 const MRope & mr) {
    qsa_q_k<<<dim3(T, sh.ih), 128, 0, s>>>(q, q_norm, sh.ih, sh.id, sh.n_rot, sh.rope_base, sh.eps, pos0, mr);
}

// ------------------------------------------------------------------------------------------- selection
// grid (blocks of 256 candidate blocks, T): score[t][b] = sum_h relu(q[t][h] . pooled[b])
__global__ void qsa_score_k(const float * q, const float * pooled, float * scores, int max_blocks, int ih, int id,
                            int r, int dense_cells, const int * pos0p, int t_off) {
    extern __shared__ float qs[];  // ih * id
    const int t = blockIdx.y;
    const int qpos = *pos0p + t_off + t;
    if (qpos + 1 <= dense_cells) return;
    const int nb = (qpos + 1) / r;  // complete blocks before the tail
    for (int i = threadIdx.x; i < ih * id; i += blockDim.x) qs[i] = q[(int64_t) t * ih * id + i];
    __syncthreads();
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float4 * kp = (const float4 *) (pooled + (int64_t) b * id);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < id / 4; ++i) {
        const float4 kv = __ldg(kp + i);
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h < ih) {
                const float * qh = qs + h * id + 4 * i;
                acc[h] += qh[0] * kv.x + qh[1] * kv.y + qh[2] * kv.z + qh[3] * kv.w;
            }
        }
    }
    float sc = 0.f;
#pragma unroll
    for (int h = 0; h < 8; ++h)
        if (h < ih) sc += fmaxf(acc[h], 0.f);
    scores[(int64_t) t * max_blocks + b] = sc;
}

// one block (1024 threads) per t: radix select of the top K scores (non-negative floats compare as uints)
__global__ void qsa_topk_k(const float * scores, int max_blocks, int32_t * sel, int32_t * n_sel, int K, int r,
                           int dense_cells, const int * pos0p, int t_off) {
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    const int t = blockIdx.x;
    const int qpos = *pos0p + t_off + t;
    int32_t * out = sel + (int64_t) t * K;
    if (qpos + 1 <= dense_cells) {
        if (threadIdx.x == 0) n_sel[t] = 0;
        return;
    }
    const int nb = (qpos + 1) / r;
    const unsigned * sc = (const unsigned *) (scores + (int64_t) t * max_blocks);
    if (nb <= K) {
        for (int b = threadIdx.x; b < nb; b += blockDim.x) out[b] = b;
        if (threadIdx.x == 0) n_sel[t] = nb;
        return;
    }
    // find the K-th largest key: digits from the top
    unsigned prefix = 0, mask = 0;
    unsigned want = K;  // how many still to take from elements matching the prefix
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < nb; b += blockDim.x) {
            const unsigned v = sc[b];
            if ((v & mask) == prefix) atomicAdd(&hist[(v >> shift) & 255], 1u);
        }
        __syncthreads();
        // the digit d whose bin holds the want-th largest: warp 0, each lane summing 8 bins from the top, then
        // a suffix scan across lanes (the same d and remainder the serial walk from 255 down finds)
        if (threadIdx.x < 32) {
            const int lane = threadIdx.x;
            const int hi = 255 - 8 * lane;   // this lane's bins: hi, hi-1, ..., hi-7
            unsigned own = 0;
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned incl = own;   // sum over lanes 0..lane (bins from 255 down to hi-7)
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffff, incl, o);
                if (lane >= o) incl += v;
            }
            const unsigned before = incl - own;
            const bool here = before < want && incl >= want;
            const unsigned who = __ballot_sync(0xffffffff, here);
            if (who) {
                if (lane == __ffs(who) - 1) {
                    unsigned acc = before;
                    int d = hi;
                    for (int i = 0; i < 8 && d > 0; ++i, --d) {
                        if (acc + hist[d] >= want) break;
                        acc += hist[d];
                    }
                    prefix_s = prefix | ((unsigned) d << shift);
                    want_s = want - acc;
                }
            } else if (lane == 31) {   // fewer than want in all: the serial walk stops at d = 0
                prefix_s = prefix;
                want_s = want - (incl - hist[0]);
            }
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix is the K-th largest value: take everything above it and the first `want` equal ones, in block order
    // (each thread scans a contiguous range; a block-wide exclusive scan places its picks)
    __shared__ int sa[1024], se[1024];
    const int per = (nb + blockDim.x - 1) / blockDim.x;
    const int b0 = threadIdx.x * per, b1 = min(nb, b0 + per);
    int na = 0, ne = 0;
    for (int b = b0; b < b1; ++b) {
        const unsigned v = sc[b];
        na += v > prefix;
        ne += v == prefix;
    }
    sa[threadIdx.x] = na;
    se[threadIdx.x] = ne;
    __syncthreads();
    {   // exclusive block scans of (sa, se): warps scan with shuffles, then the warp totals
        __shared__ int wa[32], we[32];
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        int a = sa[threadIdx.x], e = se[threadIdx.x];
        for (int o = 1; o < 32; o <<= 1) {
            const int va = __shfl_up_sync(0xffffffff, a, o), ve = __shfl_up_sync(0xffffffff, e, o);
            if (lane >= o) { a += va; e += ve; }
        }
        if (lane == 31) { wa[wid] = a; we[wid] = e; }
        __syncthreads();
        if (wid == 0) {
            const int nw = blockDim.x >> 5;
            int x = lane < nw ? wa[lane] : 0, y = lane < nw ? we[lane] : 0;
            for (int o = 1; o < 32; o <<= 1) {
                const int vx = __shfl_up_sync(0xffffffff, x, o), vy = __shfl_up_sync(0xffffffff, y, o);
                if (lane >= o) { x += vx; y += vy; }
            }
            if (lane < nw) { wa[lane] = x; we[lane] = y; }
        }
        __syncthreads();
        const int ba = wid ? wa[wid - 1] : 0, be = wid ? we[wid - 1] : 0;
        const int ia = a - sa[threadIdx.x], ie = e - se[threadIdx.x];   // exclusive within the warp
        __syncthreads();
        sa[threadIdx.x] = ba + ia;
        se[threadIdx.x] = be + ie;
    }
    __syncthreads();
    // slot of a pick = (#above before it) + min(#equal before it, want): block order, equal ones past `want` dropped
    int ia = sa[threadIdx.x], ie = se[threadIdx.x];
    for (int b = b0; b < b1; ++b) {
        const unsigned v = sc[b];
        if (v > prefix) {
            out[ia + min(ie, (int) want)] = b;
            ++ia;
        } else if (v == prefix) {
            if (ie < (int) want) out[ia + ie] = b;
            ++ie;
        }
    }
    if (threadIdx.x == 0) n_sel[t] = K;
}

// Prompt rows: the same scores as a register-tiled fp32 product over 64 query rows x 64 blocks, the indexer heads'
// relu summed in the epilogue. Each pooled key is read once per 64 queries instead of once per query.
// 256 threads, each owning a 4 x 4 patch of the tile.
namespace cutlass_opt {
__global__ void __launch_bounds__(256) qsa_score_tiled_k(const float * __restrict__ q, const float * __restrict__ pooled,
                                                         float * __restrict__ scores, int T, int max_blocks, int ih,
                                                         int id, int r, int dense_cells, const int * pos0p, int t_off) {
    constexpr int TM = 64, TN = 64, TK = 32;
    __shared__ float Qs[TK][TM + 4];
    __shared__ float Ps[TK][TN + 4];
    const int pos0 = *pos0p + t_off;
    const int m0 = blockIdx.y * TM, b0 = blockIdx.x * TN;
    const int last = min(T, m0 + TM) - 1;
    if (last < 0 || b0 >= (pos0 + last + 1) / r) return;  // no row of this tile reaches these blocks
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    float sum[4][4] = {};
    for (int h = 0; h < ih; ++h) {
        float acc[4][4] = {};
        for (int k0 = 0; k0 < id; k0 += TK) {
            for (int i = threadIdx.x; i < TM * TK; i += 256) {
                const int m = i / TK, kk = i % TK, t = m0 + m;
                Qs[kk][m] = t < T ? q[((int64_t) t * ih + h) * id + k0 + kk] : 0.f;
            }
            for (int i = threadIdx.x; i < TN * TK; i += 256) {
                const int n = i / TK, kk = i % TK, b = b0 + n;
                Ps[kk][n] = b < max_blocks ? pooled[(int64_t) b * id + k0 + kk] : 0.f;
            }
            __syncthreads();
#pragma unroll 8
            for (int kk = 0; kk < TK; ++kk) {
                const float4 a = *(const float4 *) &Qs[kk][ty * 4];
                const float4 b = *(const float4 *) &Ps[kk][tx * 4];
                const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) sum[i][j] += fmaxf(acc[i][j], 0.f);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = m0 + ty * 4 + i;
        if (t >= T) continue;
        const int qpos = pos0 + t;
        if (qpos + 1 <= dense_cells) continue;
        const int nb = (qpos + 1) / r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = b0 + tx * 4 + j;
            if (b < nb) scores[(int64_t) t * max_blocks + b] = sum[i][j];
        }
    }
}
}  // namespace cutlass_opt
using cutlass_opt::qsa_score_tiled_k;

// A decode window (TT <= 8 rows, 4 indexer heads): each thread owns one pooled key and reads it once, 32 dims at a
// time, accumulating every row x head of the window in registers; the queries sit in shared memory (broadcast).
// Summation order per (row, head) is the per-row kernel's, so scores are bit-identical to it.
template <int TT>
__global__ void __launch_bounds__(256) qsa_score_win_k(const float * __restrict__ q, const float * __restrict__ pooled,
                                                       float * __restrict__ scores, int max_blocks, int id, int r,
                                                       int dense_cells, const int * pos0p, int t_off) {
    constexpr int IH = 4;
    extern __shared__ float qs[];   // [TT][IH][id]
    const int pos0 = *pos0p + t_off;
    const int nb = (pos0 + TT) / r;  // the last row's complete blocks
    if ((int) (blockIdx.x * blockDim.x) >= nb) return;
    for (int i = threadIdx.x; i < TT * IH * id; i += blockDim.x) qs[i] = q[i];
    __syncthreads();
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    float acc[TT][IH];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int h = 0; h < IH; ++h) acc[t][h] = 0.f;
    const float4 * kp = (const float4 *) (pooled + (size_t) b * id);
    for (int c = 0; c < id / 4; c += 8) {
        float4 kv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) kv[u] = __ldg(kp + c + u);
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                const float4 * qq = (const float4 *) (qs + ((size_t) t * IH + h) * id) + c;
                float a = acc[t][h];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 qv = qq[u];
                    a += qv.x * kv[u].x + qv.y * kv[u].y + qv.z * kv[u].z + qv.w * kv[u].w;
                }
                acc[t][h] = a;
            }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const int qpos = pos0 + t;
        if (qpos + 1 <= dense_cells || b >= (qpos + 1) / r) continue;
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < IH; ++h) sc += fmaxf(acc[t][h], 0.f);
        scores[(size_t) t * max_blocks + b] = sc;
    }
}

// Coalesced 1-warp-per-pooled-block decode scorer (id == 128, ih == 4):
// Each lane l in [0..31] reads 1 contiguous float4 (pooled[b*128 + l*4]), giving 100% coalesced 512-byte
// transactions across the warp instead of 512-byte strided per-thread loads. 8 warps/block = 8 blocks/CTA.
template <int TT>
__global__ void __launch_bounds__(256) qsa_score_win_warp_k(const float * __restrict__ q,
                                                            const float * __restrict__ pooled,
                                                            float * __restrict__ scores, int max_blocks, int r,
                                                            int dense_cells, const int * pos0p, int t_off) {
    constexpr int IH = 4, ID = 128;
    __shared__ float qs[TT * IH * ID];
    const int pos0 = *pos0p + t_off;
    const int nb = (pos0 + TT) / r;
    if (blockIdx.x * 8 >= nb) return;
    for (int i = threadIdx.x; i < TT * IH * ID / 4; i += 256)
        ((float4 *) qs)[i] = __ldg((const float4 *) q + i);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int stride = gridDim.x * 8;
    for (int b0 = blockIdx.x * 8; b0 < nb; b0 += stride) {
        const int b = b0 + warp;
        if (b >= nb) break;
        const float4 kv = __ldg((const float4 *) (pooled + (size_t) b * ID) + lane);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const int qpos = pos0 + t;
            if (qpos + 1 <= dense_cells || b >= (qpos + 1) / r) continue;
            float sc = 0.f;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                const float4 qv = ((const float4 *) (qs + (t * IH + h) * ID))[lane];
                const float d = qsa_warp_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w);
                sc += fmaxf(d, 0.f);
            }
            if (lane == 0) scores[(size_t) t * max_blocks + b] = sc;
        }
    }
}

template <int TT>
static void score_win(const float * q, const float * pooled, float * scores, int max_blocks, const QsaShape & sh,
                      const int * pos0, int t_off, cudaStream_t s) {
    static const bool old_win = getenv("BNK_QSA_SCORE_WIN_OLD") && atoi(getenv("BNK_QSA_SCORE_WIN_OLD")) != 0;
    if (!old_win && sh.id == 128) {
        // Persistent grid cap: avoids launching 32,769 empty CTAs at 1M max_ctx on short contexts (CUDA-graph safe).
        const int grid = std::min((max_blocks + 7) / 8, 288);
        qsa_score_win_warp_k<TT><<<grid, 256, 0, s>>>(
            q, pooled, scores, max_blocks, sh.ratio, sh.dense_cells(), pos0, t_off);
        return;
    }
    qsa_score_win_k<TT><<<(max_blocks + 255) / 256, 256, TT * 4 * sh.id * sizeof(float), s>>>(
        q, pooled, scores, max_blocks, sh.id, sh.ratio, sh.dense_cells(), pos0, t_off);
}

// Prompt rows on FP16 Tensor Cores (wmma 16x16x16, FP32 accumulators): loads each 64 x id tile of pooled keys
// ONCE (instead of ih=4 times in the FP32 kernel) and computes sum_h relu(q[t][h] . pooled[b]) over 64 x 64 tiles.
// 8 warps (256 threads): 4x4 grid of 16x16 tiles, 2 tiles per warp.
__global__ void __launch_bounds__(256, 2) qsa_score_tiled_tc_k(const float * __restrict__ q,
                                                               const float * __restrict__ pooled,
                                                               float * __restrict__ scores, int T, int max_blocks,
                                                               int ih, int id, int r, int dense_cells,
                                                               const int * pos0p, int t_off) {
    using namespace nvcuda;
    constexpr int TM = 64, TN = 64, TK = 128, LD = TK + 8;   // 136 halfs = 68 words
    __shared__ __align__(16) half Ps[TN * LD];               // 64 x 136 x 2 = 17,408 B (loaded ONCE)
    __shared__ __align__(16) half Qs[TM * LD];               // 64 x 136 x 2 = 17,408 B (reused per head)
    __shared__ __align__(16) float Wtmp[8][256];             // 8 warps x 16x16 = 8,192 B (total 43,008 B)
    const int pos0 = *pos0p + t_off;
    const int m0 = blockIdx.y * TM, b0 = blockIdx.x * TN;
    const int last = min(T, m0 + TM) - 1;
    if (last < 0 || b0 >= (pos0 + last + 1) / r) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // Load pooled[b0..b0+63][0..id-1] ONCE via float4 -> half2
    const int id4 = id / 4;
    for (int i = tid; i < TN * id4; i += 256) {
        const int n = i / id4, k4 = i % id4, b = b0 + n;
        half * dst = Ps + n * LD + k4 * 4;
        if (b < max_blocks) {
            const float4 fv = __ldg((const float4 *) (pooled + (int64_t) b * id + k4 * 4));
            *(half2 *) (dst) = __floats2half2_rn(fv.x, fv.y);
            *(half2 *) (dst + 2) = __floats2half2_rn(fv.z, fv.w);
        } else {
            *(uint2 *) dst = make_uint2(0u, 0u);
        }
    }
    // Each warp owns 2 of the 16 (4x4) 16x16 output tiles: (mt, nt) for p in {0, 1}
    // Keep accumulated sum across heads in registers (256 / 32 = 8 floats per tile x 2 tiles = 16 floats/thread)
    float sum[2][8];
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int e = 0; e < 8; ++e) sum[p][e] = 0.f;
    for (int h = 0; h < ih; ++h) {
        for (int i = tid; i < TM * id4; i += 256) {
            const int m = i / id4, k4 = i % id4, t = m0 + m;
            half * dst = Qs + m * LD + k4 * 4;
            if (t < T) {
                const float4 fv = __ldg((const float4 *) (q + ((int64_t) t * ih + h) * id + k4 * 4));
                *(half2 *) (dst) = __floats2half2_rn(fv.x, fv.y);
                *(half2 *) (dst + 2) = __floats2half2_rn(fv.z, fv.w);
            } else {
                *(uint2 *) dst = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tile = warp * 2 + p;
            const int mt = tile >> 2, nt = tile & 3;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.f);
#pragma unroll
            for (int k0 = 0; k0 < TK; k0 += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                wmma::load_matrix_sync(af, Qs + mt * 16 * LD + k0, LD);
                wmma::load_matrix_sync(bf, Ps + nt * 16 * LD + k0, LD);
                wmma::mma_sync(acc, af, bf, acc);
            }
            wmma::store_matrix_sync(Wtmp[warp], acc, 16, wmma::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int e = 0; e < 8; ++e) sum[p][e] += fmaxf(Wtmp[warp][e * 32 + lane], 0.f);
            __syncwarp();
        }
        __syncthreads();
    }
    // Store the 2 tiles per warp directly to global scores
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int tile = warp * 2 + p;
        const int mt = tile >> 2, nt = tile & 3;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int idx = e * 32 + lane;
            const int t = m0 + mt * 16 + (idx >> 4);
            const int b = b0 + nt * 16 + (idx & 15);
            if (t < T) {
                const int qpos = pos0 + t;
                if (qpos + 1 > dense_cells && b < (qpos + 1) / r)
                    scores[(int64_t) t * max_blocks + b] = sum[p][e];
            }
        }
    }
}

void qsa_select(const float * q, const float * pooled, float * scores, int max_blocks, int32_t * sel, int32_t * n_sel,
                int T, const QsaShape & sh, const int * pos0, int t_off, cudaStream_t s) {
    static const bool old = getenv("BNK_QSA_OLD") != nullptr;
    // BNK_QSA_SCORE_TC=1 (opt-in, mirroring BNK_DS_INDEX_TC=1): FP16 Tensor-Core prompt scorer (+3.5% at 64K);
    // default 0 keeps bit-identical FP32 top-K block selection.
    static const bool score_tc = getenv("BNK_QSA_SCORE_TC") && atoi(getenv("BNK_QSA_SCORE_TC")) != 0;
    if (T > 8 && sh.id == 128 && score_tc && !old) {
        static bool attr[8] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (!attr[dev & 7]) {
            cudaFuncSetAttribute(qsa_score_tiled_tc_k, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            attr[dev & 7] = true;
        }
        qsa_score_tiled_tc_k<<<dim3((max_blocks + 63) / 64, (T + 63) / 64), 256, 0, s>>>(
            q, pooled, scores, T, max_blocks, sh.ih, sh.id, sh.ratio, sh.dense_cells(), pos0, t_off);
    } else if (T > 8 && sh.id % 32 == 0 && !old)  // prompt rows: tiled fp32
        qsa_score_tiled_k<<<dim3((max_blocks + 63) / 64, (T + 63) / 64), 256, 0, s>>>(
            q, pooled, scores, T, max_blocks, sh.ih, sh.id, sh.ratio, sh.dense_cells(), pos0, t_off);
    else if (!old && !getenv("BNK_QSA_NOWIN") && sh.ih == 4 && sh.id % 32 == 0 && T <= 8) {   // a decode window
        switch (T) {
            case 1: score_win<1>(q, pooled, scores, max_blocks, sh, pos0, t_off, s); break;
            case 2: score_win<2>(q, pooled, scores, max_blocks, sh, pos0, t_off, s); break;
            case 3: score_win<3>(q, pooled, scores, max_blocks, sh, pos0, t_off, s); break;
            case 4: score_win<4>(q, pooled, scores, max_blocks, sh, pos0, t_off, s); break;
            case 5: score_win<5>(q, pooled, scores, max_blocks, sh, pos0, t_off, s); break;
            case 6: score_win<6>(q, pooled, scores, max_blocks, sh, pos0, t_off, s); break;
            case 7: score_win<7>(q, pooled, scores, max_blocks, sh, pos0, t_off, s); break;
            default: score_win<8>(q, pooled, scores, max_blocks, sh, pos0, t_off, s); break;
        }
    } else
        qsa_score_k<<<dim3((max_blocks + 255) / 256, T), 256, sh.ih * sh.id * sizeof(float), s>>>(
            q, pooled, scores, max_blocks, sh.ih, sh.id, sh.ratio, sh.dense_cells(), pos0, t_off);
    qsa_topk_k<<<T, 1024, 0, s>>>(scores, max_blocks, sel, n_sel, sh.top_blocks, sh.ratio, sh.dense_cells(), pos0,
                                  t_off);
}

// ------------------------------------------------------------------------------------------- attention
// key i of row t: dense rows walk cells 0..q; sparse rows the selected blocks' cells, then the tail
__device__ __forceinline__ int qsa_cell(int i, const int32_t * sel, int nsel, int r, int tail_start) {
    const int nsc = nsel * r;
    return i < nsc ? sel[i / r] * r + i % r : tail_start + (i - nsc);
}

constexpr int kQsaSplits = 64;

template <int Q8>
__global__ void qsa_attn_partial_k(const float * q, const half * kc, const half * vc, const int32_t * sel,
                                   const int32_t * n_sel, int H, int Hkv, int D, int r, int K, const int * pos0p,
                                   float scale, float * part_o, float * part_ml, int nsplit) {
    const int th = blockIdx.x;
    const int t = th / H, h = th % H;
    const int hk = h / (H / Hkv);
    const int split = blockIdx.y;
    const int qpos = *pos0p + t;
    const int ns = n_sel[t];
    const int tail_start = (qpos + 1) / r * r;
    const int n_keys = ns == 0 ? qpos + 1 : ns * r + (qpos + 1 - tail_start);
    const int kps = max(64, (n_keys + nsplit - 1) / nsplit);
    const int k0 = split * kps, k1 = min(n_keys, k0 + kps);
    if (k0 >= k1) {
        if (threadIdx.x == 0) {
            part_ml[((int64_t) th * nsplit + split) * 2 + 0] = -FLT_MAX;
            part_ml[((int64_t) th * nsplit + split) * 2 + 1] = 0.f;
        }
        return;
    }
    const int32_t * sl = sel + (int64_t) t * K;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float qv[8];
    const float * qp = q + ((int64_t) t * H + h) * D + lane * 8;
#pragma unroll
    for (int d = 0; d < 8; ++d) qv[d] = qp[d] * scale;
    float m = -FLT_MAX, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = k0 + w; i < k1; i += 8) {
        const int key = ns == 0 ? i : qsa_cell(i, sl, ns, r, tail_start);
        const uint4 kraw = kv_load8<Q8>(kc, (int64_t) key * Hkv + hk, D, lane * 8);
        const half2 * k2 = (const half2 *) &kraw;
        float sdot = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float2 f = __half22float2(k2[d]);
            sdot += qv[2 * d] * f.x + qv[2 * d + 1] * f.y;
        }
        sdot = qsa_warp_sum(sdot);
        const float mn = fmaxf(m, sdot);
        const float corr = __expf(m - mn), p = __expf(sdot - mn);
        l = l * corr + p;
        const uint4 vraw = kv_load8<Q8>(vc, (int64_t) key * Hkv + hk, D, lane * 8);
        const half2 * v2 = (const half2 *) &vraw;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float2 f = __half22float2(v2[d]);
            acc[2 * d] = acc[2 * d] * corr + p * f.x;
            acc[2 * d + 1] = acc[2 * d + 1] * corr + p * f.y;
        }
        m = mn;
    }
    __shared__ float sm[8], slr[8], so[8][256];
    if (lane == 0) { sm[w] = m; slr[w] = l; }
#pragma unroll
    for (int d = 0; d < 8; ++d) so[w][lane * 8 + d] = acc[d];
    __syncthreads();
    if (w == 0) {
        float M = -FLT_MAX;
        for (int i = 0; i < 8; ++i) M = fmaxf(M, sm[i]);
        float L = 0.f, o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < 8; ++i) {
            if (slr[i] == 0.f) continue;
            const float c = __expf(sm[i] - M);
            L += slr[i] * c;
#pragma unroll
            for (int d = 0; d < 8; ++d) o[d] += so[i][lane * 8 + d] * c;
        }
        float * po = part_o + ((int64_t) th * nsplit + split) * D + lane * 8;
#pragma unroll
        for (int d = 0; d < 8; ++d) po[d] = o[d];
        if (lane == 0) {
            part_ml[((int64_t) th * nsplit + split) * 2 + 0] = M;
            part_ml[((int64_t) th * nsplit + split) * 2 + 1] = L;
        }
    }
}

__global__ void qsa_attn_combine_k(const float * part_o, const float * part_ml, const float * qfull, float * out, int H,
                                   int D, int nsplit) {
    const int th = blockIdx.x;
    const int t = th / H, h = th % H;
    const int i = threadIdx.x;
    float M = -FLT_MAX;
    for (int s = 0; s < nsplit; ++s)
        if (part_ml[((int64_t) th * nsplit + s) * 2 + 1] > 0.f) M = fmaxf(M, part_ml[((int64_t) th * nsplit + s) * 2]);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float l = part_ml[((int64_t) th * nsplit + s) * 2 + 1];
        if (l == 0.f) continue;
        const float c = __expf(part_ml[((int64_t) th * nsplit + s) * 2] - M);
        L += l * c;
        o += part_o[((int64_t) th * nsplit + s) * D + i] * c;
    }
    const float gate = qfull[((int64_t) t * H + h) * 2 * D + D + i];
    out[((int64_t) t * H + h) * D + i] = (o / L) * qsa_sigmoid(gate);
}

// GQA-packed QSA decode partial attention for G = H / Hkv == 8 (Qwen4-35B-A3B):
// One block (8 warps = 256 threads) per (t, hk, split) computes ALL 8 query heads sharing KV head hk together,
// loading each gathered K/V row ONCE from HBM into SMEM (8 KB) instead of 8 separate times (8x less KV HBM traffic!).
// Each warp w owns Q head hk * 8 + w directly (zero inter-warp reduction needed).
template <int Q8>
__global__ void __launch_bounds__(256) qsa_attn_partial_gqa_k(const float * __restrict__ q, const half * __restrict__ kc,
                                                              const half * __restrict__ vc, const int32_t * __restrict__ sel,
                                                              const int32_t * __restrict__ n_sel, int H, int Hkv, int D,
                                                              int r, int K, const int * pos0p, float scale,
                                                              float * __restrict__ part_o, float * __restrict__ part_ml,
                                                              int nsplit) {
    constexpr int G = 8;
    const int tk = blockIdx.x, split = blockIdx.y;
    const int t = tk / Hkv, hk = tk % Hkv;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = hk * G + w;
    const int th = t * H + h;
    const int qpos = *pos0p + t;
    const int ns = n_sel[t];
    const int tail_start = (qpos + 1) / r * r;
    const int n_keys = ns == 0 ? qpos + 1 : ns * r + (qpos + 1 - tail_start);
    const int kps = max(32, (n_keys + nsplit - 1) / nsplit);
    const int k0 = split * kps, k1 = min(n_keys, k0 + kps);
    if (k0 >= k1) {
        if (lane == 0) {
            part_ml[((int64_t) th * nsplit + split) * 2 + 0] = -FLT_MAX;
            part_ml[((int64_t) th * nsplit + split) * 2 + 1] = 0.f;
        }
        return;
    }
    const int32_t * sl = sel + (int64_t) t * K;
    float qv[8];
    const float * qp = q + (int64_t) th * D + lane * 8;
#pragma unroll
    for (int d = 0; d < 8; ++d) qv[d] = qp[d] * scale;
    float m = -FLT_MAX, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    __shared__ __align__(16) uint4 Ks[8][32];   // 8 keys x 256 halfs = 4,096 B
    __shared__ __align__(16) uint4 Vs[8][32];   // 8 keys x 256 halfs = 4,096 B
    for (int kb = k0; kb < k1; kb += 8) {
        const int nk = min(8, k1 - kb);
        // Warp w loads key kb + w into Ks[w] and Vs[w] (coalesced across 32 lanes, once for all 8 Q heads!)
        if (w < nk) {
            const int key = ns == 0 ? (kb + w) : qsa_cell(kb + w, sl, ns, r, tail_start);
            Ks[w][lane] = kv_load8<Q8>(kc, (int64_t) key * Hkv + hk, D, lane * 8);
            Vs[w][lane] = kv_load8<Q8>(vc, (int64_t) key * Hkv + hk, D, lane * 8);
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u >= nk) break;
            const uint4 kraw = Ks[u][lane];
            const half2 * k2 = (const half2 *) &kraw;
            float sdot = 0.f;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const float2 f = __half22float2(k2[d]);
                sdot += qv[2 * d] * f.x + qv[2 * d + 1] * f.y;
            }
            sdot = qsa_warp_sum(sdot);
            const float mn = fmaxf(m, sdot);
            const float corr = __expf(m - mn), p = __expf(sdot - mn);
            l = l * corr + p;
            const uint4 vraw = Vs[u][lane];
            const half2 * v2 = (const half2 *) &vraw;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const float2 f = __half22float2(v2[d]);
                acc[2 * d] = acc[2 * d] * corr + p * f.x;
                acc[2 * d + 1] = acc[2 * d + 1] * corr + p * f.y;
            }
            m = mn;
        }
        __syncthreads();
    }
    float * po = part_o + ((int64_t) th * nsplit + split) * D + lane * 8;
#pragma unroll
    for (int d = 0; d < 8; ++d) po[d] = acc[d];
    if (lane == 0) {
        part_ml[((int64_t) th * nsplit + split) * 2 + 0] = m;
        part_ml[((int64_t) th * nsplit + split) * 2 + 1] = l;
    }
}

void qsa_attention(const float * q, const half * kc, const half * vc, const float * qfull_gate, const int32_t * sel,
                   const int32_t * n_sel, float * out, int T, const QsaShape & sh, const int * pos0, float scale,
                   float * scratch, cudaStream_t s) {
    if (sh.D != 256) { fprintf(stderr, "qsa: head dim %d unsupported\n", sh.D); abort(); }
    const int ns = kQsaSplits;
    float * part_o = scratch;
    float * part_ml = scratch + (size_t) T * sh.H * ns * sh.D;
    static const bool no_gqa = getenv("BNK_QSA_NO_GQA") && atoi(getenv("BNK_QSA_NO_GQA")) != 0;
    if (!no_gqa && sh.Hkv > 0 && sh.H / sh.Hkv == 8 && sh.H % sh.Hkv == 0) {
        kv_dispatch(kv_mode(), [&](auto m_) { qsa_attn_partial_gqa_k<decltype(m_)::value><<<dim3(T * sh.Hkv, ns), 256, 0, s>>>(
            q, kc, vc, sel, n_sel, sh.H, sh.Hkv, sh.D, sh.ratio, sh.top_blocks, pos0, scale, part_o, part_ml, ns); });
    } else {
        kv_dispatch(kv_mode(), [&](auto m_) { qsa_attn_partial_k<decltype(m_)::value><<<dim3(T * sh.H, ns), 256, 0, s>>>(q, kc, vc, sel, n_sel, sh.H, sh.Hkv, sh.D, sh.ratio,
                                                              sh.top_blocks, pos0, scale, part_o, part_ml, ns); });
    }
    qsa_attn_combine_k<<<T * sh.H, sh.D, 0, s>>>(part_o, part_ml, qfull_gate, out, sh.H, sh.D, ns);
}

// prompt rows: one warp per (t, h)
template <int Q8>
__global__ void qsa_attn_prefill_k(const float * q, const half * kc, const half * vc, const float * qfull,
                                   const int32_t * sel, const int32_t * n_sel, float * out, int t0, int t1, int H,
                                   int Hkv, int D, int r, int K, int pos0, float scale) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= (t1 - t0) * H) return;
    const int ti = w / H, h = w % H, t = t0 + ti, hk = h / (H / Hkv);
    const int qpos = pos0 + t;
    const int ns = n_sel[ti];
    const int tail_start = (qpos + 1) / r * r;
    const int n_keys = ns == 0 ? qpos + 1 : ns * r + (qpos + 1 - tail_start);
    const int32_t * sl = sel + (int64_t) ti * K;
    float qv[8];
    const float * qp = q + ((int64_t) t * H + h) * D + lane * 8;
#pragma unroll
    for (int d = 0; d < 8; ++d) qv[d] = qp[d] * scale;
    float m = -FLT_MAX, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < n_keys; ++i) {
        const int key = ns == 0 ? i : qsa_cell(i, sl, ns, r, tail_start);
        const uint4 kraw = kv_load8<Q8>(kc, (int64_t) key * Hkv + hk, D, lane * 8);
        const half2 * k2 = (const half2 *) &kraw;
        float sdot = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float2 f = __half22float2(k2[d]);
            sdot += qv[2 * d] * f.x + qv[2 * d + 1] * f.y;
        }
        sdot = qsa_warp_sum(sdot);
        const float mn = fmaxf(m, sdot);
        const float corr = __expf(m - mn), p = __expf(sdot - mn);
        l = l * corr + p;
        const uint4 vraw = kv_load8<Q8>(vc, (int64_t) key * Hkv + hk, D, lane * 8);
        const half2 * v2 = (const half2 *) &vraw;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float2 f = __half22float2(v2[d]);
            acc[2 * d] = acc[2 * d] * corr + p * f.x;
            acc[2 * d + 1] = acc[2 * d + 1] * corr + p * f.y;
        }
        m = mn;
    }
    const float * gate = qfull + ((int64_t) t * H + h) * 2 * D + D + lane * 8;
    float * o = out + ((int64_t) t * H + h) * D + lane * 8;
#pragma unroll
    for (int d = 0; d < 8; ++d) o[d] = acc[d] / l * qsa_sigmoid(gate[d]);
}

// Prompt rows on tensor cores: one block (4 warps) per (row, KV head) computes the G = H / Hkv query heads that
// share the KV head together (padded to 16), so each gathered key/value tile is loaded once for all of them.
// Per tile of 32 keys: S = Q K^T (wmma), online softmax, O = O * corr + P V (wmma, O kept in registers).
constexpr int QA_KT = 32;   // keys per tile
constexpr int QA_D = 256;   // head dim this kernel is built for
constexpr int QA_LD = QA_D + 8;
template <int Q8, typename CutlassTag = cutlass_tag>
__global__ void __launch_bounds__(128) qsa_attn_prefill_tc_k(const float * q, const half * kc, const half * vc,
                                                              const float * qfull, const int32_t * sel,
                                                              const int32_t * n_sel, float * out, int t0, int H,
                                                              int Hkv, int r, int K, int pos0, float scale) {
    using namespace nvcuda;
    __shared__ __align__(32) half Qs[16 * QA_LD];
    __shared__ __align__(32) half KVs[QA_KT * QA_LD];
    __shared__ __align__(32) float Ss[16 * QA_KT];
    __shared__ __align__(32) half Ps[16 * (QA_KT + 8)];
    __shared__ __align__(32) float Tmp[16 * QA_D];
    __shared__ float corr_s[16], l_s[16], m_s[16];
    __shared__ int cells[QA_KT];
    const int ti = blockIdx.x, hk = blockIdx.y, t = t0 + ti;
    const int G = H / Hkv, tid = threadIdx.x, warp = tid >> 5;
    const int qpos = pos0 + t;
    const int ns = n_sel[ti];
    const int tail_start = (qpos + 1) / r * r;
    const int n_keys = ns == 0 ? qpos + 1 : ns * r + (qpos + 1 - tail_start);
    const int32_t * sl = sel + (int64_t) ti * K;
    // queries of the group (scaled), zero rows past G
    for (int i = tid; i < 16 * QA_D; i += 128) {
        const int g = i / QA_D, d = i % QA_D;
        Qs[g * QA_LD + d] = __float2half(g < G ? q[((int64_t) t * H + hk * G + g) * QA_D + d] * scale : 0.f);
    }
    if (tid < 16) {
        m_s[tid] = -FLT_MAX;
        l_s[tid] = 0.f;
    }
    // this thread's slice of O[16][256]: row orow, dims [ocol, ocol + 32)
    const int orow = tid / 8, ocol = (tid % 8) * 32;
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    for (int k0 = 0; k0 < n_keys; k0 += QA_KT) {
        const int nk = min(QA_KT, n_keys - k0);
        if (tid < QA_KT) cells[tid] = tid < nk ? (ns == 0 ? k0 + tid : qsa_cell(k0 + tid, sl, ns, r, tail_start)) : -1;
        __syncthreads();
        // K tile: 32 keys x 256 dims, 16-byte loads
        for (int i = tid; i < QA_KT * QA_D / 8; i += 128) {
            const int k = i / (QA_D / 8), d8 = (i % (QA_D / 8)) * 8;
            const int c = cells[k];
            *(uint4 *) &KVs[k * QA_LD + d8] = c >= 0 ? kv_load8<Q8>(kc, (int64_t) c * Hkv + hk, QA_D, d8)
                                                     : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        // S[16][32]: warps 0 and 1 each own 16 keys
        if (warp < 2) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
            wmma::fill_fragment(sf, 0.f);
#pragma unroll 4
            for (int kd = 0; kd < QA_D; kd += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                wmma::load_matrix_sync(af, Qs + kd, QA_LD);
                wmma::load_matrix_sync(bf, KVs + warp * 16 * QA_LD + kd, QA_LD);
                wmma::mma_sync(sf, af, bf, sf);
            }
            wmma::store_matrix_sync(Ss + warp * 16, sf, QA_KT, wmma::mem_row_major);
        }
        __syncthreads();
        // V tile into the same buffer; meanwhile the softmax update (8 threads per row)
        for (int i = tid; i < QA_KT * QA_D / 8; i += 128) {
            const int k = i / (QA_D / 8), d8 = (i % (QA_D / 8)) * 8;
            const int c = cells[k];
            *(uint4 *) &KVs[k * QA_LD + d8] = c >= 0 ? kv_load8<Q8>(vc, (int64_t) c * Hkv + hk, QA_D, d8)
                                                     : make_uint4(0, 0, 0, 0);
        }
        {
            const int row = tid / 8, sub = tid % 8;  // each of the 8 threads takes 4 keys of the row
            float mx = -FLT_MAX;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = sub * 4 + j;
                if (k < nk) mx = fmaxf(mx, Ss[row * QA_KT + k]);
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            const float m_old = m_s[row], m_new = fmaxf(m_old, mx);
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = sub * 4 + j;
                const float p = k < nk ? __expf(Ss[row * QA_KT + k] - m_new) : 0.f;
                Ps[row * (QA_KT + 8) + k] = __float2half(p);
                ps += p;
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) ps += __shfl_xor_sync(0xffffffff, ps, off);
            __syncwarp();
            if (sub == 0) {
                const float c = __expf(m_old - m_new);
                corr_s[row] = c;
                l_s[row] = l_s[row] * c + ps;
                m_s[row] = m_new;
            }
        }
        __syncthreads();
        // P V: each warp 4 of the 16 dim tiles, into Tmp
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pf[QA_KT / 16];
#pragma unroll
            for (int kk = 0; kk < QA_KT / 16; ++kk) wmma::load_matrix_sync(pf[kk], Ps + kk * 16, QA_KT + 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int dt = warp * 4 + j;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> of;
                wmma::fill_fragment(of, 0.f);
#pragma unroll
                for (int kk = 0; kk < QA_KT / 16; ++kk) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vf;
                    wmma::load_matrix_sync(vf, KVs + kk * 16 * QA_LD + dt * 16, QA_LD);
                    wmma::mma_sync(of, pf[kk], vf, of);
                }
                wmma::store_matrix_sync(Tmp + dt * 16, of, QA_D, wmma::mem_row_major);
            }
        }
        __syncthreads();
        const float c = corr_s[orow];
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = o[i] * c + Tmp[orow * QA_D + ocol + i];
        __syncthreads();
    }
    if (orow < G) {
        const int h = hk * G + orow;
        const float inv = 1.f / l_s[orow];
        const float * gate = qfull + ((int64_t) t * H + h) * 2 * QA_D + QA_D + ocol;
        float * op = out + ((int64_t) t * H + h) * QA_D + ocol;
#pragma unroll
        for (int i = 0; i < 32; ++i) op[i] = o[i] * inv * qsa_sigmoid(gate[i]);
    }
}

// Prompt rows on tensor cores, R neighbouring rows per block: neighbouring rows select mostly the same blocks
// (4 rows: their union is ~1.9x one row's selection), so the block walks the union once and each gathered key/value
// tile serves all R x G query rows; a per-key row mask keeps every row to its own selection and causal tail.
// The R rows' G heads are the M = R * G rows of the wmma tiles (MT tiles of 16). Per tile of 32 keys: S = Q K^T,
// masked online softmax, O += P V with O in accumulator fragments (rescaled through a per-warp scratch tile when a
// row's maximum grows). Every row must be sparse (n_sel > 0); R * 4 <= 32 (the per-entry cell masks are 32 bits).
template <int R, int MT, int Q8>
__global__ void __launch_bounds__(256) qsa_attn_prefill_multi_k(const float * q, const half * kc, const half * vc,
                                                                const float * qfull, const int32_t * sel,
                                                                const int32_t * n_sel, float * out, int t0, int t1,
                                                                int H, int Hkv, int r, int K, int pos0, float scale) {
    using namespace nvcuda;
    constexpr int M = 16 * MT, NW = 8, KT = QA_KT, LDP = KT + 8;
    constexpr int TILES = MT * (QA_D / 16), PER_WARP = (TILES + NW - 1) / NW;
    // S tiles are split over the head dim so that every warp has one (M = 16: 2 tiles x 4 quarters)
    constexpr int SPLIT = NW / (MT * 2) > 0 ? NW / (MT * 2) : 1;
    extern __shared__ __align__(32) unsigned char smem[];
    half * Qs = (half *) smem;                                   // [M][QA_LD]
    half * KVs = Qs + M * QA_LD;                                 // [KT][QA_LD]
    half * Ps = (half *) (KVs + KT * QA_LD);                     // [M][LDP]
    int32_t * ent_blk = (int32_t *) (Ps + M * LDP);              // [R * K + 8]
    uint32_t * ent_mask = (uint32_t *) (ent_blk + R * K + 8);    // [R * K + 8]: 4 cells x R row bits
    // one region, three uses at different times: the selections (building the key list), the partial scores
    // (S to softmax) and the warps' rescale tiles (P V, output)
    float * Ss = (float *) (ent_mask + R * K + 8);               // [SPLIT][M][KT]
    float * scr = Ss;                                            // [NW][256]
    int32_t * sel_s = (int32_t *) Ss;                            // [R][K]
    __shared__ float m_s[M], l_s[M], corr_s[M];
    __shared__ int need_s[MT];
    __shared__ int cells[2][KT];
    __shared__ uint32_t cmask[2][KT];
    __shared__ int qpos_s[R], ns_s[R], ts_s[R], nb_s[R];
    __shared__ int wsum[NW], n_union_s, n_ent_s;

    const int G = H / Hkv, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tb = t0 + blockIdx.x * R, hk = blockIdx.y;
    if (tid < R) {
        const int t = tb + tid;
        const bool ok = t < t1;
        const int qp = pos0 + (ok ? t : tb);
        qpos_s[tid] = ok ? qp : -1;
        ns_s[tid] = ok ? n_sel[t - t0] : 0;
        ts_s[tid] = (qp + 1) / r * r;
        nb_s[tid] = (qp + 1) / r;
    }
    for (int i = tid; i < R * K; i += 256) {
        const int rr = i / K, j = i % K, t = tb + rr;
        sel_s[i] = (t < t1 && j < n_sel[t - t0]) ? sel[(int64_t) (t - t0) * K + j] : INT_MAX;
    }
    // queries of the R rows' head groups (scaled), zero rows past R * G
    for (int i = tid; i < M * QA_D; i += 256) {
        const int m = i / QA_D, d = i % QA_D, rr = m / G, g = m % G, t = tb + rr;
        Qs[m * QA_LD + d] = __float2half(m < R * G && t < t1 ? q[((int64_t) t * H + hk * G + g) * QA_D + d] * scale : 0.f);
    }
    if (tid < M) {
        m_s[tid] = -FLT_MAX;
        l_s[tid] = 0.f;
    }
    __syncthreads();
    int nb_min = INT_MAX, q_max = 0;
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
        if (qpos_s[rr] >= 0) nb_min = min(nb_min, nb_s[rr]), q_max = max(q_max, qpos_s[rr]);
    auto contains = [&](int rr, int b) {
        const int32_t * s = sel_s + rr * K;
        int lo = 0, hi = K;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s[mid] < b) lo = mid + 1; else hi = mid;
        }
        return lo < K && s[lo] == b;
    };
    // the union of the selected blocks below nb_min: an entry is owned by the first row that selected it
    constexpr int PER = R * 512 / 256;   // items per thread (K = 512)
    unsigned own = 0;
    int cnt = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = tid * PER + j, rr = i / K;
        const int b = sel_s[i];
        bool o = b < nb_min;
        for (int r2 = 0; r2 < rr && o; ++r2) o = !contains(r2, b);
        own |= (unsigned) o << j;
        cnt += o;
    }
    int x = cnt;   // exclusive scan of the counts over the block
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    int base = x - cnt;
    for (int w = 0; w < warp; ++w) base += wsum[w];
    if (tid == 255) n_union_s = base + cnt;
#pragma unroll
    for (int j = 0; j < PER; ++j)
        if (own >> j & 1) {
            const int b = sel_s[tid * PER + j];
            unsigned rows = 0;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) rows |= (unsigned) contains(rr, b) << rr;
            ent_blk[base] = b;
            ent_mask[base++] = rows | rows << R | rows << 2 * R | rows << 3 * R;
        }
    __syncthreads();
    // the blocks from nb_min to the last row's tail, cell by cell (selected for some rows, the tail for others)
    const int n_union = n_union_s, n_tail = q_max / r - nb_min + 1;
    if (tid < n_tail) {
        const int b = nb_min + tid;
        uint32_t mk = 0;
        for (int i = 0; i < r; ++i) {
            const int c = b * r + i;
            unsigned rows = 0;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const bool ok = qpos_s[rr] >= 0 && c <= qpos_s[rr] &&
                                (c >= ts_s[rr] || (b < nb_s[rr] && contains(rr, b)));
                rows |= (unsigned) ok << rr;
            }
            mk |= rows << (i * R);
        }
        ent_blk[n_union + tid] = b;
        ent_mask[n_union + tid] = mk;
    }
    if (tid == 0) n_ent_s = n_union + n_tail;
    __syncthreads();
    const int n_keys = n_ent_s * r;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) wmma::fill_fragment(acc[j], 0.f);
    const unsigned rmask = (1u << R) - 1;
    // Software pipeline: the next tile's keys and values are fetched into registers while this tile computes, so
    // the gathers' latency hides behind the tensor-core work (sm_70 has no asynchronous copies).
    auto tile_cells = [&](int k0, int b) {
        if (tid < KT) {
            const int k = k0 + tid;
            if (k < n_keys) {
                const int e = k / r, i = k % r;
                cells[b][tid] = ent_blk[e] * r + i;
                cmask[b][tid] = ent_mask[e] >> (i * R) & rmask;
            } else {
                cells[b][tid] = -1;
                cmask[b][tid] = 0;
            }
        }
    };
    constexpr int PIECES = KT * QA_D / 8 / 256;   // 16-byte pieces per thread per tile
    uint4 kreg[PIECES], vreg[PIECES];
    auto fetch = [&](const half * src, int b, uint4 * reg) {
#pragma unroll
        for (int j = 0; j < PIECES; ++j) {
            const int i = tid + 256 * j, k = i / (QA_D / 8), d8 = (i % (QA_D / 8)) * 8;
            const int c = cells[b][k];
            reg[j] = c >= 0 ? kv_load8<Q8>(src, (int64_t) c * Hkv + hk, QA_D, d8) : make_uint4(0, 0, 0, 0);
        }
    };
    auto put = [&](const uint4 * reg) {
#pragma unroll
        for (int j = 0; j < PIECES; ++j) {
            const int i = tid + 256 * j, k = i / (QA_D / 8), d8 = (i % (QA_D / 8)) * 8;
            *(uint4 *) &KVs[k * QA_LD + d8] = reg[j];
        }
    };
    // 8-bit cells: 16 values (one 16-byte load, inside one scale's 32) and their scale per piece, half the loads
    // of 8 at a time; turned into halves when stored to the tile
    constexpr int QP = KT * QA_D / 16 / 256;
    constexpr int64_t QROW = QA_D / 2 + QA_D / 32;
    uint4 kq[QP], vq[QP];
    half ks[QP], vs[QP];
    auto fetch_q = [&](const half * src, int b, uint4 * qr, half * sr) {
#pragma unroll
        for (int j = 0; j < QP; ++j) {
            const int i = tid + 256 * j, k = i / (QA_D / 16), d16 = (i % (QA_D / 16)) * 16;
            const int c = cells[b][k];
            if (c >= 0) {
                const int8_t * r = (const int8_t *) (src + ((int64_t) c * Hkv + hk) * QROW);
                qr[j] = *(const uint4 *) (r + d16);
                sr[j] = ((const half *) (r + QA_D))[d16 >> 5];
            } else {
                qr[j] = make_uint4(0, 0, 0, 0);
                sr[j] = __float2half(0.f);
            }
        }
    };
    auto put_q = [&](const uint4 * qr, const half * sr) {
#pragma unroll
        for (int j = 0; j < QP; ++j) {
            const int i = tid + 256 * j, k = i / (QA_D / 16), d16 = (i % (QA_D / 16)) * 16;
            const half2 s2 = __half2half2(sr[j]);
            *(uint4 *) &KVs[k * QA_LD + d16] = kv_dequant8(make_uint2(qr[j].x, qr[j].y), s2);
            *(uint4 *) &KVs[k * QA_LD + d16 + 8] = kv_dequant8(make_uint2(qr[j].z, qr[j].w), s2);
        }
    };
    auto fetch_k = [&](int b) { if constexpr (Q8 == KV_Q8) fetch_q(kc, b, kq, ks); else fetch(kc, b, kreg); };
    auto fetch_v = [&](int b) { if constexpr (Q8 == KV_Q8) fetch_q(vc, b, vq, vs); else fetch(vc, b, vreg); };
    auto put_k = [&]() { if constexpr (Q8 == KV_Q8) put_q(kq, ks); else put(kreg); };
    auto put_v = [&]() { if constexpr (Q8 == KV_Q8) put_q(vq, vs); else put(vreg); };
    const int n_tiles = (n_keys + KT - 1) / KT;
    tile_cells(0, 0);
    if (n_tiles > 1) tile_cells(KT, 1);
    __syncthreads();
    fetch_k(0);
    fetch_v(0);
    put_k();
    __syncthreads();
    for (int it = 0; it < n_tiles; ++it) {
        const int cb = it & 1, nbuf = cb ^ 1;
        const bool more = it + 1 < n_tiles;
        if (more) fetch_k(nbuf);   // the next keys, in flight during this tile
        if (tid < MT) need_s[tid] = 0;
        // S[M][32]: one 16 x 16 tile per warp
        for (int tt = warp; tt < MT * 2 * SPLIT; tt += NW) {
            const int sp = tt % SPLIT, mi = (tt / SPLIT) >> 1, ni = (tt / SPLIT) & 1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
            wmma::fill_fragment(sf, 0.f);
#pragma unroll 4
            for (int kd = sp * (QA_D / SPLIT); kd < (sp + 1) * (QA_D / SPLIT); kd += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                wmma::load_matrix_sync(af, Qs + mi * 16 * QA_LD + kd, QA_LD);
                wmma::load_matrix_sync(bf, KVs + ni * 16 * QA_LD + kd, QA_LD);
                wmma::mma_sync(sf, af, bf, sf);
            }
            wmma::store_matrix_sync(Ss + (sp * M + mi * 16) * KT + ni * 16, sf, KT, wmma::mem_row_major);
        }
        __syncthreads();
        put_v();   // this tile's values (fetched during the previous one)
        // the masked softmax update (4 threads per row, 8 keys each)
        for (int row = tid >> 2; row < M; row += 64) {
            const int sub = tid & 3, rr = row / G;
            const bool live = row < R * G;
            float sc[8], mx = -FLT_MAX;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k = sub * 8 + j;
                sc[j] = Ss[row * KT + k];
#pragma unroll
                for (int sp = 1; sp < SPLIT; ++sp) sc[j] += Ss[(sp * M + row) * KT + k];
                if (live && (cmask[cb][k] >> rr & 1)) mx = fmaxf(mx, sc[j]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            const float m_old = m_s[row], m_new = fmaxf(m_old, mx);
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k = sub * 8 + j;
                const float p = live && (cmask[cb][k] >> rr & 1) ? __expf(sc[j] - m_new) : 0.f;
                Ps[row * LDP + k] = __float2half(p);
                ps += p;
            }
            ps += __shfl_xor_sync(0xffffffff, ps, 1);
            ps += __shfl_xor_sync(0xffffffff, ps, 2);
            if (sub == 0) {
                const float c = m_new > m_old ? __expf(m_old - m_new) : 1.f;
                corr_s[row] = c;
                l_s[row] = l_s[row] * c + ps;
                m_s[row] = m_new;
                if (c != 1.f) need_s[row / 16] = 1;
            }
        }
        __syncthreads();
        if (more) fetch_v(nbuf);   // the next values, in flight during P V
        // O += P V: this warp's output tiles (m tile, 16 dims)
        float * sw = scr + warp * 256;
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int tt = warp + j * NW;
            if (tt >= TILES) break;
            const int mi = tt / (QA_D / 16), di = tt % (QA_D / 16);
            if (need_s[mi]) {   // rows whose maximum grew: O *= corr
                wmma::store_matrix_sync(sw, acc[j], 16, wmma::mem_row_major);
                __syncwarp();
#pragma unroll
                for (int e = lane; e < 256; e += 32) sw[e] *= corr_s[mi * 16 + e / 16];
                __syncwarp();
                wmma::load_matrix_sync(acc[j], sw, 16, wmma::mem_row_major);
            }
#pragma unroll
            for (int kk = 0; kk < KT / 16; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pf;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vf;
                wmma::load_matrix_sync(pf, Ps + mi * 16 * LDP + kk * 16, LDP);
                wmma::load_matrix_sync(vf, KVs + kk * 16 * QA_LD + di * 16, QA_LD);
                wmma::mma_sync(acc[j], pf, vf, acc[j]);
            }
        }
        __syncthreads();
        if (more) {
            put_k();
            if (it + 2 < n_tiles) tile_cells((it + 2) * KT, cb);
        }
        __syncthreads();
    }
    // out = O / l * sigmoid(gate)
    float * sw = scr + warp * 256;
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tt = warp + j * NW;
        if (tt >= TILES) break;
        const int mi = tt / (QA_D / 16), di = tt % (QA_D / 16);
        wmma::store_matrix_sync(sw, acc[j], 16, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            const int m = mi * 16 + e / 16, d = di * 16 + e % 16, rr = m / G, g = m % G, t = tb + rr;
            if (m >= R * G || t >= t1) continue;
            const int h = hk * G + g;
            const float gate = qfull[((int64_t) t * H + h) * 2 * QA_D + QA_D + d];
            out[((int64_t) t * H + h) * QA_D + d] = sw[e] / l_s[m] * qsa_sigmoid(gate);
        }
        __syncwarp();
    }
}

template <int R, int MT, int Q8>
static void launch_multi_q(const float * q, const half * kc, const half * vc, const float * qfull_gate,
                         const int32_t * sel, const int32_t * n_sel, float * out, int t0, int t1, const QsaShape & sh,
                         int pos0, float scale, cudaStream_t s) {
    constexpr int M = 16 * MT;
    constexpr int SPLIT = 8 / (MT * 2) > 0 ? 8 / (MT * 2) : 1;
    const size_t region = std::max({(size_t) SPLIT * M * QA_KT * 4, (size_t) 8 * 256 * 4, (size_t) R * sh.top_blocks * 4});
    const size_t bytes = (size_t) M * QA_LD * 2 + (size_t) QA_KT * QA_LD * 2 + (size_t) M * (QA_KT + 8) * 2 +
                         (size_t) (R * sh.top_blocks + 8) * 8 + region;
    static bool attr[64] = {};   // a function attribute is per device (each GPU of a pipeline sets its own)
    int dev = 0;
    cudaGetDevice(&dev);
    if (!attr[dev & 63]) {
        CUDA_CHECK(cudaFuncSetAttribute(qsa_attn_prefill_multi_k<R, MT, Q8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int) bytes));
        attr[dev & 63] = true;
        if (getenv("BNK_QSA_INFO")) {
            cudaFuncAttributes fa;
            int nb = 0;
            CUDA_CHECK(cudaFuncGetAttributes(&fa, qsa_attn_prefill_multi_k<R, MT, Q8>));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, qsa_attn_prefill_multi_k<R, MT, Q8>, 256, bytes));
            fprintf(stderr, "qsa multi R=%d: %d registers, %zu + %zu bytes shared, %d blocks per SM\n", R, fa.numRegs,
                    (size_t) fa.sharedSizeBytes, bytes, nb);
        }
    }
    qsa_attn_prefill_multi_k<R, MT, Q8><<<dim3((t1 - t0 + R - 1) / R, sh.Hkv), 256, bytes, s>>>(
        q, kc, vc, qfull_gate, sel, n_sel, out, t0, t1, sh.H, sh.Hkv, sh.ratio, sh.top_blocks, pos0, scale);
}

template <int R, int MT>
static void launch_multi(const float * q, const half * kc, const half * vc, const float * qfull_gate,
                         const int32_t * sel, const int32_t * n_sel, float * out, int t0, int t1, const QsaShape & sh,
                         int pos0, float scale, cudaStream_t s) {
    kv_dispatch(kv_mode(), [&](auto m_) {
        launch_multi_q<R, MT, decltype(m_)::value>(q, kc, vc, qfull_gate, sel, n_sel, out, t0, t1, sh, pos0, scale, s);
    });
}

bool qsa_attention_prefill_multi(int rows, const float * q, const half * kc, const half * vc,
                                 const float * qfull_gate, const int32_t * sel, const int32_t * n_sel, float * out,
                                 int t0, int t1, const QsaShape & sh, int pos0, float scale, cudaStream_t s) {
    const int G = sh.H / sh.Hkv;
    if (sh.D != QA_D || sh.top_blocks != 512 || G > 16) return false;
    // R rows x G heads fill MT tiles of 16: with G = 8 (Qwen4-35B-A3B: 16 heads over 2) R = 2 / 4 / 8 fill 1 / 2 / 4
    // tiles exactly (R = 8 would need more shared memory than a V100 block has); G = 12 (Flash-Next) fills 12 of 16 at R = 1, 24 of 32 at R = 2, 48 of 48 at R = 4
    switch (rows) {
        case 1: launch_multi<1, 1>(q, kc, vc, qfull_gate, sel, n_sel, out, t0, t1, sh, pos0, scale, s); return true;
        case 2:
            if (2 * G <= 16) { launch_multi<2, 1>(q, kc, vc, qfull_gate, sel, n_sel, out, t0, t1, sh, pos0, scale, s); return true; }
            if (2 * G > 32) return false;
            launch_multi<2, 2>(q, kc, vc, qfull_gate, sel, n_sel, out, t0, t1, sh, pos0, scale, s); return true;
        case 4:
            if (4 * G <= 32) { launch_multi<4, 2>(q, kc, vc, qfull_gate, sel, n_sel, out, t0, t1, sh, pos0, scale, s); return true; }
            if (4 * G > 48) return false;
            launch_multi<4, 3>(q, kc, vc, qfull_gate, sel, n_sel, out, t0, t1, sh, pos0, scale, s); return true;
        default: return false;
    }
}

void qsa_attention_prefill(const float * q, const half * kc, const half * vc, const float * qfull_gate,
                           const int32_t * sel, const int32_t * n_sel, float * out, int t0, int t1,
                           const QsaShape & sh, int pos0, float scale, cudaStream_t s) {
    const int warps = (t1 - t0) * sh.H;
    if (warps <= 0) return;
    static const bool old = getenv("BNK_QSA_OLD") != nullptr;
    if (!old && sh.D == QA_D && sh.H / sh.Hkv <= 16) {
        kv_dispatch(kv_mode(), [&](auto m_) { qsa_attn_prefill_tc_k<decltype(m_)::value><<<dim3(t1 - t0, sh.Hkv), 128, 0, s>>>(q, kc, vc, qfull_gate, sel, n_sel, out, t0, sh.H,
                                                                   sh.Hkv, sh.ratio, sh.top_blocks, pos0, scale); });
        return;
    }
    qsa_attention_prefill_ref(q, kc, vc, qfull_gate, sel, n_sel, out, t0, t1, sh, pos0, scale, s);
}

void qsa_attention_prefill_ref(const float * q, const half * kc, const half * vc, const float * qfull_gate,
                               const int32_t * sel, const int32_t * n_sel, float * out, int t0, int t1,
                               const QsaShape & sh, int pos0, float scale, cudaStream_t s) {
    const int warps = (t1 - t0) * sh.H;
    if (warps <= 0) return;
    kv_dispatch(kv_mode(), [&](auto m_) { qsa_attn_prefill_k<decltype(m_)::value><<<(warps + 7) / 8, 256, 0, s>>>(q, kc, vc, qfull_gate, sel, n_sel, out, t0, t1, sh.H, sh.Hkv,
                                                       sh.D, sh.ratio, sh.top_blocks, pos0, scale); });
}

// Tile-accumulating exact FP16 QSA/dense prefill kernel over a VRAM-staged key window [k_lo, k_hi).
__global__ void __launch_bounds__(128) qsa_attn_prefill_staged_k(const float * __restrict__ q, const half * __restrict__ kc,
                                                                 const half * __restrict__ vc, const float * __restrict__ qfull,
                                                                 const int32_t * __restrict__ sel, const int32_t * __restrict__ n_sel,
                                                                 float * __restrict__ acc_ml, float * __restrict__ out,
                                                                 int t0, int H, int Hkv, int r, int K, int pos0,
                                                                 int k_lo, int k_hi, float scale, int is_first, int is_last) {
    using namespace nvcuda;
    __shared__ __align__(32) half Qs[16 * QA_LD];
    __shared__ __align__(32) half KVs[QA_KT * QA_LD];
    __shared__ __align__(32) float Ss[16 * QA_KT];
    __shared__ __align__(32) half Ps[16 * (QA_KT + 8)];
    __shared__ __align__(32) float Tmp[16 * QA_D];
    __shared__ float corr_s[16], l_s[16], m_s[16];
    __shared__ int cells[QA_KT];

    const int ti = blockIdx.x, hk = blockIdx.y, t = t0 + ti;
    const int G = H / Hkv, tid = threadIdx.x, warp = tid >> 5;
    const int qpos = pos0 + t;
    const int ns = n_sel ? n_sel[ti] : 0;
    const int32_t * sl = sel ? sel + (int64_t) ti * K : nullptr;

    int j_lo = 0, j_hi = 0, t_lo = 0, n_tail = 0, n_keys = 0;
    if (ns == 0) {
        const int hi = min(k_hi, qpos + 1);
        t_lo = k_lo;
        n_tail = max(0, hi - k_lo);
        n_keys = n_tail;
    } else {
        const int b_lo = k_lo / r, b_hi = (k_hi + r - 1) / r;
        int lo = 0, hi = ns;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (sl[mid] < b_lo) lo = mid + 1; else hi = mid;
        }
        j_lo = lo;
        lo = j_lo; hi = ns;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (sl[mid] < b_hi) lo = mid + 1; else hi = mid;
        }
        j_hi = lo;
        const int tail_start = (qpos + 1) / r * r;
        t_lo = max(tail_start, k_lo);
        const int t_hi = min(qpos + 1, k_hi);
        n_tail = max(0, t_hi - t_lo);
        n_keys = (j_hi - j_lo) * r + n_tail;
    }

    if (!is_first && !is_last && n_keys == 0) return;

    const int orow = tid / 8, ocol = (tid % 8) * 32;
    float o[32];
    if (is_first) {
        if (tid < 16) {
            m_s[tid] = -FLT_MAX;
            l_s[tid] = 0.f;
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = 0.f;
    } else {
        if (tid < G) {
            const int64_t hidx = (int64_t) t * H + hk * G + tid;
            m_s[tid] = acc_ml[hidx * 2];
            l_s[tid] = acc_ml[hidx * 2 + 1];
        } else if (tid < 16) {
            m_s[tid] = -FLT_MAX;
            l_s[tid] = 0.f;
        }
        if (orow < G) {
            const int h = hk * G + orow;
            const float * op = out + ((int64_t) t * H + h) * QA_D + ocol;
#pragma unroll
            for (int i = 0; i < 32; ++i) o[i] = op[i];
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) o[i] = 0.f;
        }
    }

    if (n_keys > 0) {
        for (int i = tid; i < 16 * QA_D; i += 128) {
            const int g = i / QA_D, d = i % QA_D;
            Qs[g * QA_LD + d] = __float2half(g < G ? q[((int64_t) t * H + hk * G + g) * QA_D + d] * scale : 0.f);
        }
    }
    __syncthreads();

    const int n_blk_keys = (j_hi - j_lo) * r;
    for (int k0 = 0; k0 < n_keys; k0 += QA_KT) {
        const int nk = min(QA_KT, n_keys - k0);
        if (tid < QA_KT) {
            if (tid < nk) {
                const int idx = k0 + tid;
                const int cell = idx < n_blk_keys ? (sl[j_lo + idx / r] * r + (idx % r)) : (t_lo + (idx - n_blk_keys));
                cells[tid] = cell - k_lo;
            } else {
                cells[tid] = -1;
            }
        }
        __syncthreads();
        for (int i = tid; i < QA_KT * QA_D / 8; i += 128) {
            const int k = i / (QA_D / 8), d8 = (i % (QA_D / 8)) * 8;
            const int c = cells[k];
            *(uint4 *) &KVs[k * QA_LD + d8] = c >= 0 ? __ldg((const uint4 *) (kc + ((int64_t) c * Hkv + hk) * QA_D + d8))
                                                     : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        if (warp < 2) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
            wmma::fill_fragment(sf, 0.f);
#pragma unroll 4
            for (int kd = 0; kd < QA_D; kd += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                wmma::load_matrix_sync(af, Qs + kd, QA_LD);
                wmma::load_matrix_sync(bf, KVs + warp * 16 * QA_LD + kd, QA_LD);
                wmma::mma_sync(sf, af, bf, sf);
            }
            wmma::store_matrix_sync(Ss + warp * 16, sf, QA_KT, wmma::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < QA_KT * QA_D / 8; i += 128) {
            const int k = i / (QA_D / 8), d8 = (i % (QA_D / 8)) * 8;
            const int c = cells[k];
            *(uint4 *) &KVs[k * QA_LD + d8] = c >= 0 ? __ldg((const uint4 *) (vc + ((int64_t) c * Hkv + hk) * QA_D + d8))
                                                     : make_uint4(0, 0, 0, 0);
        }
        {
            const int row = tid / 8, sub = tid % 8;
            float mx = -FLT_MAX;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = sub * 4 + j;
                if (k < nk) mx = fmaxf(mx, Ss[row * QA_KT + k]);
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            const float m_old = m_s[row], m_new = fmaxf(m_old, mx);
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = sub * 4 + j;
                const float p = (k < nk && m_new > -FLT_MAX) ? __expf(Ss[row * QA_KT + k] - m_new) : 0.f;
                Ps[row * (QA_KT + 8) + k] = __float2half(p);
                ps += p;
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) ps += __shfl_xor_sync(0xffffffff, ps, off);
            __syncwarp();
            if (sub == 0) {
                const float c = m_new == -FLT_MAX ? 1.f : (m_old == -FLT_MAX ? 0.f : __expf(m_old - m_new));
                corr_s[row] = c;
                l_s[row] = l_s[row] * c + ps;
                m_s[row] = m_new;
            }
        }
        __syncthreads();
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pf[QA_KT / 16];
#pragma unroll
            for (int kk = 0; kk < QA_KT / 16; ++kk) wmma::load_matrix_sync(pf[kk], Ps + kk * 16, QA_KT + 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int dt = warp * 4 + j;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> of;
                wmma::fill_fragment(of, 0.f);
#pragma unroll
                for (int kk = 0; kk < QA_KT / 16; ++kk) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vf;
                    wmma::load_matrix_sync(vf, KVs + kk * 16 * QA_LD + dt * 16, QA_LD);
                    wmma::mma_sync(of, pf[kk], vf, of);
                }
                wmma::store_matrix_sync(Tmp + dt * 16, of, QA_D, wmma::mem_row_major);
            }
        }
        __syncthreads();
        const float c = corr_s[orow];
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = o[i] * c + Tmp[orow * QA_D + ocol + i];
        __syncthreads();
    }

    if (orow < G) {
        const int h = hk * G + orow;
        float * op = out + ((int64_t) t * H + h) * QA_D + ocol;
        if (is_last) {
            const float lv = l_s[orow];
            const float inv = lv > 0.f ? 1.f / lv : 0.f;
            const float * gate = qfull ? (qfull + ((int64_t) t * H + h) * 2 * QA_D + QA_D + ocol) : nullptr;
#pragma unroll
            for (int i = 0; i < 32; ++i) op[i] = gate ? (o[i] * inv * qsa_sigmoid(gate[i])) : (o[i] * inv);
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) op[i] = o[i];
            if (ocol == 0) {
                const int64_t hidx = (int64_t) t * H + h;
                acc_ml[hidx * 2] = m_s[orow];
                acc_ml[hidx * 2 + 1] = l_s[orow];
            }
        }
    }
}

// Mark the union of selected QSA blocks in [b_lo, b_hi) for queries [0..nq).
// mask[0] bit 0 = 1 if any query uses dense attention (n_sel == 0); mask[1 + (b - b_lo) / 32] bit ((b - b_lo) & 31) = 1
// for each block selected by at least one query. Lets bnkv_dequant_to_f16 skip unselected blocks bit-identically.
__global__ void __launch_bounds__(256) qsa_mark_sel_blocks_k(const int32_t * __restrict__ sel,
                                                             const int32_t * __restrict__ n_sel, int nq, int K,
                                                             int b_lo, int b_hi, uint32_t * __restrict__ mask) {
    const int ti = blockIdx.x;
    if (ti >= nq) return;
    const int ns = n_sel[ti];
    if (ns <= 0) {
        if (threadIdx.x == 0) atomicOr(&mask[0], 1u);
        return;
    }
    const int32_t * sl = sel + (int64_t) ti * K;
    for (int j = threadIdx.x; j < ns; j += blockDim.x) {
        const int b = sl[j];
        if (b >= b_lo && b < b_hi) {
            const int d = b - b_lo;
            atomicOr(&mask[1 + (d >> 5)], 1u << (d & 31));
        }
    }
}

void qsa_attention_prefill_staged(const float * q, const half * host_k, const half * host_v, half * stage_k,
                                  half * stage_v, float * acc_ml, const float * qfull_gate, const int32_t * sel,
                                  const int32_t * n_sel, float * out, int t0, int t1, const QsaShape & sh, int pos0,
                                  int n_tot, float scale, cudaStream_t s, const BnkvLayerBuf * zh_lb) {
    if (t1 <= t0 || n_tot <= 0) return;
    const bool use_zh = zh_lb && zh_lb->needs_dequant_prefill();
    if (sh.D != QA_D || sh.H / sh.Hkv > 16) {
        if (use_zh) {
            fprintf(stderr, "qsa_attention_prefill_staged: unsupported zero-host shape D=%d G=%d\n", sh.D, sh.H / sh.Hkv);
            abort();
        }
        qsa_attention_prefill(q, host_k, host_v, qfull_gate, sel, n_sel, out, t0, t1, sh, pos0, scale, s);
        return;
    }
    const size_t row_bytes = (size_t) sh.Hkv * sh.D * sizeof(half);
    const int r = sh.ratio > 0 ? sh.ratio : 1;
    const int step = sh.ratio > 0 ? (kQsaBnkvStageToks / sh.ratio * sh.ratio) : kQsaBnkvStageToks;
    // Per-device small block bitmap for sparse-only bnkv dequant (up to 32K/r blocks -> <= 4 KiB).
    static uint32_t * s_mask[16] = {};
    static size_t s_mask_words[16] = {};
    const bool use_mask = use_zh && sel && n_sel && sh.top_blocks > 0 && sh.ratio > 0 &&
                          (!getenv("BNK_BNKV_SPARSE_DEQ") || atoi(getenv("BNK_BNKV_SPARSE_DEQ")) != 0);
    uint32_t * d_mask = nullptr;
    size_t mask_bytes = 0;
    if (use_mask) {
        int dev = 0;
        cudaGetDevice(&dev);
        const int di = dev & 15;
        const size_t nwords = 1 + ((size_t) ((step + r - 1) / r) + 31) / 32;
        if (s_mask_words[di] < nwords) {
            if (s_mask[di]) cudaFree(s_mask[di]);
            CUDA_CHECK(cudaMalloc(&s_mask[di], nwords * sizeof(uint32_t)));
            s_mask_words[di] = nwords;
        }
        d_mask = s_mask[di];
        mask_bytes = nwords * sizeof(uint32_t);
    }
    const int tail_from = ((pos0 + t0 + 1) / r) * r;
    for (int k_lo = 0; k_lo < n_tot; k_lo += step) {
        const int k_cnt = std::min(step, n_tot - k_lo);
        const int k_hi = k_lo + k_cnt;
        if (use_zh) {
            if (d_mask) {
                CUDA_CHECK(cudaMemsetAsync(d_mask, 0, mask_bytes, s));
                const int b_lo = k_lo / r, b_hi = (k_hi + r - 1) / r;
                qsa_mark_sel_blocks_k<<<t1 - t0, 256, 0, s>>>(sel, n_sel, t1 - t0, sh.top_blocks, b_lo, b_hi, d_mask);
                bnkv_dequant_to_f16(*zh_lb, sh.Hkv, sh.D, k_lo, k_cnt, stage_k, stage_v, s, d_mask, r, tail_from);
            } else {
                bnkv_dequant_to_f16(*zh_lb, sh.Hkv, sh.D, k_lo, k_cnt, stage_k, stage_v, s);
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(stage_k, host_k + (size_t) k_lo * sh.Hkv * sh.D, (size_t) k_cnt * row_bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(stage_v, host_v + (size_t) k_lo * sh.Hkv * sh.D, (size_t) k_cnt * row_bytes,
                                       cudaMemcpyHostToDevice, s));
        }
        qsa_attn_prefill_staged_k<<<dim3(t1 - t0, sh.Hkv), 128, 0, s>>>(
            q, stage_k, stage_v, qfull_gate, sel, n_sel, acc_ml, out, t0, sh.H, sh.Hkv, r,
            sh.top_blocks, pos0, k_lo, k_hi, scale, k_lo == 0 ? 1 : 0, k_hi >= n_tot ? 1 : 0);
    }
}

}  // namespace bnk
