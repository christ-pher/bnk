// Inkling 2's attention on the tensor cores (sm_70 mma.m8n8k4), after dense/dense_attn.cu: a block is 8 query rows
// x the G query heads of one KV head (a warp each), over one split of the keys; each 32-key tile of K and V goes
// through shared memory once for all of them. Inkling's parts: head dim 128, the caches as rings (a key's cell is
// its position modulo the ring), the window (keys at most window - 1 positions back), the relative-position bias
// gathered from a per-(row, head) table by distance (llama.cpp's dense bias: R . rel_bias[min(d, extent)] - sink,
// the sink logit folded in), and the sink's zero logit in the softmax's denominator. No output gate here.
//
// Fragment layout as dense_attn.cu: a warp is 4 quad pairs (qp = (lane >> 2) & 3) each computing an 8 x 8 tile;
// thread j = (lane & 3) | ((lane >> 4) << 2) supplies 4 consecutive k values of row j (A) and of column j (B); a
// thread holds c[i] for row (lane & 1) + (i & 2) + ((lane >> 4) << 2) and column (i & 4) + (lane & 2) + (i & 1).
#include "inkling/ink_attn.h"
#include "kernels/bnkv.h"

#include <cfloat>
#include <stdexcept>

#include "kernels/cutlass_opt.cuh"
#include "kernels/gemv.h"
#include "kernels/mma.cuh"
#include "core/util.h"

namespace bnk {

namespace {

constexpr int kD = 128, kRows = 8, kKeys = 32;
constexpr int kKS = kD + 8;      // K tile row stride (halves)
constexpr int kVS = kKeys + 4;   // V^T row stride (halves)
constexpr float kLog2e = 1.4426950408889634f;

struct Pos0 {
    int value;
    const int * dev;
    __device__ __forceinline__ int get() const { return dev ? *dev : value; }
};

// table[t][h][d] = (R[t][h] . rel_bias[d] - sink[t][h]) * log2(e) for d < extent, -sink * log2(e) at d = extent;
// a block: 256 distances x 32 (t, h) rows, both operands in shared memory (n_rel = 16)
__global__ void k_rel_table(const float * R, int64_t ldr, const float * sink, int64_t lds, const float * rel_bias,
                            int TH, int H, int n_rel, int extent, float * table) {
    __shared__ float rb[256][17];
    __shared__ float rr[32][17];
    const int d0 = blockIdx.x * 256, th0 = blockIdx.y * 32;
    for (int i = threadIdx.x; i < 256 * n_rel; i += blockDim.x) {
        const int d = d0 + i / n_rel;
        rb[i / n_rel][i % n_rel] = d < extent ? rel_bias[(int64_t) d * n_rel + i % n_rel] : 0.f;
    }
    for (int i = threadIdx.x; i < 32 * n_rel; i += blockDim.x) {
        const int th = th0 + i / n_rel;
        rr[i / n_rel][i % n_rel] = th < TH ? R[(int64_t) (th / H) * ldr + (th % H) * n_rel + i % n_rel] : 0.f;
    }
    __syncthreads();
    const int d = d0 + threadIdx.x;
    if (d > extent) return;
    for (int r = 0; r < 32 && th0 + r < TH; ++r) {
        float b = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) b += rr[r][i] * rb[threadIdx.x][i];
        const int th = th0 + r;
        table[(int64_t) th * (extent + 1) + d] = (b - sink[(int64_t) (th / H) * lds + th % H]) * kLog2e;
    }
}

// decode windows (few rows): a block per (t, h) row, a thread per distance
__global__ void k_rel_table_small(const float * R, int64_t ldr, const float * sink, int64_t lds, const float * rel_bias,
                                  int H, int n_rel, int extent, float * table) {
    __shared__ float r[16];
    const int th = blockIdx.y, t = th / H, h = th % H;
    if (threadIdx.x < 16) r[threadIdx.x] = R[(int64_t) t * ldr + h * n_rel + threadIdx.x];
    __syncthreads();
    const float sk = sink[(int64_t) t * lds + h];
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d > extent) return;
    float b = 0;
    if (d < extent) {
        const float4 * rb = (const float4 *) (rel_bias + (int64_t) d * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = rb[i];
            b += r[4 * i] * v.x + r[4 * i + 1] * v.y + r[4 * i + 2] * v.z + r[4 * i + 3] * v.w;
        }
    }
    table[(int64_t) th * (extent + 1) + d] = (b - sk) * kLog2e;
}

// RG row groups of 8 a block (prompt chunks: 4, so each K / V tile in shared memory serves 32 rows, not 8); a warp
// is one (row group, query head) pair
template <int G, int RG, typename CutlassTag = cutlass_tag_t<RG == 1>>
__global__ void __launch_bounds__(32 * G * RG) k_attn_tc(const float * __restrict__ q, const half * __restrict__ kc,
        const half * __restrict__ vc, const float * __restrict__ table, float * __restrict__ out,
        float * __restrict__ part_o, float * __restrict__ part_ml, int N, int H, int Hkv, int ring, int extent,
        int window, Pos0 p0, float scale, int nsplit, int64_t ldq, int flags, int k_off = 0, int k_lim = 0) {
    const bool uniform = flags & 1, sinkless = flags & 2;
    __shared__ __align__(16) half ks[kKeys * kKS];
    __shared__ __align__(16) half vt[kD * kVS];
    __shared__ __align__(16) half ps[G * RG][kRows * kKeys];
    constexpr int kThreads = 32 * G * RG;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int hk = blockIdx.y, h = hk * G + warp % G, split = blockIdx.z;
    const int pos0 = p0.get();
    const int rb0 = blockIdx.x * kRows * RG;          // the block's first row
    const int r0 = rb0 + (warp / G) * kRows;          // this warp's
    const int my_row = r0 + j;
    const int n_kv_raw = uniform ? pos0 + N : min(pos0 + N, pos0 + rb0 + kRows * RG);
    const int n_kv = k_lim > 0 ? min(n_kv_raw, k_lim) : n_kv_raw;
    const int lo = k_lim > 0 ? k_off : (window > 0 ? max(0, (uniform ? pos0 + N - 1 : pos0 + rb0) - window + 1) : 0);
    const int span = max(0, n_kv - lo);
    const bool write_part = (nsplit > 1) || (k_lim > 0);
    const int per = nsplit > 1 ? ((span + nsplit - 1) / nsplit + kKeys - 1) / kKeys * kKeys : span;
    const int kbeg = lo + split * per, kend = min(n_kv, kbeg + per);
    const int KVD = Hkv * kD;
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
        const float * qr = q + (int64_t) rr * ldq + (int64_t) h * kD + qp * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = *(const float4 *) (qr + 4 * i);
            qa[2 * i] = h2u(__floats2half2_rn(sat_h(f.x * scale2), sat_h(f.y * scale2)));
            qa[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z * scale2), sat_h(f.w * scale2)));
        }
    }
    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;
    const int qpos0 = uniform ? pos0 + N - 1 : pos0 + r0 + crow0, qpos1 = uniform ? qpos0 : qpos0 + 2;
    const int trow0 = min(r0 + crow0, N - 1), trow1 = min(r0 + crow1, N - 1);
    const float * tab0 = table ? table + ((int64_t) trow0 * H + h) * (extent + 1) : nullptr;
    const float * tab1 = table ? table + ((int64_t) trow1 * H + h) * (extent + 1) : nullptr;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.f, l1 = 0.f;
    // far tiles (every key at least extent back from every row of the block, none masked): the bias is the rows'
    // constant tab[extent] and no mask applies (the bulk of a long context's full-attention keys)
    const int minq = uniform ? pos0 + N - 1 : pos0 + rb0;
    const int maxq = uniform ? minq : pos0 + rb0 + kRows * RG - 1;
    const int far_end = minq - (table ? extent : 0) + 1;   // tiles ending at or before this are far
    const float fb0 = tab0 ? tab0[extent] : 0.f, fb1 = tab1 ? tab1[extent] : 0.f;
    float o[4][8];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[n][i] = 0.f;

    for (int k0 = kbeg; k0 < kend; k0 += kKeys) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < kKeys * (kD / 8); idx += kThreads) {
            const int key = idx / (kD / 8), c8 = idx % (kD / 8);
            const int kk = min(k0 + key, kend - 1);
            const int cell = k_lim > 0 ? (kk - k_off) : (kk % ring);
            *(uint4 *) (ks + key * kKS + c8 * 8) = *(const uint4 *) (kc + (int64_t) cell * KVD + hk * kD + c8 * 8);
        }
        for (int idx = threadIdx.x; idx < kKeys * (kD / 8); idx += kThreads) {
            const int key = idx % kKeys, c8 = idx / kKeys;
            const int kk = min(k0 + key, kend - 1);
            const int cell = k_lim > 0 ? (kk - k_off) : (kk % ring);
            const uint4 v = *(const uint4 *) (vc + (int64_t) cell * KVD + hk * kD + c8 * 8);
            const half * vh = (const half *) &v;
#pragma unroll
            for (int i = 0; i < 8; ++i) vt[(c8 * 8 + i) * kVS + key] = vh[i];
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
        // the bias by distance, and the masks (causal, window, the split's end)
        const bool far_tile = k0 + kKeys <= kend && k0 + kKeys <= far_end && (window <= 0 || maxq - k0 < window);
        if (far_tile) {
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) s[st][i] += (i & 2) ? fb1 : fb0;
        } else
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = k0 + st * 8 + (i & 4) + (lane & 2) + (i & 1);
                const bool r1 = (i & 2) != 0;
                const int qpos = r1 ? qpos1 : qpos0;
                const int d = qpos - key;
                if (d < 0 || key >= kend || (window > 0 && d >= window)) {
                    s[st][i] = -FLT_MAX;
                } else {
                    if (table) {
                        const float * tab = r1 ? tab1 : tab0;
                        s[st][i] += tab[d < extent ? d : extent];
                    }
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
            const uint2 v = *(const uint2 *) (ps[warp] + j * kKeys + sstep * 4);
            pa[sstep][0] = v.x;
            pa[sstep][1] = v.y;
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const half * vr = vt + ((qp + 4 * n) * 8 + j) * kVS;
#pragma unroll
            for (int sstep = 0; sstep < 8; ++sstep) {
                const uint2 b = *(const uint2 *) (vr + sstep * 4);
                mma884(o[n], pa[sstep][0], pa[sstep][1], b.x, b.y);
            }
        }
    }
    if (!write_part) {   // with the sink's zero logit: M = max(m, 0), L = l 2^(m - M) + 2^(-M)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) ? crow1 : crow0;
            const int row = r0 + rr;
            if (row >= N) continue;
            const float m = (i & 2) ? m1 : m0, l = (i & 2) ? l1 : l0;
            const float M = sinkless ? m : fmaxf(m, 0.f), c = l > 0.f ? exp2f(m - M) : 0.f;
            const float inv = 1.f / (l * c + (sinkless ? 0.f : exp2f(-M)));
            float * orow = out + ((int64_t) row * H + h) * kD;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int d = (qp + 4 * n) * 8 + (i & 4) + (lane & 2) + (i & 1);
                orow[d] = o[n][i] * c * inv;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) ? crow1 : crow0;
            const int row = r0 + rr;
            if (row >= N) continue;
            const int64_t th = ((int64_t) split * N + row) * H + h;
            float * po = part_o + th * kD;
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

// Prompt chunks: as k_attn_tc, but each quad pair scores its own 8 keys of the tile over the whole head (Q . K
// without the cross-pair sums, and each score's softmax work done once, not by all four pairs)
template <int G, int RG>
__global__ void __launch_bounds__(32 * G * RG) k_attn_tc_keys(const float * __restrict__ q, const half * __restrict__ kc,
        const half * __restrict__ vc, const float * __restrict__ table, float * __restrict__ out,
        float * __restrict__ part_o, float * __restrict__ part_ml, int N, int H, int Hkv, int ring, int extent,
        int window, Pos0 p0, float scale, int nsplit, int64_t ldq, int flags, int k_off = 0, int k_lim = 0) {
    const bool uniform = flags & 1, sinkless = flags & 2;
    __shared__ __align__(16) half ks[kKeys * kKS];
    __shared__ __align__(16) half vt[kD * kVS];
    __shared__ __align__(16) half ps[G * RG][kRows * kKeys];
    constexpr int kThreads = 32 * G * RG;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int hk = blockIdx.y, h = hk * G + warp % G, split = blockIdx.z;
    const int pos0 = p0.get();
    const int rb0 = blockIdx.x * kRows * RG;          // the block's first row
    const int r0 = rb0 + (warp / G) * kRows;          // this warp's
    const int my_row = r0 + j;
    const int n_kv_raw = uniform ? pos0 + N : min(pos0 + N, pos0 + rb0 + kRows * RG);
    const int n_kv = k_lim > 0 ? min(n_kv_raw, k_lim) : n_kv_raw;
    const int lo = k_lim > 0 ? k_off : (window > 0 ? max(0, (uniform ? pos0 + N - 1 : pos0 + rb0) - window + 1) : 0);
    const int span = max(0, n_kv - lo);
    const bool write_part = (nsplit > 1) || (k_lim > 0);
    const int per = nsplit > 1 ? ((span + nsplit - 1) / nsplit + kKeys - 1) / kKeys * kKeys : span;
    const int kbeg = lo + split * per, kend = min(n_kv, kbeg + per);
    const int KVD = Hkv * kD;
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
    uint32_t qa[64];
    {
        const int rr = min(my_row, N - 1);
        const float * qr = q + (int64_t) rr * ldq + (int64_t) h * kD;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float4 f = *(const float4 *) (qr + 4 * i);
            qa[2 * i] = h2u(__floats2half2_rn(sat_h(f.x * scale2), sat_h(f.y * scale2)));
            qa[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z * scale2), sat_h(f.w * scale2)));
        }
    }
    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;
    const int qpos0 = uniform ? pos0 + N - 1 : pos0 + r0 + crow0, qpos1 = uniform ? qpos0 : qpos0 + 2;
    const int trow0 = min(r0 + crow0, N - 1), trow1 = min(r0 + crow1, N - 1);
    const float * tab0 = table ? table + ((int64_t) trow0 * H + h) * (extent + 1) : nullptr;
    const float * tab1 = table ? table + ((int64_t) trow1 * H + h) * (extent + 1) : nullptr;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.f, l1 = 0.f;
    // far tiles (every key at least extent back from every row of the block, none masked): the bias is the rows'
    // constant tab[extent] and no mask applies (the bulk of a long context's full-attention keys)
    const int minq = uniform ? pos0 + N - 1 : pos0 + rb0;
    const int maxq = uniform ? minq : pos0 + rb0 + kRows * RG - 1;
    const int far_end = minq - (table ? extent : 0) + 1;   // tiles ending at or before this are far
    const float fb0 = tab0 ? tab0[extent] : 0.f, fb1 = tab1 ? tab1[extent] : 0.f;
    float o[4][8];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[n][i] = 0.f;

    for (int k0 = kbeg; k0 < kend; k0 += kKeys) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < kKeys * (kD / 8); idx += kThreads) {
            const int key = idx / (kD / 8), c8 = idx % (kD / 8);
            const int kk = min(k0 + key, kend - 1);
            const int cell = k_lim > 0 ? (kk - k_off) : (kk % ring);
            *(uint4 *) (ks + key * kKS + c8 * 8) = *(const uint4 *) (kc + (int64_t) cell * KVD + hk * kD + c8 * 8);
        }
        for (int idx = threadIdx.x; idx < kKeys * (kD / 8); idx += kThreads) {
            const int key = idx % kKeys, c8 = idx / kKeys;
            const int kk = min(k0 + key, kend - 1);
            const int cell = k_lim > 0 ? (kk - k_off) : (kk % ring);
            const uint4 v = *(const uint4 *) (vc + (int64_t) cell * KVD + hk * kD + c8 * 8);
            const half * vh = (const half *) &v;
#pragma unroll
            for (int i = 0; i < 8; ++i) vt[(c8 * 8 + i) * kVS + key] = vh[i];
        }
        __syncthreads();
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = 0.f;
        {
            const half * kr = ks + (qp * 8 + j) * kKS;   // this pair's key j
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const uint4 kv = *(const uint4 *) (kr + c * 8);
                mma884(s, qa[4 * c], qa[4 * c + 1], kv.x, kv.y);
                mma884(s, qa[4 * c + 2], qa[4 * c + 3], kv.z, kv.w);
            }
        }
        // the bias by distance, and the masks (causal, window, the split's end)
        const bool far_tile = k0 + kKeys <= kend && k0 + kKeys <= far_end && (window <= 0 || maxq - k0 < window);
        if (far_tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] += (i & 2) ? fb1 : fb0;
        } else
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = k0 + qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                const bool r1 = (i & 2) != 0;
                const int qpos = r1 ? qpos1 : qpos0;
                const int d = qpos - key;
                if (d < 0 || key >= kend || (window > 0 && d >= window)) {
                    s[i] = -FLT_MAX;
                } else {
                    if (table) {
                        const float * tab = r1 ? tab1 : tab0;
                        s[i] += tab[d < extent ? d : extent];
                    }
                }
            }
        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i & 2) tm1 = fmaxf(tm1, s[i]); else tm0 = fmaxf(tm0, s[i]);
        }
#pragma unroll
        for (int x = 2; x <= 8; x <<= 1) {   // the row's columns: lane bit 1 and the pairs (bits 2, 3)
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, x));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, x));
        }
        const float mn0 = fmaxf(m0, tm0), mn1 = fmaxf(m1, tm1);
        const float c0 = mn0 == -FLT_MAX ? 1.f : exp2f(m0 - mn0), c1 = mn1 == -FLT_MAX ? 1.f : exp2f(m1 - mn1);
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool r1 = (i & 2) != 0;
            const float mn = r1 ? mn1 : mn0;
            const float p = (s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.f : exp2f(s[i] - mn);
            s[i] = p;
            if (r1) sum1 += p; else sum0 += p;
        }
#pragma unroll
        for (int x = 2; x <= 8; x <<= 1) {
            sum0 += __shfl_xor_sync(0xffffffff, sum0, x);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, x);
        }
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
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) ? crow1 : crow0, key = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
            ps[warp][rr * kKeys + key] = __float2half_rn(s[i]);
        }
        __syncwarp();
        uint32_t pa[8][2];
#pragma unroll
        for (int sstep = 0; sstep < 8; ++sstep) {
            const uint2 v = *(const uint2 *) (ps[warp] + j * kKeys + sstep * 4);
            pa[sstep][0] = v.x;
            pa[sstep][1] = v.y;
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const half * vr = vt + ((qp + 4 * n) * 8 + j) * kVS;
#pragma unroll
            for (int sstep = 0; sstep < 8; ++sstep) {
                const uint2 b = *(const uint2 *) (vr + sstep * 4);
                mma884(o[n], pa[sstep][0], pa[sstep][1], b.x, b.y);
            }
        }
    }
    if (!write_part) {   // with the sink's zero logit: M = max(m, 0), L = l 2^(m - M) + 2^(-M)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) ? crow1 : crow0;
            const int row = r0 + rr;
            if (row >= N) continue;
            const float m = (i & 2) ? m1 : m0, l = (i & 2) ? l1 : l0;
            const float M = sinkless ? m : fmaxf(m, 0.f), c = l > 0.f ? exp2f(m - M) : 0.f;
            const float inv = 1.f / (l * c + (sinkless ? 0.f : exp2f(-M)));
            float * orow = out + ((int64_t) row * H + h) * kD;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int d = (qp + 4 * n) * 8 + (i & 4) + (lane & 2) + (i & 1);
                orow[d] = o[n][i] * c * inv;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) ? crow1 : crow0;
            const int row = r0 + rr;
            if (row >= N) continue;
            const int64_t th = ((int64_t) split * N + row) * H + h;
            float * po = part_o + th * kD;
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

// out = (sum_s O_s c_s) / (sum_s l_s c_s + 2^(-M)), c_s = 2^(m_s - M), M over the splits and the sink's 0
__global__ void k_attn_combine(const float * __restrict__ part_o, const float * __restrict__ part_ml,
                               float * __restrict__ out, int N, int H, int nsplit, int sinkless) {
    const int th = blockIdx.x, i = threadIdx.x;
    float M = sinkless ? -FLT_MAX : 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const int64_t e = ((int64_t) s * N * H + th) * 2;
        if (part_ml[e + 1] > 0.f) M = fmaxf(M, part_ml[e]);
    }
    float L = sinkless ? 0.f : exp2f(-M), o = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const int64_t e = ((int64_t) s * N * H + th) * 2;
        const float l = part_ml[e + 1];
        if (l == 0.f) continue;
        const float c = exp2f(part_ml[e] - M);
        L += l * c;
        o += part_o[((int64_t) s * N * H + th) * kD + i] * c;
    }
    out[(int64_t) th * kD + i] = o / L;
}

// Merge tile (tile_o, tile_ml) into running (acc_o, acc_ml) in log2 space
__global__ void k_ink_tile_merge(float * __restrict__ acc_o, float * __restrict__ acc_ml,
                                 const float * __restrict__ tile_o, const float * __restrict__ tile_ml,
                                 int first_tile) {
    const int th = blockIdx.x;
    const int i = threadIdx.x;
    const float mt = tile_ml[th * 2], lt = tile_ml[th * 2 + 1];
    if (first_tile) {
        acc_o[(int64_t) th * kD + i] = lt > 0.f ? tile_o[(int64_t) th * kD + i] : 0.f;
        if (i == 0) { acc_ml[th * 2] = mt; acc_ml[th * 2 + 1] = lt; }
        return;
    }
    if (lt <= 0.f) return;
    const float ma = acc_ml[th * 2], la = acc_ml[th * 2 + 1];
    if (la <= 0.f) {
        acc_o[(int64_t) th * kD + i] = tile_o[(int64_t) th * kD + i];
        if (i == 0) { acc_ml[th * 2] = mt; acc_ml[th * 2 + 1] = lt; }
        return;
    }
    const float M = fmaxf(ma, mt);
    const float ca = exp2f(ma - M), ct = exp2f(mt - M);
    acc_o[(int64_t) th * kD + i] = acc_o[(int64_t) th * kD + i] * ca + tile_o[(int64_t) th * kD + i] * ct;
    if (i == 0) {
        acc_ml[th * 2] = M;
        acc_ml[th * 2 + 1] = la * ca + lt * ct;
    }
}

// Finalize running (acc_o, acc_ml) with Inkling's virtual 0.0 sink logit
__global__ void k_ink_tile_finalize(const float * __restrict__ acc_o, const float * __restrict__ acc_ml,
                                    float * __restrict__ out) {
    const int th = blockIdx.x;
    const int i = threadIdx.x;
    const float ma = acc_ml[th * 2], la = acc_ml[th * 2 + 1];
    const float M = fmaxf(ma, 0.f);
    const float ca = la > 0.f ? exp2f(ma - M) : 0.f;
    const float inv = 1.f / (la * ca + exp2f(-M));
    out[(int64_t) th * kD + i] = acc_o[(int64_t) th * kD + i] * ca * inv;
}

template <int G>
void launch(const float * q, const half * kc, const half * vc, const float * table, float * out, float * part_o,
            float * part_ml, int N, int H, int Hkv, int ring, int extent, int window, Pos0 p0, float scale, int nsplit,
            int64_t ldq, int flags, cudaStream_t s, int k_off = 0, int k_lim = 0) {
    static const int rg_env = env_int("BNK_INK_ATTN_RG", 4);
    if (N >= 128 && rg_env == 4) {   // prompt chunks: 32 rows a block
        constexpr int RG = 4;
        const dim3 grid((N + kRows * RG - 1) / (kRows * RG), Hkv, nsplit);
        static const bool keys_env = env_int("BNK_INK_ATTN_KEYS", 1) != 0;
        if (keys_env)
            k_attn_tc_keys<G, RG><<<grid, 32 * G * RG, 0, s>>>(q, kc, vc, table, out, part_o, part_ml, N, H, Hkv, ring,
                                                               extent, window, p0, scale, nsplit, ldq, flags, k_off, k_lim);
        else
            k_attn_tc<G, RG><<<grid, 32 * G * RG, 0, s>>>(q, kc, vc, table, out, part_o, part_ml, N, H, Hkv, ring, extent,
                                                          window, p0, scale, nsplit, ldq, flags, k_off, k_lim);
    } else {
        const dim3 grid((N + kRows - 1) / kRows, Hkv, nsplit);
        k_attn_tc<G, 1><<<grid, 32 * G, 0, s>>>(q, kc, vc, table, out, part_o, part_ml, N, H, Hkv, ring, extent, window,
                                                p0, scale, nsplit, ldq, flags, k_off, k_lim);
    }
    if (nsplit > 1) k_attn_combine<<<N * H, kD, 0, s>>>(part_o, part_ml, out, N, H, nsplit, (flags & 2) ? 1 : 0);
}

}  // namespace

size_t ink_attn_scratch_floats(int T, int H, int extent, int max_splits) {
    return (size_t) T * H * (extent + 1) + (size_t) max_splits * T * H * (kD + 2);
}

void ink_attention_tc(const float * q, const float * R, const float * sink, const half * K, const half * V, int ring,
                      const float * rel_bias, int extent, int n_rel, int window, const int * pos0_dev, int pos0,
                      int T, int H, int KVH, int D, float scale, int nsplit, float * out, float * scratch,
                      cudaStream_t s, int64_t ldq, int64_t ldr, int64_t lds) {
    if (!ldq) ldq = (int64_t) H * D;
    if (!ldr) ldr = (int64_t) H * n_rel;
    if (!lds) lds = H;
    if (D != kD || H % KVH || n_rel > 32) throw std::runtime_error("ink_attention_tc: unsupported shape");
    float * table = scratch;
    float * part_o = scratch + (size_t) T * H * (extent + 1);
    float * part_ml = part_o + (size_t) nsplit * T * H * kD;
    if (n_rel != 16) throw std::runtime_error("ink_attention_tc: 16 relative channels");
    if (T * H <= 256)
        k_rel_table_small<<<dim3((extent + 256) / 256, T * H), 256, 0, s>>>(R, ldr, sink, lds, rel_bias, H, n_rel, extent, table);
    else
        k_rel_table<<<dim3((extent + 256) / 256, (T * H + 31) / 32), 256, 0, s>>>(R, ldr, sink, lds, rel_bias, T * H, H, n_rel,
                                                                                  extent, table);
    const Pos0 p0{pos0, pos0_dev};
    switch (H / KVH) {
        case 1: launch<1>(q, K, V, table, out, part_o, part_ml, T, H, KVH, ring, extent, window, p0, scale, nsplit, ldq, 0, s); break;
        case 2: launch<2>(q, K, V, table, out, part_o, part_ml, T, H, KVH, ring, extent, window, p0, scale, nsplit, ldq, 0, s); break;
        case 3: launch<3>(q, K, V, table, out, part_o, part_ml, T, H, KVH, ring, extent, window, p0, scale, nsplit, ldq, 0, s); break;
        case 4: launch<4>(q, K, V, table, out, part_o, part_ml, T, H, KVH, ring, extent, window, p0, scale, nsplit, ldq, 0, s); break;
        default: throw std::runtime_error("ink_attention_tc: query heads per KV head");
    }
    check_launch("ink_attention_tc");
}

void ink_rel_table(const float * R, const float * sink, const float * rel_bias, int extent, int n_rel, int T, int H,
                   float * table, cudaStream_t s, int64_t ldr, int64_t lds) {
    if (!ldr) ldr = (int64_t) H * n_rel;
    if (!lds) lds = H;
    if (n_rel != 16) throw std::runtime_error("ink_rel_table: 16 relative channels");
    if (T * H <= 256)
        k_rel_table_small<<<dim3((extent + 256) / 256, T * H), 256, 0, s>>>(R, ldr, sink, lds, rel_bias, H, n_rel, extent, table);
    else
        k_rel_table<<<dim3((extent + 256) / 256, (T * H + 31) / 32), 256, 0, s>>>(R, ldr, sink, lds, rel_bias, T * H, H, n_rel,
                                                                                  extent, table);
}

void ink_attention_prefill_staged(const float * q, const float * R, const float * sink, const half * host_k,
                                  const half * host_v, const float * rel_bias, int extent, int n_rel, int pos0, int T,
                                  int H, int KVH, int D, float scale, float * out, float * scratch, half * stage_k,
                                  half * stage_v, cudaStream_t s, int64_t ldq, int64_t ldr, int64_t lds,
                                  const BnkvLayerBuf * zh_lb) {
    if (!ldq) ldq = (int64_t) H * D;
    if (!ldr) ldr = (int64_t) H * n_rel;
    if (!lds) lds = H;
    if (D != kD || H % KVH || n_rel != 16) throw std::runtime_error("ink_attention_prefill_staged: unsupported shape");
    float * table = scratch;
    float * acc_o = scratch + (size_t) T * H * (extent + 1);
    float * acc_ml = acc_o + (size_t) T * H * kD;
    float * tile_o = acc_ml + (size_t) T * H * 2;
    float * tile_ml = tile_o + (size_t) T * H * kD;
    ink_rel_table(R, sink, rel_bias, extent, n_rel, T, H, table, s, ldr, lds);

    const int n_tot = pos0 + T;
    const size_t row_bytes = (size_t) KVH * kD * sizeof(half);
    const Pos0 p0{pos0, nullptr};
    const bool use_zh = zh_lb && zh_lb->needs_dequant_prefill();
    bool first = true;
    for (int k_off = 0; k_off < n_tot; k_off += kInkStageTokens) {
        const int k_cnt = std::min(kInkStageTokens, n_tot - k_off);
        const int k_lim = k_off + k_cnt;
        if (use_zh) {
            bnkv_dequant_to_f16(*zh_lb, KVH, kD, k_off, k_cnt, stage_k, stage_v, s);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(stage_k, host_k + (size_t) k_off * KVH * kD, (size_t) k_cnt * row_bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(stage_v, host_v + (size_t) k_off * KVH * kD, (size_t) k_cnt * row_bytes,
                                       cudaMemcpyHostToDevice, s));
        }
        switch (H / KVH) {
            case 1: launch<1>(q, stage_k, stage_v, table, nullptr, tile_o, tile_ml, T, H, KVH, k_cnt, extent, 0, p0, scale, 1, ldq, 0, s, k_off, k_lim); break;
            case 2: launch<2>(q, stage_k, stage_v, table, nullptr, tile_o, tile_ml, T, H, KVH, k_cnt, extent, 0, p0, scale, 1, ldq, 0, s, k_off, k_lim); break;
            case 3: launch<3>(q, stage_k, stage_v, table, nullptr, tile_o, tile_ml, T, H, KVH, k_cnt, extent, 0, p0, scale, 1, ldq, 0, s, k_off, k_lim); break;
            case 4: launch<4>(q, stage_k, stage_v, table, nullptr, tile_o, tile_ml, T, H, KVH, k_cnt, extent, 0, p0, scale, 1, ldq, 0, s, k_off, k_lim); break;
            default: throw std::runtime_error("ink_attention_prefill_staged: unsupported GQA ratio");
        }
        k_ink_tile_merge<<<T * H, kD, 0, s>>>(acc_o, acc_ml, tile_o, tile_ml, first ? 1 : 0);
        first = false;
    }
    k_ink_tile_finalize<<<T * H, kD, 0, s>>>(acc_o, acc_ml, out);
    check_launch("ink_attention_prefill_staged");
}

void ink_attention_plain(const float * q, int64_t ldq, const half * K, const half * V, int ring, int window,
                         const int * pos0_dev, int pos0, int T, int H, int KVH, float scale, bool uniform, int nsplit,
                         float * out, float * scratch, cudaStream_t s) {
    float * part_o = scratch;
    float * part_ml = part_o + (size_t) nsplit * T * H * kD;
    const Pos0 p0{pos0, pos0_dev};
    const int flags = (uniform ? 1 : 0) | 2;
    switch (H / KVH) {
        case 1: launch<1>(q, K, V, nullptr, out, part_o, part_ml, T, H, KVH, ring, 0, window, p0, scale, nsplit, ldq, flags, s); break;
        case 2: launch<2>(q, K, V, nullptr, out, part_o, part_ml, T, H, KVH, ring, 0, window, p0, scale, nsplit, ldq, flags, s); break;
        case 3: launch<3>(q, K, V, nullptr, out, part_o, part_ml, T, H, KVH, ring, 0, window, p0, scale, nsplit, ldq, flags, s); break;
        case 4: launch<4>(q, K, V, nullptr, out, part_o, part_ml, T, H, KVH, ring, 0, window, p0, scale, nsplit, ldq, flags, s); break;
        default: throw std::runtime_error("ink_attention_plain: query heads per KV head");
    }
    check_launch("ink_attention_plain");
}

}  // namespace bnk
