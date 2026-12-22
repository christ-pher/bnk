#include "kernels/bnkv.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/util.h"
#include "kernels/actq.cuh"
#include "kernels/bnkv.cuh"
#include "kernels/mma.cuh"

namespace bnk {

float bnkv_tau() {
    static const float v = [] {
        const char * e = std::getenv("BNK_BNKV_TAU");
        if (!e || !e[0]) e = std::getenv("BNK_DREA_TAU");
        if (e && e[0]) {
            const float f = std::strtof(e, nullptr);
            if (f > 0.f && f < 1.f) return f;
        }
        return 1e-3f;   // 46-69x tighter KL than Q8 on Muse 32K (mean KL ~0.00002, max KL 0.0030, 99.7% exact top-1!)
    }();
    return v;
}

static size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

size_t bnkv_scratch_bytes(int max_W, int H, int Hkv, int D, int max_ctx) {
    const int max_tiles = (max_ctx + kBnkvTile - 1) / kBnkvTile + 2;
    const int score_cap = std::max(max_tiles, kBnkvSparseScoreCap);
    size_t sz = 0;
    const size_t WH = (size_t) max_W * H;
    const size_t Hkv_s = (size_t) Hkv;
    sz += align256(WH * D * sizeof(float));
    sz += align256(WH * sizeof(float));
    sz += align256((size_t) (kBnkvSplitsMax + kBnkvPass0Splits) * WH * D * sizeof(float));
    sz += align256((size_t) (kBnkvSplitsMax + kBnkvPass0Splits) * WH * 2 * sizeof(float));
    sz += align256(WH * 2 * sizeof(float));
    sz += align256(WH * D * sizeof(float));
    sz += align256((size_t) H * max_W * score_cap * sizeof(half));
    sz += align256(Hkv_s * max_tiles * sizeof(int32_t));
    sz += align256(Hkv_s * max_tiles * sizeof(uint32_t));
    sz += align256(Hkv_s * sizeof(int32_t));
    sz += align256(Hkv_s * kBnkvMaxRef * sizeof(int32_t));
    sz += align256(Hkv_s * kBnkvMaxRef * sizeof(uint16_t));
    sz += align256(Hkv_s * sizeof(int32_t));
    sz += align256(Hkv_s * kBnkvMaxRef * D * sizeof(half));
    sz += align256(Hkv_s * kBnkvMaxRef * D * sizeof(half));
    sz += align256(Hkv_s * kBnkvMaxRef * (D / 2) * sizeof(uint8_t));
    sz += align256(Hkv_s * kBnkvMaxRef * (D / 2) * sizeof(uint8_t));
    sz += align256(Hkv_s * kBnkvMaxRef * sizeof(half));
    sz += align256(Hkv_s * kBnkvMaxRef * sizeof(half));
    sz += align256(Hkv_s * kBnkvMaxRef * sizeof(uint8_t));
    sz += align256(sizeof(uint32_t));
    return sz;
}

void bnkv_scratch_bind(BnkvScratch & sc, void * base, int max_W, int H, int Hkv, int D, int max_ctx) {
    const int max_tiles = (max_ctx + kBnkvTile - 1) / kBnkvTile + 2;
    const int score_cap = std::max(max_tiles, kBnkvSparseScoreCap);
    sc.max_tiles = max_tiles;
    sc.max_W = max_W;
    uint8_t * p = (uint8_t *) base;
    auto take = [&](size_t bytes) -> void * {
        void * r = p;
        p += align256(bytes);
        return r;
    };
    const size_t WH = (size_t) max_W * H;
    const size_t Hkv_s = (size_t) Hkv;
    sc.q_rot = (float *) take(WH * D * sizeof(float));
    sc.q_dot_mu = (float *) take(WH * sizeof(float));
    sc.part_o = (float *) take((size_t) (kBnkvSplitsMax + kBnkvPass0Splits) * WH * D * sizeof(float));
    sc.part_ml = (float *) take((size_t) (kBnkvSplitsMax + kBnkvPass0Splits) * WH * 2 * sizeof(float));
    sc.global_ml = (float *) take(WH * 2 * sizeof(float));
    sc.out_coarse = (float *) take(WH * D * sizeof(float));
    sc.tile_max = (half *) take((size_t) H * max_W * score_cap * sizeof(half));
    sc.active_tiles = (int32_t *) take(Hkv_s * max_tiles * sizeof(int32_t));
    sc.active_mask = (uint32_t *) take(Hkv_s * max_tiles * sizeof(uint32_t));
    sc.active_cnt = (int32_t *) take(Hkv_s * sizeof(int32_t));
    sc.ref_tok = (int32_t *) take(Hkv_s * kBnkvMaxRef * sizeof(int32_t));
    sc.ref_tmask = (uint16_t *) take(Hkv_s * kBnkvMaxRef * sizeof(uint16_t));
    sc.ref_cnt = (int32_t *) take(Hkv_s * sizeof(int32_t));
    sc.ref_k = (half *) take(Hkv_s * kBnkvMaxRef * D * sizeof(half));
    sc.ref_v = (half *) take(Hkv_s * kBnkvMaxRef * D * sizeof(half));
    sc.ref_kq4 = (uint8_t *) take(Hkv_s * kBnkvMaxRef * (D / 2) * sizeof(uint8_t));
    sc.ref_vq4 = (uint8_t *) take(Hkv_s * kBnkvMaxRef * (D / 2) * sizeof(uint8_t));
    sc.ref_ksc = (half *) take(Hkv_s * kBnkvMaxRef * sizeof(half));
    sc.ref_vsc = (half *) take(Hkv_s * kBnkvMaxRef * sizeof(half));
    sc.ref_miss = (uint8_t *) take(Hkv_s * kBnkvMaxRef * sizeof(uint8_t));
    sc.step_ctr = (uint32_t *) take(sizeof(uint32_t));
}

namespace {

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr int kBnkvRefSplits = 32;

__device__ __forceinline__ float bnkv_sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }

__device__ __forceinline__ half bnkv_f2h(float x) {
    return __float2half_rn(fminf(fmaxf(x, -65504.f), 65504.f));
}

template <int E>
__device__ __forceinline__ void load_f32_lane(const float * row, float (&v)[E]) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const float4 f = ((const float4 *) row)[lane];
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    } else {
        const float4 f0 = ((const float4 *) row)[2 * lane];
        const float4 f1 = ((const float4 *) row)[2 * lane + 1];
        v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
        v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
    }
}

template <int E>
__device__ __forceinline__ void store_f32_lane(float * row, const float (&v)[E]) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        ((float4 *) row)[lane] = make_float4(v[0], v[1], v[2], v[3]);
    } else {
        ((float4 *) row)[2 * lane] = make_float4(v[0], v[1], v[2], v[3]);
        ((float4 *) row)[2 * lane + 1] = make_float4(v[4], v[5], v[6], v[7]);
    }
}

template <int E>
__device__ __forceinline__ void load_f16_lane(const half * row, float (&v)[E]) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint2 raw = ((const uint2 *) row)[lane];
        const float2 a = __half22float2(*(const half2 *) &raw.x);
        const float2 b = __half22float2(*(const half2 *) &raw.y);
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint4 raw = ((const uint4 *) row)[lane];
        const float2 a = __half22float2(*(const half2 *) &raw.x);
        const float2 b = __half22float2(*(const half2 *) &raw.y);
        const float2 c = __half22float2(*(const half2 *) &raw.z);
        const float2 d = __half22float2(*(const half2 *) &raw.w);
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
        v[4] = c.x; v[5] = c.y; v[6] = d.x; v[7] = d.y;
    }
}

template <int E>
__device__ __forceinline__ void store_f16_lane(half * row, const float (&v)[E]) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const half2 a = __halves2half2(bnkv_f2h(v[0]), bnkv_f2h(v[1]));
        const half2 b = __halves2half2(bnkv_f2h(v[2]), bnkv_f2h(v[3]));
        uint2 raw;
        raw.x = *(const uint32_t *) &a;
        raw.y = *(const uint32_t *) &b;
        ((uint2 *) row)[lane] = raw;
    } else {
        const half2 a = __halves2half2(bnkv_f2h(v[0]), bnkv_f2h(v[1]));
        const half2 b = __halves2half2(bnkv_f2h(v[2]), bnkv_f2h(v[3]));
        const half2 c = __halves2half2(bnkv_f2h(v[4]), bnkv_f2h(v[5]));
        const half2 d = __halves2half2(bnkv_f2h(v[6]), bnkv_f2h(v[7]));
        uint4 raw;
        raw.x = *(const uint32_t *) &a;
        raw.y = *(const uint32_t *) &b;
        raw.z = *(const uint32_t *) &c;
        raw.w = *(const uint32_t *) &d;
        ((uint4 *) row)[lane] = raw;
    }
}

template <int E>
__device__ __forceinline__ void copy_f16_lane(const half * src, half * dst) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        ((uint2 *) dst)[lane] = ((const uint2 *) src)[lane];
    } else {
        ((uint4 *) dst)[lane] = ((const uint4 *) src)[lane];
    }
}

template <int E>
__device__ __forceinline__ void copy_q4_lane(const uint8_t * src, uint8_t * dst) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        ((uint16_t *) dst)[lane] = ((const uint16_t *) src)[lane];
    } else {
        ((uint32_t *) dst)[lane] = ((const uint32_t *) src)[lane];
    }
}

// Dedicated non-overlapping cache slots:
//   [0 .. kBnkvSinks)                 -> exact sinks (never evicted!)
//   [kBnkvSinks .. kBnkvSinks+64)     -> exact 64-token local ring (never evicted by Pass-2 writeback!)
//   [kBnkvSinks+64 .. kBnkvCacheCap)  -> direct-mapped exact cache for Pass-2 refined tokens
// Map cold token ID to base of a 2-way set in [kBnkvSinks + kBnkvLocal .. kBnkvCacheCap).
// Sinks occupy [0..16), local sliding ring occupies [16..80), and 4096 x 2-way cold sets occupy [80..8272).
__device__ __forceinline__ int bnkv_cache_set_base(int tok) {
    constexpr int kBase = kBnkvSinks + kBnkvLocal;
    const uint32_t h = (uint32_t) tok * 2654435761u;
    return kBase + ((int) ((h >> 20) & (kBnkvCacheColdSets - 1)) << 1);
}

__device__ __forceinline__ int bnkv_local_slot(int tok) {
    return kBnkvSinks + (tok & (kBnkvLocal - 1));
}

// ------------------------------------------------------------------------------------------------ Reset / Mean / Store
__global__ void bnkv_reset_tags_k(int32_t * tags, uint32_t * stamps, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        tags[i] = -1;
        stamps[i] = 0;
    }
}

template <int E>
__global__ void bnkv_freeze_mean_k(const half * __restrict__ host_k, const half * __restrict__ host_v,
                                   float * __restrict__ mu_k, float * __restrict__ mu_v, int Hkv, int beg, int end) {
    constexpr int D = 32 * E;
    const int hk = blockIdx.x % Hkv;
    const bool is_v = blockIdx.x >= Hkv;
    const half * src = is_v ? host_v : host_k;
    float * dst = (is_v ? mu_v : mu_k) + (int64_t) hk * D;
    float acc[E];
#pragma unroll
    for (int i = 0; i < E; ++i) acc[i] = 0.f;
    for (int p = beg; p < end; ++p) {
        float v[E];
        load_f16_lane<E>(src + ((int64_t) p * Hkv + hk) * D, v);
#pragma unroll
        for (int i = 0; i < E; ++i) acc[i] += v[i];
    }
    const float inv = (end > beg) ? (1.f / (float) (end - beg)) : 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) acc[i] *= inv;
    store_f32_lane<E>(dst, acc);
}

template <int E>
__global__ void bnkv_repack_k(const half * __restrict__ host_k, const half * __restrict__ host_v,
                              const float * __restrict__ mu_k, const float * __restrict__ mu_v,
                              uint8_t * __restrict__ k_q4, half * __restrict__ k_sc, uint8_t * __restrict__ v_q4,
                              half * __restrict__ v_sc, int Hkv, int n_tok) {
    constexpr int D = 32 * E;
    const int pos = blockIdx.x;
    if (pos >= n_tok) return;
    const int hk = blockIdx.y % Hkv;
    const bool is_v = blockIdx.y >= Hkv;
    const int64_t row = (int64_t) pos * Hkv + hk;
    float x[E], mu[E];
    load_f16_lane<E>((is_v ? host_v : host_k) + row * D, x);
    load_f32_lane<E>((is_v ? mu_v : mu_k) + (int64_t) hk * D, mu);
#pragma unroll
    for (int i = 0; i < E; ++i) x[i] -= mu[i];
    bnkv_rht_fwd<E>(x);
    bnkv_quant_pack_warp<E>(x, (is_v ? v_q4 : k_q4) + row * (D / 2), (is_v ? v_sc : k_sc) + row);
}

template <int E>
__global__ void bnkv_store_kv_k(const float * __restrict__ k, const float * __restrict__ v, BnkvLayerBuf lb, int T,
                                int Hkv, const int * __restrict__ pos0_dev, int pos0_val, int64_t ldk, int64_t ldv) {
    constexpr int D = 32 * E;
    const int t = blockIdx.x;
    const int hk = blockIdx.y % Hkv;
    const bool is_v = blockIdx.y >= Hkv;
    const int pos = (pos0_dev ? *pos0_dev : pos0_val) + t;
    const int64_t src_off = (int64_t) t * (is_v ? ldv : ldk) + (int64_t) hk * D;
    const int64_t dst_row = (int64_t) pos * Hkv + hk;

    float x[E], mu[E];
    load_f32_lane<E>((is_v ? v : k) + src_off, x);
    store_f16_lane<E>((is_v ? lb.host_v : lb.host_k) + dst_row * D, x);
    // Populate exact VRAM sink slots [0..16) and local ring [16..80) without wrap-around races on large prefill chunks!
    if (lb.cache_k && lb.cache_v && lb.cache_tag) {
        if (pos < kBnkvSinks) {
            const int64_t cidx = (int64_t) hk * kBnkvCacheCap + pos;
            store_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + cidx * D, x);
            if (!is_v && (threadIdx.x & 31) == 0) lb.cache_tag[cidx] = pos;
        } else {
            if (!is_v && (threadIdx.x & 31) == 0) {
                // Invalidate any stale 2-way cold-cache entry for `pos` (critical on speculative rollback / rewind!)
                const int s0 = bnkv_cache_set_base(pos);
                const int64_t idx0 = (int64_t) hk * kBnkvCacheCap + s0;
                if (lb.cache_tag[idx0] == pos) lb.cache_tag[idx0] = -1;
                if (lb.cache_tag[idx0 + 1] == pos) lb.cache_tag[idx0 + 1] = -1;
            }
            if (t >= T - kBnkvLocal) {
                const int lslot = bnkv_local_slot(pos);
                const int64_t cidx = (int64_t) hk * kBnkvCacheCap + lslot;
                store_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + cidx * D, x);
                if (!is_v && (threadIdx.x & 31) == 0) lb.cache_tag[cidx] = pos;
            }
        }
    }
    load_f32_lane<E>((is_v ? lb.mu_v : lb.mu_k) + (int64_t) hk * D, mu);
#pragma unroll
    for (int i = 0; i < E; ++i) x[i] -= mu[i];
    bnkv_rht_fwd<E>(x);
    bnkv_quant_pack_warp<E>(x, (is_v ? lb.v_q4 : lb.k_q4) + dst_row * (D / 2), (is_v ? lb.v_sc : lb.k_sc) + dst_row);
}

// ------------------------------------------------------------------------------------------------ Q-Prep (Parallel across all H x T warps: ~4 us!)
template <int E>
__global__ void bnkv_qprep_k(const float * __restrict__ q, BnkvLayerBuf lb, BnkvScratch sc, int T, int H, int Hkv,
                             float scale, BnkvBias bias) {
    constexpr int D = 32 * E;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int G = H / Hkv;
    const int hk = h / G;
    const int lane = threadIdx.x & 31;
    const int64_t th = (int64_t) t * H + h;
    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * D;

    if (t == 0 && h == hk * G && lane == 0) {
        sc.ref_cnt[hk] = 0;
        sc.active_cnt[hk] = 0;
        if (hk == 0) atomicAdd(sc.step_ctr, 1u);
    }

    float qv[E], muk[E];
    load_f32_lane<E>(q + (int64_t) t * ldq + (int64_t) h * D, qv);
    load_f32_lane<E>(lb.mu_k + (int64_t) hk * D, muk);
    float qmu = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) qmu += qv[i] * muk[i];
    qmu = bnkv_wsum(qmu) * scale;
    if (lane == 0) sc.q_dot_mu[th] = qmu;

    bnkv_rht_fwd<E>(qv);
    store_f32_lane<E>(sc.q_rot + th * D, qv);
}

// ------------------------------------------------------------------------------------------------ Pass 0 (Shared-Memory): Exact Sinks & Local (General D=128/256, T >= 1, 3-way split!)
template <int E, int G_BLK, int H_SPLIT>
__global__ void __launch_bounds__(32 * G_BLK) bnkv_pass0_smem_k(const float * __restrict__ q, BnkvLayerBuf lb,
                                                                BnkvScratch sc, int T, int H, int Hkv,
                                                                const int * __restrict__ pos0_dev, int pos0_val,
                                                                float scale, BnkvBias bias) {
    constexpr int D = 32 * E;
    constexpr int kTile = 32;
    constexpr int kThreads = 32 * G_BLK;
    constexpr int kF16Vec = (D * 2) / 16;
    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * D;

    __shared__ __align__(16) half sm_k[kTile * D];
    __shared__ __align__(16) half sm_v[kTile * D];
    __shared__ int32_t sm_tok[kTile];

    const int t = blockIdx.x;
    const int hk = blockIdx.y / H_SPLIT;
    const int hsub = blockIdx.y % H_SPLIT;
    const int p0_split = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = (hk * H_SPLIT + hsub) * G_BLK + warp;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos = pos0 + t;

    const int sink_end = min(kBnkvSinks, qpos + 1);
    const int loc_beg = max(kBnkvSinks, qpos - kBnkvLocal + 1);
    const int n_loc = max(0, qpos - loc_beg + 1);
    const int n_ex = sink_end + n_loc;
    const int base = p0_split * kTile;
    const int64_t th = (int64_t) t * H + h;
    const int64_t slot_th = (int64_t) p0_split * T * H + th;

    if (base >= n_ex) {
        if (lane == 0) {
            sc.part_ml[slot_th * 2] = -FLT_MAX;
            sc.part_ml[slot_th * 2 + 1] = 0.f;
        }
        return;
    }

    const int n_cur = min(kTile, n_ex - base);
    if (threadIdx.x < n_cur) {
        const int i = base + threadIdx.x;
        sm_tok[threadIdx.x] = (i < sink_end) ? i : (loc_beg + (i - sink_end));
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < n_cur * kF16Vec; idx += kThreads) {
        const int j = idx / kF16Vec, v4 = idx % kF16Vec;
        const int tok = sm_tok[j];
        const bool is_local = (tok >= kBnkvSinks);
        const half * src_k = nullptr, * src_v = nullptr;
        if (lb.cache_tag) {
            const int slot = is_local ? bnkv_local_slot(tok) : tok;
            const int64_t cidx = (int64_t) hk * kBnkvCacheCap + slot;
            if (lb.cache_tag[cidx] == tok) {
                src_k = lb.cache_k + cidx * D;
                src_v = lb.cache_v + cidx * D;
            }
        }
        if (!src_k) {
            const int64_t row = (int64_t) tok * Hkv + hk;
            src_k = lb.host_k + row * D;
            src_v = lb.host_v + row * D;
        }
        ((uint4 *) (sm_k + j * D))[v4] = ((const uint4 *) src_k)[v4];
        ((uint4 *) (sm_v + j * D))[v4] = ((const uint4 *) src_v)[v4];
    }
    __syncthreads();

    float qv[E], acc[E];
    load_f32_lane<E>(q + (int64_t) t * ldq + (int64_t) h * D, qv);
#pragma unroll
    for (int i = 0; i < E; ++i) acc[i] = 0.f;

    float m = -FLT_MAX, l = 0.f;
    for (int j = 0; j < n_cur; ++j) {
        float kv[E], vv[E];
        load_f16_lane<E>(sm_k + j * D, kv);
        load_f16_lane<E>(sm_v + j * D, vv);
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) dot += qv[i] * kv[i];
        float s = bnkv_wsum(dot) * scale;
        if (bias.table) {
            const int d = min(qpos - sm_tok[j], bias.extent);
            s += bias.table[th * (bias.extent + 1) + d] * kLn2;
        }
        const float mn = fmaxf(m, s);
        const float c = (m == -FLT_MAX) ? 0.f : __expf(m - mn);
        const float p = __expf(s - mn);
        l = l * c + p;
#pragma unroll
        for (int i = 0; i < E; ++i) acc[i] = acc[i] * c + p * vv[i];
        m = mn;
    }

    store_f32_lane<E>(sc.part_o + slot_th * D, acc);
    if (lane == 0) {
        sc.part_ml[slot_th * 2] = m;
        sc.part_ml[slot_th * 2 + 1] = l;
    }
}

// ------------------------------------------------------------------------------------------------ Pass 0 (Volta TC): 3-Way Parallel Exact Sinks & Local (D = 128, T > 1)
// Each block evaluates EXACTLY ONE 32-key tile of the <=88 exact sink+local tokens (~8 us)!
template <int G_BLK, int H_SPLIT>
__global__ void __launch_bounds__(32 * G_BLK) bnkv_pass0_tc128_k(const float * __restrict__ q, BnkvLayerBuf lb,
                                                                 BnkvScratch sc, int T, int H, int Hkv,
                                                                 const int * __restrict__ pos0_dev, int pos0_val,
                                                                 float scale, BnkvBias bias) {
    constexpr int kD = 128, kRows = 8, kKeys = 32, kKS = kD + 8;
    constexpr int kThreads = 32 * G_BLK;
    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * kD;

    __shared__ __align__(16) half ks[kKeys * kKS];
    __shared__ __align__(16) half vs[kKeys * kKS];
    __shared__ __align__(16) half ps[G_BLK][kRows * kKeys];
    __shared__ int32_t sm_tok[kKeys];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int r0 = blockIdx.x * kRows;
    const int hk = blockIdx.y / H_SPLIT;
    const int hsub = blockIdx.y % H_SPLIT;
    const int p0_split = blockIdx.z;
    const int h = (hk * H_SPLIT + hsub) * G_BLK + warp;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int last_row = min(T - 1, r0 + kRows - 1);

    const int sink_end = min(kBnkvSinks, pos0 + last_row + 1);
    const int loc_beg = max(kBnkvSinks, pos0 + r0 - kBnkvLocal + 1);
    const int n_loc = max(0, pos0 + last_row - loc_beg + 1);
    const int n_ex = sink_end + n_loc;
    const int base = p0_split * kKeys;

    if (base >= n_ex) {
        if (lane < kRows) {
            const int row = r0 + lane;
            if (row < T) {
                const int64_t slot_th = ((int64_t) p0_split * T + row) * H + h;
                sc.part_ml[slot_th * 2] = -FLT_MAX;
                sc.part_ml[slot_th * 2 + 1] = 0.f;
            }
        }
        return;
    }

    const int n_cur = min(kKeys, n_ex - base);
    if (threadIdx.x < n_cur) {
        const int i = base + threadIdx.x;
        sm_tok[threadIdx.x] = (i < sink_end) ? i : (loc_beg + (i - sink_end));
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < kKeys * 16; idx += kThreads) {
        const int key = idx >> 4, c8 = idx & 15;
        const int tok = sm_tok[min(key, n_cur - 1)];
        const bool is_local = (tok >= kBnkvSinks);
        const half * src_k = nullptr, * src_v = nullptr;
        if (lb.cache_tag) {
            const int slot = is_local ? bnkv_local_slot(tok) : tok;
            const int64_t cidx = (int64_t) hk * kBnkvCacheCap + slot;
            if (lb.cache_tag[cidx] == tok) {
                src_k = lb.cache_k + cidx * kD;
                src_v = lb.cache_v + cidx * kD;
            }
        }
        if (!src_k) {
            const int64_t row = (int64_t) tok * Hkv + hk;
            src_k = lb.host_k + row * kD;
            src_v = lb.host_v + row * kD;
        }
        *(uint4 *) (ks + key * kKS + c8 * 8) = ((const uint4 *) src_k)[c8];
        *(uint4 *) (vs + key * kKS + c8 * 8) = ((const uint4 *) src_v)[c8];
    }
    __syncthreads();

    const float scale2 = scale * kLog2e;
    const int my_row = min(r0 + j, T - 1);
    uint32_t qa[16];
    {
        const float * qr = q + (int64_t) my_row * ldq + (int64_t) h * kD + qp * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = *(const float4 *) (qr + 4 * i);
            qa[2 * i] = h2u(__floats2half2_rn(sat_h(f.x * scale2), sat_h(f.y * scale2)));
            qa[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z * scale2), sat_h(f.w * scale2)));
        }
    }

    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;
    const int row0 = r0 + crow0, row1 = r0 + crow1;
    const int qpos0 = pos0 + min(row0, T - 1), qpos1 = pos0 + min(row1, T - 1);
    const int lbeg0 = max(kBnkvSinks, qpos0 - kBnkvLocal + 1);
    const int lbeg1 = max(kBnkvSinks, qpos1 - kBnkvLocal + 1);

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
            const int kl = st * 8 + (i & 4) + (lane & 2) + (i & 1);
            const bool r1 = (i & 2) != 0;
            const int qp_r = r1 ? qpos1 : qpos0;
            const int lb_r = r1 ? lbeg1 : lbeg0;
            if (kl >= n_cur) {
                s[st][i] = -FLT_MAX;
            } else {
                const int tok = sm_tok[kl];
                if (tok > qp_r || (tok >= kBnkvSinks && tok < lb_r)) {
                    s[st][i] = -FLT_MAX;
                } else if (bias.table) {
                    const int rr_abs = min(r1 ? row1 : row0, T - 1);
                    const int d = min(qp_r - tok, bias.extent);
                    s[st][i] += bias.table[((int64_t) rr_abs * H + h) * (bias.extent + 1) + d];
                }
            }
        }

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
#pragma unroll
    for (int st = 0; st < 4; ++st)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i & 2) m1 = fmaxf(m1, s[st][i]); else m0 = fmaxf(m0, s[st][i]);
        }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));

    float l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int st = 0; st < 4; ++st)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool r1 = (i & 2) != 0;
            const float mn = r1 ? m1 : m0;
            const float p = (s[st][i] == -FLT_MAX || mn == -FLT_MAX) ? 0.f : exp2f(s[st][i] - mn);
            s[st][i] = p;
            if (r1) l1 += p; else l0 += p;
        }
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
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

    float o[4][8];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[n][i] = 0.f;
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

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) ? crow1 : crow0;
        const int row = r0 + rr;
        if (row >= T) continue;
        const int64_t slot_th = ((int64_t) p0_split * T + row) * H + h;
        float * po = sc.part_o + slot_th * kD;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int d = (qp + 4 * n) * 8 + (i & 4) + (lane & 2) + (i & 1);
            po[d] = o[n][i];
        }
        if (qp == 0 && (lane & 2) == 0 && (i & 5) == 0) {
            const float mv = (i & 2) ? m1 : m0;
            sc.part_ml[slot_th * 2] = (mv == -FLT_MAX) ? -FLT_MAX : (mv * kLn2);
            sc.part_ml[slot_th * 2 + 1] = (i & 2) ? l1 : l0;
        }
    }
}

// ------------------------------------------------------------------------------------------------ Pass 1 (TC): Volta mma.m8n8k4 WHT-4b Multi-Row Scan (D = 128)
// Processes 8 query rows x G_BLK query heads simultaneously per 32-key 4-bit tile!
// Reads 3.88x LESS HBM2 than FP16 muse_attn_tc_k, unpacks 4-bit nibbles via zero-stall __shfl_sync LUT into smem,
// executes Volta mma.m8n8k4 tensor cores, and records exact per-tile max logits into sc.tile_max!
template <int G_BLK, int H_SPLIT, bool HAS_BIAS>
__global__ void __launch_bounds__(32 * G_BLK, (G_BLK >= 16) ? 1 : 2)
bnkv_pass1_tc128_k(BnkvLayerBuf lb, BnkvScratch sc, int T, int H, int Hkv, const int * __restrict__ pos0_dev,
                   int pos0_val, float scale, float tau, int nsplit, BnkvBias bias) {
    constexpr int kD = 128, kRows = 8, kKeys = 32, kKS = kD + 8;
    constexpr int kThreads = 32 * G_BLK;

    __shared__ __align__(16) half ks[kKeys * kKS];
    __shared__ __align__(16) half vs[kKeys * kKS];
    __shared__ __align__(16) half ps[G_BLK][kRows * kKeys];
    __shared__ half2 sm_lut[256];

    for (int b = threadIdx.x; b < 256; b += kThreads) {
        sm_lut[b] = __floats2half2_rn(kBnkvLm4Levels[b & 0xfu], kBnkvLm4Levels[(b >> 4) & 0xfu]);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int r0 = blockIdx.x * kRows;
    const int hk = blockIdx.y / H_SPLIT;
    const int hsub = blockIdx.y % H_SPLIT;
    const int h = (hk * H_SPLIT + hsub) * G_BLK + warp;
    const int split = blockIdx.z;

    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int cold_beg = kBnkvSinks;
    const int last_row = min(T - 1, r0 + kRows - 1);
    const int cold_end_max = max(kBnkvSinks, pos0 + last_row - kBnkvLocal + 1);
    const int n_tiles = (cold_end_max - cold_beg + kKeys - 1) / kKeys;
    const int t_per = (n_tiles + nsplit - 1) / nsplit;
    const int tbeg = split * t_per;
    const int tend = min(n_tiles, tbeg + t_per);

    if (tbeg >= tend) {
        if (lane < kRows) {
            const int row = r0 + lane;
            if (row < T) {
                const int64_t slot_th = ((int64_t) (split + kBnkvPass0Splits) * T + row) * H + h;
                sc.part_ml[slot_th * 2] = -FLT_MAX;
                sc.part_ml[slot_th * 2 + 1] = 0.f;
            }
        }
        return;
    }

    const float scale2 = scale * kLog2e;
    const int my_row = min(r0 + j, T - 1);
    uint32_t qa[16];
    {
        const float * qr = sc.q_rot + ((int64_t) my_row * H + h) * kD + qp * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = *(const float4 *) (qr + 4 * i);
            qa[2 * i] = h2u(__floats2half2_rn(sat_h(f.x * scale2), sat_h(f.y * scale2)));
            qa[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z * scale2), sat_h(f.w * scale2)));
        }
    }

    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;
    const int row0 = r0 + crow0, row1 = r0 + crow1;
    const int cend0 = max(kBnkvSinks, pos0 + min(row0, T - 1) - kBnkvLocal + 1);
    const int cend1 = max(kBnkvSinks, pos0 + min(row1, T - 1) - kBnkvLocal + 1);
    const float qmu0 = (row0 < T) ? sc.q_dot_mu[(int64_t) row0 * H + h] * kLog2e : 0.f;
    const float qmu1 = (row1 < T) ? sc.q_dot_mu[(int64_t) row1 * H + h] * kLog2e : 0.f;

    const float * tab0 = nullptr, * tab1 = nullptr;
    float fb0 = 0.f, fb1 = 0.f;
    int qpos0 = 0, qpos1 = 0, far_end = 0;
    if constexpr (HAS_BIAS) {
        qpos0 = pos0 + min(row0, T - 1);
        qpos1 = pos0 + min(row1, T - 1);
        tab0 = (row0 < T) ? (bias.table + ((int64_t) row0 * H + h) * (bias.extent + 1)) : nullptr;
        tab1 = (row1 < T) ? (bias.table + ((int64_t) row1 * H + h) * (bias.extent + 1)) : nullptr;
        fb0 = tab0 ? tab0[bias.extent] : 0.f;
        fb1 = tab1 ? tab1[bias.extent] : 0.f;
        far_end = pos0 + r0 - bias.extent + 1;
    }

    const bool r0_ok = (row0 < T), r1_ok = (row1 < T);
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.f, l1 = 0.f;
    float o[4][8];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[n][i] = 0.f;

    for (int tile = tbeg; tile < tend; ++tile) {
        const int k0 = cold_beg + tile * kKeys;
        __syncthreads();
        for (int idx = threadIdx.x; idx < kKeys * 16; idx += kThreads) {
            const int key = idx >> 4;
            const int c8 = idx & 15;
            const int kk = min(k0 + key, cold_end_max - 1);
            const int64_t krow = (int64_t) kk * Hkv + hk;

            const uint32_t pk = ((const uint32_t *) (lb.k_q4 + krow * 64))[c8];
            const uint32_t pv = ((const uint32_t *) (lb.v_q4 + krow * 64))[c8];
            const half2 ksc2 = __half2half2(lb.k_sc[krow]);
            const half2 vsc2 = __half2half2(lb.v_sc[krow]);
            uint4 uk, uv;
            half2 * hk2 = (half2 *) &uk;
            half2 * hv2 = (half2 *) &uv;
            hk2[0] = __hmul2(sm_lut[pk & 0xffu], ksc2);
            hk2[1] = __hmul2(sm_lut[(pk >> 8) & 0xffu], ksc2);
            hk2[2] = __hmul2(sm_lut[(pk >> 16) & 0xffu], ksc2);
            hk2[3] = __hmul2(sm_lut[(pk >> 24) & 0xffu], ksc2);
            hv2[0] = __hmul2(sm_lut[pv & 0xffu], vsc2);
            hv2[1] = __hmul2(sm_lut[(pv >> 8) & 0xffu], vsc2);
            hv2[2] = __hmul2(sm_lut[(pv >> 16) & 0xffu], vsc2);
            hv2[3] = __hmul2(sm_lut[(pv >> 24) & 0xffu], vsc2);
            *(uint4 *) (ks + key * kKS + c8 * 8) = uk;
            *(uint4 *) (vs + key * kKS + c8 * 8) = uv;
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
                s[st][i] += (i & 2) ? qmu1 : qmu0;
            }

        if constexpr (HAS_BIAS) {
            if (k0 + kKeys <= far_end) {
#pragma unroll
                for (int st = 0; st < 4; ++st)
#pragma unroll
                    for (int i = 0; i < 8; ++i) s[st][i] += (i & 2) ? fb1 : fb0;
            } else {
#pragma unroll
                for (int st = 0; st < 4; ++st)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const bool r1 = (i & 2) != 0;
                        const int key = k0 + st * 8 + (i & 4) + (lane & 2) + (i & 1);
                        const int d = (r1 ? qpos1 : qpos0) - key;
                        const float * tab = r1 ? tab1 : tab0;
                        if (tab && d >= 0) s[st][i] += tab[d < bias.extent ? d : bias.extent];
                    }
            }
        }

        const bool need_mask = (k0 + kKeys > max(kBnkvSinks, pos0 + r0 - kBnkvLocal + 1));
        if (need_mask) {
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key = k0 + st * 8 + (i & 4) + (lane & 2) + (i & 1);
                    const int cend = (i & 2) ? cend1 : cend0;
                    if (key >= cend) s[st][i] = -FLT_MAX;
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

        // Block-coalesced write to [tile][row][h] (all 8 warps x 8 rows of block hit 1-2 cache lines!)
        if (qp == 0 && (lane & 2) == 0) {
            half * tbase = sc.tile_max + (int64_t) tile * T * H;
            if (r0_ok) tbase[(int64_t) row0 * H + h] = bnkv_f2h(tm0 * kLn2 + 0.05f);
            if (r1_ok) tbase[(int64_t) row1 * H + h] = bnkv_f2h(tm1 * kLn2 + 0.05f);
        }

        const float mn0 = fmaxf(m0, tm0), mn1 = fmaxf(m1, tm1);
        const float c0 = (m0 == -FLT_MAX || mn0 == -FLT_MAX) ? 0.f : exp2f(m0 - mn0);
        const float c1 = (m1 == -FLT_MAX || mn1 == -FLT_MAX) ? 0.f : exp2f(m1 - mn1);
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const bool r1 = (i & 2) != 0;
                const bool rok = r1 ? r1_ok : r0_ok;
                const float mn = r1 ? mn1 : mn0;
                const float p = (rok && s[st][i] != -FLT_MAX && mn != -FLT_MAX) ? exp2f(s[st][i] - mn) : 0.f;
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

    // Write split partial (converting m from log2 back to natural log!)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) ? crow1 : crow0;
        const int row = r0 + rr;
        if (row >= T) continue;
        const int64_t slot_th = ((int64_t) (split + kBnkvPass0Splits) * T + row) * H + h;
        float * po = sc.part_o + slot_th * kD;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int d = (qp + 4 * n) * 8 + (i & 4) + (lane & 2) + (i & 1);
            po[d] = o[n][i];
        }
        if (qp == 0 && (lane & 2) == 0 && (i & 5) == 0) {
            const float mv = (i & 2) ? m1 : m0;
            sc.part_ml[slot_th * 2] = (mv == -FLT_MAX) ? -FLT_MAX : (mv * kLn2);
            sc.part_ml[slot_th * 2 + 1] = (i & 2) ? l1 : l0;
        }
    }
}

// ------------------------------------------------------------------------------------------------ Pass 1 (Scalar Fallback for T=1 or D=256)
template <int E, int G_BLK, int H_SPLIT>
__global__ void __launch_bounds__(32 * G_BLK) bnkv_pass1_k(BnkvLayerBuf lb, BnkvScratch sc, int T, int H, int Hkv,
                                                           const int * __restrict__ pos0_dev, int pos0_val,
                                                           float scale, float tau, int nsplit, BnkvBias bias) {
    constexpr int D = 32 * E;
    constexpr int kRowBytes = D / 2;

    __shared__ __align__(16) uint8_t sm_k[kBnkvTile * kRowBytes];
    __shared__ __align__(16) uint8_t sm_v[kBnkvTile * kRowBytes];
    __shared__ float sm_ksc[kBnkvTile];
    __shared__ float sm_vsc[kBnkvTile];

    const int t = blockIdx.x;
    const int hk = blockIdx.y / H_SPLIT;
    const int hsub = blockIdx.y % H_SPLIT;
    const int split = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = (hk * H_SPLIT + hsub) * G_BLK + warp;

    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos = pos0 + t;
    const int cold_beg = kBnkvSinks;
    const int cold_end = max(kBnkvSinks, qpos - kBnkvLocal + 1);
    const int n_tiles = (cold_end - cold_beg + kBnkvTile - 1) / kBnkvTile;
    const int t_per = (n_tiles + nsplit - 1) / nsplit;
    const int tbeg = split * t_per;
    const int tend = min(n_tiles, tbeg + t_per);

    const int64_t th = (int64_t) t * H + h;
    const int64_t slot_th = (int64_t) (split + kBnkvPass0Splits) * T * H + th;

    if (tbeg >= tend) {
        if (lane == 0) {
            sc.part_ml[slot_th * 2] = -FLT_MAX;
            sc.part_ml[slot_th * 2 + 1] = 0.f;
        }
        return;
    }

    float qv[E], acc[E];
    load_f32_lane<E>(sc.q_rot + th * D, qv);
    const float qmu = sc.q_dot_mu[th];
    float m = -FLT_MAX, l = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) acc[i] = 0.f;

    constexpr int kThreads = 32 * G_BLK;
    constexpr int kVecPerRow = kRowBytes / 16;
    const float my_lvl = bnkv_lm4_init_lane();

    for (int tile = tbeg; tile < tend; ++tile) {
        const int k0 = cold_beg + tile * kBnkvTile;
        const int n_cur = min(kBnkvTile, cold_end - k0);
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_cur * kVecPerRow; idx += kThreads) {
            const int j = idx / kVecPerRow, v4 = idx % kVecPerRow;
            const int64_t row = (int64_t) (k0 + j) * Hkv + hk;
            ((uint4 *) (sm_k + j * kRowBytes))[v4] = ((const uint4 *) (lb.k_q4 + row * kRowBytes))[v4];
            ((uint4 *) (sm_v + j * kRowBytes))[v4] = ((const uint4 *) (lb.v_q4 + row * kRowBytes))[v4];
        }
        if (threadIdx.x < n_cur) {
            const int64_t row = (int64_t) (k0 + threadIdx.x) * Hkv + hk;
            sm_ksc[threadIdx.x] = __half2float(lb.k_sc[row]);
            sm_vsc[threadIdx.x] = __half2float(lb.v_sc[row]);
        }
        __syncthreads();

        float tile_m = -FLT_MAX;
        for (int j = 0; j < n_cur; ++j) {
            const float dot = bnkv_wsum(bnkv_dot_q4_lane<E>(sm_k + j * kRowBytes, qv, my_lvl));
            float s = dot * sm_ksc[j] * scale + qmu;
            if (bias.table) {
                const int d = min(qpos - (k0 + j), bias.extent);
                s += bias.table[th * (bias.extent + 1) + d] * kLn2;
            }
            tile_m = fmaxf(tile_m, s);
            const float mn = fmaxf(m, s);
            const float c = (m == -FLT_MAX) ? 0.f : __expf(m - mn);
            const float p = __expf(s - mn);
            l = l * c + p;
            const float wv = p * sm_vsc[j];
            if (c != 1.f) {
#pragma unroll
                for (int i = 0; i < E; ++i) acc[i] *= c;
            }
            bnkv_acc_q4_lane<E>(sm_v + j * kRowBytes, wv, acc, my_lvl);
            m = mn;
        }
        if (lane == 0) sc.tile_max[((int64_t) tile * T + t) * H + h] = bnkv_f2h(tile_m + 0.05f);
    }

    store_f32_lane<E>(sc.part_o + slot_th * D, acc);
    if (lane == 0) {
        sc.part_ml[slot_th * 2] = m;
        sc.part_ml[slot_th * 2 + 1] = l;
    }
}

// ------------------------------------------------------------------------------------------------ Pass 1b: 4-Warp Parallel Combine Coarse (single inverse WHT!)
template <int E>
__global__ void __launch_bounds__(128) bnkv_combine_coarse_k(BnkvLayerBuf lb, BnkvScratch sc, int T, int H, int Hkv,
                                                             int p0_splits, int nsplit, bool sink_zero) {
    constexpr int D = 32 * E;
    constexpr int kW = 4;
    __shared__ float sm_m[kW];
    __shared__ float sm_l[kW];
    __shared__ float sm_o[kW][D];

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int hk = h / (H / Hkv);
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t th = (int64_t) t * H + h;
    const int tot_splits = p0_splits + nsplit;

    // Step 1: 4 warps scan max M across all splits in parallel
    float m_loc = -FLT_MAX;
    for (int s = w; s < tot_splits; s += kW) {
        const int64_t e = ((int64_t) s * T * H + th) * 2;
        if (sc.part_ml[e + 1] > 0.f) m_loc = fmaxf(m_loc, sc.part_ml[e]);
    }
    if (lane == 0) sm_m[w] = m_loc;
    __syncthreads();

    float M = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    if (sink_zero) M = fmaxf(M, 0.f);

    // Step 2: 4 warps accumulate cold splits [p0_splits .. tot_splits) in parallel
    float l_cold_w = 0.f;
    float o_wht_w[E];
#pragma unroll
    for (int i = 0; i < E; ++i) o_wht_w[i] = 0.f;
    for (int s = p0_splits + w; s < tot_splits; s += kW) {
        const int64_t sth = (int64_t) s * T * H + th;
        const float ls = sc.part_ml[sth * 2 + 1];
        if (ls <= 0.f) continue;
        const float cs = __expf(sc.part_ml[sth * 2] - M);
        l_cold_w += ls * cs;
        float tmp[E];
        load_f32_lane<E>(sc.part_o + sth * D, tmp);
#pragma unroll
        for (int i = 0; i < E; ++i) o_wht_w[i] += tmp[i] * cs;
    }

    store_f32_lane<E>(sm_o[w], o_wht_w);
    if (lane == 0) sm_l[w] = l_cold_w;
    __syncthreads();

    if (w == 0) {
        float L_cold = sm_l[0] + sm_l[1] + sm_l[2] + sm_l[3];
        float o_wht[E];
        for (int i = 0; i < E; ++i) o_wht[i] = o_wht_w[i];
        for (int wi = 1; wi < kW; ++wi) {
            float tw[E];
            load_f32_lane<E>(sm_o[wi], tw);
#pragma unroll
            for (int i = 0; i < E; ++i) o_wht[i] += tw[i];
        }

        float L_exact = 0.f;
        float o_exact[E];
#pragma unroll
        for (int i = 0; i < E; ++i) o_exact[i] = 0.f;
        for (int s = 0; s < p0_splits; ++s) {
            const int64_t sth = (int64_t) s * T * H + th;
            const float ls = sc.part_ml[sth * 2 + 1];
            if (ls <= 0.f) continue;
            const float cs = __expf(sc.part_ml[sth * 2] - M);
            L_exact += ls * cs;
            float te[E];
            load_f32_lane<E>(sc.part_o + sth * D, te);
#pragma unroll
            for (int i = 0; i < E; ++i) o_exact[i] += te[i] * cs;
        }

        if (L_cold > 0.f) {
            bnkv_rht_inv<E>(o_wht);
            float muv[E];
            load_f32_lane<E>(lb.mu_v + (int64_t) hk * D, muv);
#pragma unroll
            for (int i = 0; i < E; ++i) o_exact[i] += o_wht[i] + L_cold * muv[i];
        }

        store_f32_lane<E>(sc.out_coarse + th * D, o_exact);
        if (lane == 0) {
            sc.global_ml[th * 2] = M;
            sc.global_ml[th * 2 + 1] = L_exact + L_cold + (sink_zero ? __expf(-M) : 0.f);
        }
    }
}

// ------------------------------------------------------------------------------------------------ Pass 1c-pre: Ultra-Fast Warp-Coalesced Tile Filter (~15 us even at 1M context!)
// Layout of sc.tile_max is [tile][t][h]: each warp processes 1 tile with 100% coalesced reads across (t, g)!
__global__ void bnkv_filter_tiles_k(BnkvScratch sc, int T, int H, int Hkv, const int * __restrict__ pos0_dev,
                                    int pos0_val, float tau) {
    __shared__ float sm_thr[16 * 16];   // [T <= 16][G <= 16]
    const int hk = blockIdx.y;
    const int G = H / Hkv;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int cold_beg = kBnkvSinks;
    const int cold_end_max = max(kBnkvSinks, pos0 + T - 1 - kBnkvLocal + 1);
    const int n_tiles = (cold_end_max - cold_beg + kBnkvTile - 1) / kBnkvTile;
    if (n_tiles <= 0) return;

    for (int idx = threadIdx.x; idx < T * G; idx += blockDim.x) {
        const int t = idx / G, g = idx % G;
        const int64_t th = (int64_t) t * H + hk * G + g;
        sm_thr[t * 16 + g] = sc.global_ml[th * 2] + logf(fmaxf(tau * sc.global_ml[th * 2 + 1], 1e-30f));
    }
    __syncthreads();

    int32_t * out_tiles = sc.active_tiles + (int64_t) hk * sc.max_tiles;
    uint32_t * out_mask = sc.active_mask + (int64_t) hk * sc.max_tiles;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_warps = gridDim.x * (blockDim.x >> 5);
    const int lane = threadIdx.x & 31;
    const int TG = T * G;

    for (int tile = warp_id; tile < n_tiles; tile += n_warps) {
        const int k0 = cold_beg + tile * kBnkvTile;
        const half * tbase = sc.tile_max + (int64_t) tile * T * H + hk * G;
        uint32_t gmask = 0u;
        for (int idx = lane; idx < TG; idx += 32) {
            const int t = idx / G, g = idx % G;
            const int cend_t = max(kBnkvSinks, pos0 + t - kBnkvLocal + 1);
            if (k0 < cend_t) {
                const float tm = __half2float(tbase[(int64_t) t * H + g]);
                if (tm > sm_thr[t * 16 + g]) gmask |= (1u << g);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) gmask |= __shfl_xor_sync(0xffffffff, gmask, off);
        if (lane == 0 && gmask != 0u) {
            const int dst = atomicAdd(&sc.active_cnt[hk], 1);
            if (dst < sc.max_tiles) {
                out_tiles[dst] = tile;
                out_mask[dst] = gmask;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ Pass 1c (TC): Volta mma.m8n8k4 K-Only Window-Union Collector (D = 128, T <= 8)
// Iterates ONLY over the compact sc.active_tiles[hk] list (~100 tiles even at 1M context!) with per-head mask skip!
template <int G_BLK>
__global__ void __launch_bounds__(32 * G_BLK) bnkv_collect_tc128_k(BnkvLayerBuf lb, BnkvScratch sc, int T, int H,
                                                                   int Hkv, const int * __restrict__ pos0_dev,
                                                                   int pos0_val, float scale, float tau,
                                                                   BnkvBias bias) {
    constexpr int kD = 128, kRows = 8, kKeys = 32, kKS = kD + 8;
    constexpr int kThreads = 32 * G_BLK;

    __shared__ __align__(16) half ks[kKeys * kKS];
    __shared__ uint32_t sm_hit[kKeys];
    __shared__ float sm_thr[kRows * 16];   // [t][g] in natural-log space
    __shared__ half2 sm_lut[256];

    const int hk = blockIdx.y;
    const int n_act = min(sc.active_cnt[hk], sc.max_tiles);
    if (n_act <= 0) return;

    for (int b = threadIdx.x; b < 256; b += kThreads) {
        sm_lut[b] = __floats2half2_rn(kBnkvLm4Levels[b & 0xfu], kBnkvLm4Levels[(b >> 4) & 0xfu]);
    }

    const int G = H / Hkv;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int cold_beg = kBnkvSinks;
    const int cold_end_max = max(kBnkvSinks, pos0 + T - 1 - kBnkvLocal + 1);

    for (int idx = threadIdx.x; idx < T * G; idx += kThreads) {
        const int t = idx / G, g = idx % G;
        const int64_t th = (int64_t) t * H + hk * G + g;
        sm_thr[t * 16 + g] = sc.global_ml[th * 2] + logf(fmaxf(tau * sc.global_ml[th * 2 + 1], 1e-30f));
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int my_row = min(j, T - 1);
    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;
    const int cend0 = max(kBnkvSinks, pos0 + min(crow0, T - 1) - kBnkvLocal + 1);
    const int cend1 = max(kBnkvSinks, pos0 + min(crow1, T - 1) - kBnkvLocal + 1);

    auto load_qa = [&](int h_local, uint32_t (&qa)[16], float & qmu0, float & qmu1, float & thr0, float & thr1) {
        const int h = hk * G + h_local;
        const float * qr = sc.q_rot + ((int64_t) my_row * H + h) * kD + qp * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = *(const float4 *) (qr + 4 * i);
            qa[2 * i] = h2u(__floats2half2_rn(sat_h(f.x * scale), sat_h(f.y * scale)));
            qa[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z * scale), sat_h(f.w * scale)));
        }
        qmu0 = (crow0 < T) ? sc.q_dot_mu[(int64_t) crow0 * H + h] : 0.f;
        qmu1 = (crow1 < T) ? sc.q_dot_mu[(int64_t) crow1 * H + h] : 0.f;
        thr0 = (crow0 < T) ? sm_thr[crow0 * 16 + h_local] : FLT_MAX;
        thr1 = (crow1 < T) ? sm_thr[crow1 * 16 + h_local] : FLT_MAX;
    };

    uint32_t qa0[16], qa1[16];
    float qmu0_a = 0.f, qmu1_a = 0.f, thr0_a = FLT_MAX, thr1_a = FLT_MAX;
    float qmu0_b = 0.f, qmu1_b = 0.f, thr0_b = FLT_MAX, thr1_b = FLT_MAX;
    load_qa(warp, qa0, qmu0_a, qmu1_a, thr0_a, thr1_a);
    const bool has_h1 = (warp + G_BLK < G);
    if (has_h1) load_qa(warp + G_BLK, qa1, qmu0_b, qmu1_b, thr0_b, thr1_b);

    int32_t * out_ref = sc.ref_tok + (int64_t) hk * kBnkvMaxRef;
    const int32_t * act_tiles = sc.active_tiles + (int64_t) hk * sc.max_tiles;
    const uint32_t * act_mask = sc.active_mask + (int64_t) hk * sc.max_tiles;

    for (int ai = blockIdx.x; ai < n_act; ai += gridDim.x) {
        const int tile = act_tiles[ai];
        const uint32_t mask = act_mask[ai];
        const int k0 = cold_beg + tile * kKeys;
        const int n_cur = min(kKeys, cold_end_max - k0);
        __syncthreads();
        for (int idx = threadIdx.x; idx < kKeys * 16; idx += kThreads) {
            const int key = idx >> 4, c8 = idx & 15;
            const int kk = min(k0 + key, cold_end_max - 1);
            const int64_t krow = (int64_t) kk * Hkv + hk;
            const uint32_t pk = ((const uint32_t *) (lb.k_q4 + krow * 64))[c8];
            const half2 ksc2 = __half2half2(lb.k_sc[krow]);
            uint4 uk;
            half2 * hk2 = (half2 *) &uk;
            hk2[0] = __hmul2(sm_lut[pk & 0xffu], ksc2);
            hk2[1] = __hmul2(sm_lut[(pk >> 8) & 0xffu], ksc2);
            hk2[2] = __hmul2(sm_lut[(pk >> 16) & 0xffu], ksc2);
            hk2[3] = __hmul2(sm_lut[(pk >> 24) & 0xffu], ksc2);
            *(uint4 *) (ks + key * kKS + c8 * 8) = uk;
        }
        if (threadIdx.x < kKeys) sm_hit[threadIdx.x] = 0u;
        __syncthreads();

        auto score_head = [&](int h_local, const uint32_t (&qa)[16], float qmu0, float qmu1, float thr0, float thr1) {
            const int h_abs = hk * G + h_local;
            const uint32_t hbit = 1u << h_local;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const half * kr = ks + (st * 8 + j) * kKS;
                uint32_t kb[16];
                const uint4 * kp = (const uint4 *) (kr + qp * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) ((uint4 *) kb)[i] = kp[i];
#pragma unroll
                for (int kk = 0; kk < 8; ++kk)
                    mma884(s, qa[2 * kk], qa[2 * kk + 1], kb[2 * kk], kb[2 * kk + 1]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s[i] += __shfl_xor_sync(0xffffffff, s[i], 4);
                    s[i] += __shfl_xor_sync(0xffffffff, s[i], 8);
                    if (qp == 0) {
                        const bool r1 = (i & 2) != 0;
                        const int rr = r1 ? crow1 : crow0;
                        const int key_local = st * 8 + (i & 4) + (lane & 2) + (i & 1);
                        const int key = k0 + key_local;
                        const int cend = r1 ? cend1 : cend0;
                        if (rr < T && key < cend) {
                            float sc_val = s[i] + (r1 ? qmu1 : qmu0);
                            if (bias.table) {
                                const int d = min((pos0 + rr) - key, bias.extent);
                                sc_val += bias.table[((int64_t) rr * H + h_abs) * (bias.extent + 1) + d] * kLn2;
                            }
                            if (sc_val > (r1 ? thr1 : thr0)) atomicOr(&sm_hit[key_local], hbit);
                        }
                    }
                }
            }
        };

        if (mask & (1u << warp)) score_head(warp, qa0, qmu0_a, qmu1_a, thr0_a, thr1_a);
        if (has_h1 && (mask & (1u << (warp + G_BLK)))) score_head(warp + G_BLK, qa1, qmu0_b, qmu1_b, thr0_b, thr1_b);
        __syncthreads();
        if (threadIdx.x < n_cur && sm_hit[threadIdx.x]) {
            const int dst = atomicAdd(&sc.ref_cnt[hk], 1);
            if (dst < kBnkvMaxRef) {
                out_ref[dst] = k0 + threadIdx.x;
                sc.ref_tmask[(int64_t) hk * kBnkvMaxRef + dst] = (uint16_t) sm_hit[threadIdx.x];
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ Pass 1c: Window-Union Exact Collector (Fallback for D=256 or T > 8)
template <int E, int G_BLK>
__global__ void __launch_bounds__(32 * G_BLK) bnkv_collect_union_k(BnkvLayerBuf lb, BnkvScratch sc, int T, int H,
                                                                   int Hkv, const int * __restrict__ pos0_dev,
                                                                   int pos0_val, float scale, float tau,
                                                                   BnkvBias bias) {
    constexpr int D = 32 * E;
    constexpr int kRowBytes = D / 2;
    constexpr int kThreads = 32 * G_BLK;
    constexpr int kVecPerRow = kRowBytes / 16;

    __shared__ __align__(16) uint8_t sm_k[kBnkvTile * kRowBytes];
    __shared__ float sm_ksc[kBnkvTile];
    __shared__ int sm_hit[kBnkvTile];
    __shared__ float sm_thr[16 * 16];   // [T <= 16][G <= 16]

    const int hk = blockIdx.y;
    const int n_act = min(sc.active_cnt[hk], sc.max_tiles);
    if (n_act <= 0) return;

    const int G = H / Hkv;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int cold_beg = kBnkvSinks;
    const int cold_end_max = max(kBnkvSinks, pos0 + T - 1 - kBnkvLocal + 1);

    for (int idx = threadIdx.x; idx < T * G; idx += kThreads) {
        const int t = idx / G, g = idx % G;
        const int64_t th = (int64_t) t * H + hk * G + g;
        sm_thr[t * 16 + g] = sc.global_ml[th * 2] + logf(fmaxf(tau * sc.global_ml[th * 2 + 1], 1e-30f));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool has_h1 = (warp + G_BLK < G);
    int32_t * out_ref = sc.ref_tok + (int64_t) hk * kBnkvMaxRef;
    const float my_lvl = bnkv_lm4_init_lane();
    const int32_t * act_tiles = sc.active_tiles + (int64_t) hk * sc.max_tiles;
    const uint32_t * act_mask = sc.active_mask + (int64_t) hk * sc.max_tiles;

    for (int ai = blockIdx.x; ai < n_act; ai += gridDim.x) {
        const int tile = act_tiles[ai];
        const uint32_t mask = act_mask[ai];
        const int k0 = cold_beg + tile * kBnkvTile;
        const int n_cur = min(kBnkvTile, cold_end_max - k0);
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_cur * kVecPerRow; idx += kThreads) {
            const int j = idx / kVecPerRow, v4 = idx % kVecPerRow;
            const int64_t row = (int64_t) (k0 + j) * Hkv + hk;
            ((uint4 *) (sm_k + j * kRowBytes))[v4] = ((const uint4 *) (lb.k_q4 + row * kRowBytes))[v4];
        }
        if (threadIdx.x < n_cur) {
            const int64_t row = (int64_t) (k0 + threadIdx.x) * Hkv + hk;
            sm_ksc[threadIdx.x] = __half2float(lb.k_sc[row]);
            sm_hit[threadIdx.x] = 0;
        }
        __syncthreads();

        for (int t = 0; t < T; ++t) {
            const int cend_t = max(kBnkvSinks, pos0 + t - kBnkvLocal + 1);
            const int n_t = min(n_cur, max(0, cend_t - k0));
            if (n_t <= 0) continue;
            if (mask & (1u << warp)) {
                const int64_t th0 = (int64_t) t * H + hk * G + warp;
                float qv0[E];
                load_f32_lane<E>(sc.q_rot + th0 * D, qv0);
                const float qmu0 = sc.q_dot_mu[th0];
                const float thr0 = sm_thr[t * 16 + warp];
                for (int j = 0; j < n_t; ++j) {
                    if (sm_hit[j]) continue;
                    float s = bnkv_wsum(bnkv_dot_q4_lane<E>(sm_k + j * kRowBytes, qv0, my_lvl)) * sm_ksc[j] * scale + qmu0;
                    if (bias.table) {
                        const int d = min((pos0 + t) - (k0 + j), bias.extent);
                        s += bias.table[th0 * (bias.extent + 1) + d] * kLn2;
                    }
                    if (lane == 0 && s > thr0) sm_hit[j] = 1;
                }
            }
            if (has_h1 && (mask & (1u << (warp + G_BLK)))) {
                const int64_t th1 = (int64_t) t * H + hk * G + warp + G_BLK;
                float qv1[E];
                load_f32_lane<E>(sc.q_rot + th1 * D, qv1);
                const float qmu1 = sc.q_dot_mu[th1];
                const float thr1 = sm_thr[t * 16 + warp + G_BLK];
                for (int j = 0; j < n_t; ++j) {
                    if (sm_hit[j]) continue;
                    float s = bnkv_wsum(bnkv_dot_q4_lane<E>(sm_k + j * kRowBytes, qv1, my_lvl)) * sm_ksc[j] * scale + qmu1;
                    if (bias.table) {
                        const int d = min((pos0 + t) - (k0 + j), bias.extent);
                        s += bias.table[th1 * (bias.extent + 1) + d] * kLn2;
                    }
                    if (lane == 0 && s > thr1) sm_hit[j] = 1;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < n_cur && sm_hit[threadIdx.x]) {
            const int dst = atomicAdd(&sc.ref_cnt[hk], 1);
            if (dst < kBnkvMaxRef) {
                out_ref[dst] = k0 + threadIdx.x;
                sc.ref_tmask[(int64_t) hk * kBnkvMaxRef + dst] = 0xffffu;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ Pass 2a: Window-Union Exact FP16 Fetch (2-Way Set-Associative Cache, 640 Warps!)
template <int E>
__global__ void __launch_bounds__(256) bnkv_fetch_exact_k(BnkvLayerBuf lb, BnkvScratch sc, int Hkv) {
    constexpr int D = 32 * E;
    constexpr int kRowBytes = D / 2;
    const int hk = blockIdx.y;
    const int n_ref = min(sc.ref_cnt[hk], kBnkvMaxRef);
    const int32_t * toks = sc.ref_tok + (int64_t) hk * kBnkvMaxRef;
    half * rk = sc.ref_k + (int64_t) hk * kBnkvMaxRef * D;
    half * rv = sc.ref_v + (int64_t) hk * kBnkvMaxRef * D;
    uint8_t * rkq4 = sc.ref_kq4 + (int64_t) hk * kBnkvMaxRef * kRowBytes;
    uint8_t * rvq4 = sc.ref_vq4 + (int64_t) hk * kBnkvMaxRef * kRowBytes;
    half * rksc = sc.ref_ksc + (int64_t) hk * kBnkvMaxRef;
    half * rvsc = sc.ref_vsc + (int64_t) hk * kBnkvMaxRef;
    uint8_t * rmiss = sc.ref_miss + (int64_t) hk * kBnkvMaxRef;
    const int lane = threadIdx.x & 31;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_warps = gridDim.x * (blockDim.x >> 5);

    for (int u = warp_id; u < n_ref; u += n_warps) {
        const int tok = toks[u];
        const int64_t row = (int64_t) tok * Hkv + hk;
        bool hit = false;
        if (lb.cache_tag) {
            int64_t hit_idx = -1;
            if (tok < kBnkvSinks) {
                const int64_t idx = (int64_t) hk * kBnkvCacheCap + tok;
                if (lb.cache_tag[idx] == tok) hit_idx = idx;
            } else {
                const int s0 = bnkv_cache_set_base(tok);
                const int64_t idx0 = (int64_t) hk * kBnkvCacheCap + s0;
                if (lb.cache_tag[idx0] == tok) hit_idx = idx0;
                else if (lb.cache_tag[idx0 + 1] == tok) hit_idx = idx0 + 1;
            }
            if (hit_idx >= 0) {
                copy_f16_lane<E>(lb.cache_k + hit_idx * D, rk + (int64_t) u * D);
                copy_f16_lane<E>(lb.cache_v + hit_idx * D, rv + (int64_t) u * D);
                hit = true;
            }
        }
        if (!hit) {
            copy_f16_lane<E>(lb.host_k + row * D, rk + (int64_t) u * D);
            copy_f16_lane<E>(lb.host_v + row * D, rv + (int64_t) u * D);
        }
        copy_q4_lane<E>(lb.k_q4 + row * kRowBytes, rkq4 + (int64_t) u * kRowBytes);
        copy_q4_lane<E>(lb.v_q4 + row * kRowBytes, rvq4 + (int64_t) u * kRowBytes);
        if (lane == 0) {
            rksc[u] = lb.k_sc[row];
            rvsc[u] = lb.v_sc[row];
            rmiss[u] = hit ? 0 : 1;
        }
    }
}

// ------------------------------------------------------------------------------------------------ Pass 2b (Volta TC): Parallel Exact + Coarse Delta Refinement (D = 128, T > 1)
// gridDim.z = 2 * kBnkvRefSplits: z in [0..kBnkvRefSplits) computes exact FP16 (O_add, m_add, l_add)
// while z in [kBnkvRefSplits..2*kBnkvRefSplits) computes coarse WHT-4b (O_sub_wht, m_sub, l_sub)
// concurrently across SMs in a single wave (~120 regs, 0 spills, 2 CTAs/SM)!
template <int G_BLK, int H_SPLIT, bool HAS_BIAS>
__global__ void __launch_bounds__(32 * G_BLK, 2)
bnkv_refine_tc128_k(const float * __restrict__ q, BnkvScratch sc, int T, int H, int Hkv,
                    const int * __restrict__ pos0_dev, int pos0_val, float scale, BnkvBias bias) {
    constexpr int kD = 128, kRows = 8, kKeys = 32, kKS = kD + 8;
    constexpr int kThreads = 32 * G_BLK;
    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * kD;

    __shared__ __align__(16) half kv_s[kKeys * kKS];
    __shared__ __align__(16) half ps[G_BLK][kRows * kKeys];
    __shared__ half2 sm_lut[256];
    __shared__ int32_t sm_tok[kKeys];
    __shared__ uint16_t sm_hmask[kKeys];
    __shared__ uint32_t sm_tile_hmask;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int r0 = blockIdx.x * kRows;
    const int hk = blockIdx.y / H_SPLIT;
    const int hsub = blockIdx.y % H_SPLIT;
    const int h = (hk * H_SPLIT + hsub) * G_BLK + warp;
    const bool coarse = (blockIdx.z >= kBnkvRefSplits);
    const int rs = coarse ? (blockIdx.z - kBnkvRefSplits) : blockIdx.z;
    const int slot_z = blockIdx.z;

    const int n_ref = min(sc.ref_cnt[hk], kBnkvMaxRef);
    const int n_rtiles = (n_ref + kKeys - 1) / kKeys;
    const int per_t = (n_rtiles + kBnkvRefSplits - 1) / kBnkvRefSplits;
    const int tbeg = rs * per_t;
    const int tend = min(n_rtiles, tbeg + per_t);

    if (tbeg >= tend) {
        if (lane < kRows) {
            const int row = r0 + lane;
            if (row < T) {
                const int64_t slot_th = ((int64_t) slot_z * T + row) * H + h;
                sc.part_ml[slot_th * 2] = -FLT_MAX;
                sc.part_ml[slot_th * 2 + 1] = 0.f;
            }
        }
        return;
    }

    if (coarse) {
        for (int b = threadIdx.x; b < 256; b += kThreads) {
            sm_lut[b] = __floats2half2_rn(kBnkvLm4Levels[b & 0xfu], kBnkvLm4Levels[(b >> 4) & 0xfu]);
        }
        __syncthreads();
    }

    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const float scale2 = scale * kLog2e;
    const int my_row = min(r0 + j, T - 1);
    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;
    const int row0 = r0 + crow0, row1 = r0 + crow1;
    const bool r0_ok = (row0 < T), r1_ok = (row1 < T);
    const int cend0 = max(kBnkvSinks, pos0 + min(row0, T - 1) - kBnkvLocal + 1);
    const int cend1 = max(kBnkvSinks, pos0 + min(row1, T - 1) - kBnkvLocal + 1);

    const float * tab0 = nullptr, * tab1 = nullptr;
    int qpos0 = 0, qpos1 = 0;
    if constexpr (HAS_BIAS) {
        qpos0 = pos0 + min(row0, T - 1);
        qpos1 = pos0 + min(row1, T - 1);
        tab0 = r0_ok ? (bias.table + ((int64_t) row0 * H + h) * (bias.extent + 1)) : nullptr;
        tab1 = r1_ok ? (bias.table + ((int64_t) row1 * H + h) * (bias.extent + 1)) : nullptr;
    }

    uint32_t qa[16];
    {
        const float * qr = coarse ? (sc.q_rot + ((int64_t) my_row * H + h) * kD + qp * 32)
                                  : (q + (int64_t) my_row * ldq + (int64_t) h * kD + qp * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = *(const float4 *) (qr + 4 * i);
            qa[2 * i] = h2u(__floats2half2_rn(sat_h(f.x * scale2), sat_h(f.y * scale2)));
            qa[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z * scale2), sat_h(f.w * scale2)));
        }
    }
    const float qmu0 = (coarse && r0_ok) ? sc.q_dot_mu[(int64_t) row0 * H + h] * kLog2e : 0.f;
    const float qmu1 = (coarse && r1_ok) ? sc.q_dot_mu[(int64_t) row1 * H + h] * kLog2e : 0.f;

    const int32_t * toks = sc.ref_tok + (int64_t) hk * kBnkvMaxRef;
    const uint16_t * hmasks = sc.ref_tmask + (int64_t) hk * kBnkvMaxRef;
    const uint32_t h_local_bit = 1u << (hsub * G_BLK + warp);
    const uint32_t blk_hmask = ((1u << G_BLK) - 1u) << (hsub * G_BLK);
    const half * rk = sc.ref_k + (int64_t) hk * kBnkvMaxRef * kD;
    const half * rv = sc.ref_v + (int64_t) hk * kBnkvMaxRef * kD;
    const uint8_t * rkq4 = sc.ref_kq4 + (int64_t) hk * kBnkvMaxRef * 64;
    const uint8_t * rvq4 = sc.ref_vq4 + (int64_t) hk * kBnkvMaxRef * 64;
    const half * rksc = sc.ref_ksc + (int64_t) hk * kBnkvMaxRef;
    const half * rvsc = sc.ref_vsc + (int64_t) hk * kBnkvMaxRef;

    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.f, l1 = 0.f;
    float o[4][8];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[n][i] = 0.f;

    for (int rt = tbeg; rt < tend; ++rt) {
        const int u0 = rt * kKeys;
        const int n_cur = min(kKeys, n_ref - u0);
        __syncthreads();
        if (threadIdx.x < kKeys) {
            const bool ok = threadIdx.x < n_cur;
            sm_tok[threadIdx.x] = ok ? toks[u0 + threadIdx.x] : INT_MAX;
            const uint32_t hm = ok ? (uint32_t) hmasks[u0 + threadIdx.x] : 0u;
            sm_hmask[threadIdx.x] = (uint16_t) hm;
            uint32_t uor = hm;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) uor |= __shfl_xor_sync(0xffffffff, uor, off);
            if (threadIdx.x == 0) sm_tile_hmask = uor;
        }
        __syncthreads();
        if ((sm_tile_hmask & blk_hmask) == 0u) continue;
        if (!coarse) {
            for (int idx = threadIdx.x; idx < kKeys * 16; idx += kThreads) {
                const int key = idx >> 4, c8 = idx & 15;
                const int uu = u0 + min(key, n_cur - 1);
                *(uint4 *) (kv_s + key * kKS + c8 * 8) = ((const uint4 *) (rk + (int64_t) uu * kD))[c8];
            }
        } else {
            for (int idx = threadIdx.x; idx < kKeys * 16; idx += kThreads) {
                const int key = idx >> 4, c8 = idx & 15;
                const int uu = u0 + min(key, n_cur - 1);
                const uint32_t pk = ((const uint32_t *) (rkq4 + (int64_t) uu * 64))[c8];
                const half2 ksc2 = __half2half2(rksc[uu]);
                uint4 uk;
                half2 * hk2 = (half2 *) &uk;
                hk2[0] = __hmul2(sm_lut[pk & 0xffu], ksc2);
                hk2[1] = __hmul2(sm_lut[(pk >> 8) & 0xffu], ksc2);
                hk2[2] = __hmul2(sm_lut[(pk >> 16) & 0xffu], ksc2);
                hk2[3] = __hmul2(sm_lut[(pk >> 24) & 0xffu], ksc2);
                *(uint4 *) (kv_s + key * kKS + c8 * 8) = uk;
            }
        }
        __syncthreads();

        float s[4][8];
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) s[st][i] = 0.f;
#pragma unroll
        for (int st2 = 0; st2 < 4; st2 += 2) {
            const half * kr0 = kv_s + (st2 * 8 + j) * kKS, * kr1 = kr0 + 8 * kKS;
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
                const bool r1 = (i & 2) != 0;
                const int kl = st * 8 + (i & 4) + (lane & 2) + (i & 1);
                const int tok = sm_tok[kl];
                const int cend = r1 ? cend1 : cend0;
                if (kl >= n_cur || tok >= cend || !(sm_hmask[kl] & h_local_bit)) {
                    s[st][i] = -FLT_MAX;
                } else {
                    if (coarse) s[st][i] += r1 ? qmu1 : qmu0;
                    if constexpr (HAS_BIAS) {
                        const int d = (r1 ? qpos1 : qpos0) - tok;
                        const float * tab = r1 ? tab1 : tab0;
                        if (tab && d >= 0) s[st][i] += tab[d < bias.extent ? d : bias.extent];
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
        const float c0 = (m0 == -FLT_MAX || mn0 == -FLT_MAX) ? 0.f : exp2f(m0 - mn0);
        const float c1 = (m1 == -FLT_MAX || mn1 == -FLT_MAX) ? 0.f : exp2f(m1 - mn1);
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const bool r1 = (i & 2) != 0;
                const bool rok = r1 ? r1_ok : r0_ok;
                const float mn = r1 ? mn1 : mn0;
                const float p = (rok && s[st][i] != -FLT_MAX && mn != -FLT_MAX) ? exp2f(s[st][i] - mn) : 0.f;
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
        __syncthreads();
        if (!coarse) {
            for (int idx = threadIdx.x; idx < kKeys * 16; idx += kThreads) {
                const int key = idx >> 4, c8 = idx & 15;
                const int uu = u0 + min(key, n_cur - 1);
                *(uint4 *) (kv_s + key * kKS + c8 * 8) = ((const uint4 *) (rv + (int64_t) uu * kD))[c8];
            }
        } else {
            for (int idx = threadIdx.x; idx < kKeys * 16; idx += kThreads) {
                const int key = idx >> 4, c8 = idx & 15;
                const int uu = u0 + min(key, n_cur - 1);
                const uint32_t pv = ((const uint32_t *) (rvq4 + (int64_t) uu * 64))[c8];
                const half2 vsc2 = __half2half2(rvsc[uu]);
                uint4 uv;
                half2 * hv2 = (half2 *) &uv;
                hv2[0] = __hmul2(sm_lut[pv & 0xffu], vsc2);
                hv2[1] = __hmul2(sm_lut[(pv >> 8) & 0xffu], vsc2);
                hv2[2] = __hmul2(sm_lut[(pv >> 16) & 0xffu], vsc2);
                hv2[3] = __hmul2(sm_lut[(pv >> 24) & 0xffu], vsc2);
                *(uint4 *) (kv_s + key * kKS + c8 * 8) = uv;
            }
        }
        __syncthreads();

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
                const uint2 b = *(const uint2 *) (kv_s + (sstep * 4 + b_row) * kKS + vc0);
                mma884_rr(o[n], pa[sstep][0], pa[sstep][1], b.x, b.y);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) ? crow1 : crow0;
        const int row = r0 + rr;
        if (row >= T) continue;
        const int64_t slot_th = ((int64_t) slot_z * T + row) * H + h;
        float * po = sc.part_o + slot_th * kD;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int d = (qp + 4 * n) * 8 + (i & 4) + (lane & 2) + (i & 1);
            po[d] = o[n][i];
        }
        if (qp == 0 && (lane & 2) == 0 && (i & 5) == 0) {
            const float mv = (i & 2) ? m1 : m0;
            sc.part_ml[slot_th * 2] = (mv == -FLT_MAX) ? -FLT_MAX : (mv * kLn2);
            sc.part_ml[slot_th * 2 + 1] = (i & 2) ? l1 : l0;
        }
    }
}

// Fast shared float2[256] LUT helpers for scalar D=128/256 kernels (4x fewer ops than __shfl_sync LUT!)
template <int E>
__device__ __forceinline__ float bnkv_dot_q4_sm(const uint8_t * row_q4, const float (&q)[E],
                                                const float2 * __restrict__ sm_lut) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint16_t p = ((const uint16_t *) row_q4)[lane];
        const float2 a = sm_lut[p & 0xffu];
        const float2 b = sm_lut[(p >> 8) & 0xffu];
        return q[0] * a.x + q[1] * a.y + q[2] * b.x + q[3] * b.y;
    } else {
        const uint32_t p = ((const uint32_t *) row_q4)[lane];
        const float2 a = sm_lut[p & 0xffu];
        const float2 b = sm_lut[(p >> 8) & 0xffu];
        const float2 c = sm_lut[(p >> 16) & 0xffu];
        const float2 d = sm_lut[(p >> 24) & 0xffu];
        return q[0] * a.x + q[1] * a.y + q[2] * b.x + q[3] * b.y +
               q[4] * c.x + q[5] * c.y + q[6] * d.x + q[7] * d.y;
    }
}

template <int E>
__device__ __forceinline__ void bnkv_acc_q4_sm(const uint8_t * row_q4, float w, float (&acc)[E],
                                               const float2 * __restrict__ sm_lut) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint16_t p = ((const uint16_t *) row_q4)[lane];
        const float2 a = sm_lut[p & 0xffu];
        const float2 b = sm_lut[(p >> 8) & 0xffu];
        acc[0] += w * a.x; acc[1] += w * a.y;
        acc[2] += w * b.x; acc[3] += w * b.y;
    } else {
        const uint32_t p = ((const uint32_t *) row_q4)[lane];
        const float2 a = sm_lut[p & 0xffu];
        const float2 b = sm_lut[(p >> 8) & 0xffu];
        const float2 c = sm_lut[(p >> 16) & 0xffu];
        const float2 d = sm_lut[(p >> 24) & 0xffu];
        acc[0] += w * a.x; acc[1] += w * a.y;
        acc[2] += w * b.x; acc[3] += w * b.y;
        acc[4] += w * c.x; acc[5] += w * c.y;
        acc[6] += w * d.x; acc[7] += w * d.y;
    }
}

// ------------------------------------------------------------------------------------------------ Pass 2b: Split-K Shared-Tile Exact Delta Refine
template <int E, int G_BLK, int H_SPLIT, bool USE_TMASK = false>
__global__ void __launch_bounds__(32 * G_BLK) bnkv_refine_split_k(const float * __restrict__ q, BnkvScratch sc, int T,
                                                                  int H, int Hkv, const int * __restrict__ pos0_dev,
                                                                  int pos0_val, float scale, BnkvBias bias) {
    constexpr int D = 32 * E;
    constexpr int kRowBytes = D / 2;
    constexpr int kRTile = 16;
    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * D;

    __shared__ __align__(16) half sm_rk[kRTile * D];
    __shared__ __align__(16) half sm_rv[kRTile * D];
    __shared__ __align__(16) uint8_t sm_kq4[kRTile * kRowBytes];
    __shared__ __align__(16) uint8_t sm_vq4[kRTile * kRowBytes];
    __shared__ float sm_ksc[kRTile];
    __shared__ float sm_vsc[kRTile];
    __shared__ int32_t sm_tok[kRTile];
    __shared__ uint16_t sm_tmask[kRTile];
    __shared__ float2 sm_lut[256];

    const int t = blockIdx.x;
    const int hk = blockIdx.y / H_SPLIT;
    const int hsub = blockIdx.y % H_SPLIT;
    const int rs = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = (hk * H_SPLIT + hsub) * G_BLK + warp;
    const int64_t th = (int64_t) t * H + h;
    const int64_t slot_add = (int64_t) rs * T * H + th;
    const int64_t slot_sub = (int64_t) (kBnkvRefSplits + rs) * T * H + th;

    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int cold_end_t = max(kBnkvSinks, pos0 + t - kBnkvLocal + 1);

    const int n_ref = min(sc.ref_cnt[hk], kBnkvMaxRef);
    const int per = (n_ref + kBnkvRefSplits - 1) / kBnkvRefSplits;
    const int ubeg = rs * per;
    const int uend = min(n_ref, ubeg + per);

    if (ubeg >= uend) {
        if (lane == 0) {
            sc.part_ml[slot_add * 2] = -FLT_MAX;
            sc.part_ml[slot_add * 2 + 1] = 0.f;
            sc.part_ml[slot_sub * 2] = -FLT_MAX;
            sc.part_ml[slot_sub * 2 + 1] = 0.f;
        }
        return;
    }

    float qv[E], qrot[E];
    load_f32_lane<E>(q + (int64_t) t * ldq + (int64_t) h * D, qv);
    load_f32_lane<E>(sc.q_rot + th * D, qrot);
    const float qmu = sc.q_dot_mu[th];

    const int32_t * toks = sc.ref_tok + (int64_t) hk * kBnkvMaxRef;
    const uint16_t * tmasks = sc.ref_tmask + (int64_t) hk * kBnkvMaxRef;
    const half * rk = sc.ref_k + (int64_t) hk * kBnkvMaxRef * D;
    const half * rv = sc.ref_v + (int64_t) hk * kBnkvMaxRef * D;
    const uint8_t * rkq4 = sc.ref_kq4 + (int64_t) hk * kBnkvMaxRef * kRowBytes;
    const uint8_t * rvq4 = sc.ref_vq4 + (int64_t) hk * kBnkvMaxRef * kRowBytes;
    const half * rksc = sc.ref_ksc + (int64_t) hk * kBnkvMaxRef;
    const half * rvsc = sc.ref_vsc + (int64_t) hk * kBnkvMaxRef;

    float M_cur = sc.global_ml[th * 2];
    float L_add = 0.f, L_sub = 0.f;
    float O_add[E], O_sub_wht[E];
#pragma unroll
    for (int i = 0; i < E; ++i) { O_add[i] = 0.f; O_sub_wht[i] = 0.f; }

    constexpr int kThreads = 32 * G_BLK;
    constexpr int kF16Vec = (D * 2) / 16;
    constexpr int kQ4Vec = kRowBytes / 16;
    for (int b = threadIdx.x; b < 256; b += kThreads)
        sm_lut[b] = make_float2(kBnkvLm4Levels[b & 0xfu], kBnkvLm4Levels[(b >> 4) & 0xfu]);

    for (int u0 = ubeg; u0 < uend; u0 += kRTile) {
        const int n_cur = min(kRTile, uend - u0);
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_cur * kF16Vec; idx += kThreads) {
            const int j = idx / kF16Vec, v4 = idx % kF16Vec;
            ((uint4 *) (sm_rk + j * D))[v4] = ((const uint4 *) (rk + (int64_t) (u0 + j) * D))[v4];
            ((uint4 *) (sm_rv + j * D))[v4] = ((const uint4 *) (rv + (int64_t) (u0 + j) * D))[v4];
        }
        for (int idx = threadIdx.x; idx < n_cur * kQ4Vec; idx += kThreads) {
            const int j = idx / kQ4Vec, v4 = idx % kQ4Vec;
            ((uint4 *) (sm_kq4 + j * kRowBytes))[v4] = ((const uint4 *) (rkq4 + (int64_t) (u0 + j) * kRowBytes))[v4];
            ((uint4 *) (sm_vq4 + j * kRowBytes))[v4] = ((const uint4 *) (rvq4 + (int64_t) (u0 + j) * kRowBytes))[v4];
        }
        if (threadIdx.x < n_cur) {
            sm_ksc[threadIdx.x] = __half2float(rksc[u0 + threadIdx.x]);
            sm_vsc[threadIdx.x] = __half2float(rvsc[u0 + threadIdx.x]);
            sm_tok[threadIdx.x] = toks[u0 + threadIdx.x];
            if constexpr (USE_TMASK) sm_tmask[threadIdx.x] = tmasks[u0 + threadIdx.x];
        }
        __syncthreads();

        for (int j = 0; j < n_cur; ++j) {
            if constexpr (USE_TMASK) {
                if (!(sm_tmask[j] & (1u << t))) continue;
            } else {
                if (sm_tok[j] >= cold_end_t) continue;   // Window-union guard: token was already exact in Pass 0 for row t!
            }
            float kv[E], vv[E];
            load_f16_lane<E>(sm_rk + j * D, kv);
            load_f16_lane<E>(sm_rv + j * D, vv);
            float dot_ex = 0.f;
#pragma unroll
            for (int i = 0; i < E; ++i) dot_ex += qv[i] * kv[i];
            float s_ex = bnkv_wsum(dot_ex) * scale;

            const float dot_co = bnkv_wsum(bnkv_dot_q4_sm<E>(sm_kq4 + j * kRowBytes, qrot, sm_lut));
            float s_co = dot_co * sm_ksc[j] * scale + qmu;
            if (bias.table) {
                const int d = min((pos0 + t) - sm_tok[j], bias.extent);
                const float b = bias.table[th * (bias.extent + 1) + d] * kLn2;
                s_ex += b;
                s_co += b;
            }

            if (s_ex > M_cur) {
                const float c = __expf(M_cur - s_ex);
                L_add *= c;
                L_sub *= c;
#pragma unroll
                for (int i = 0; i < E; ++i) {
                    O_add[i] *= c;
                    O_sub_wht[i] *= c;
                }
                M_cur = s_ex;
            }
            const float w_ex = __expf(s_ex - M_cur);
            const float w_co = __expf(s_co - M_cur);
            L_add += w_ex;
            L_sub += w_co;
#pragma unroll
            for (int i = 0; i < E; ++i) O_add[i] += w_ex * vv[i];
            bnkv_acc_q4_sm<E>(sm_vq4 + j * kRowBytes, w_co * sm_vsc[j], O_sub_wht, sm_lut);
        }
    }

    store_f32_lane<E>(sc.part_o + slot_add * D, O_add);
    store_f32_lane<E>(sc.part_o + slot_sub * D, O_sub_wht);
    if (lane == 0) {
        sc.part_ml[slot_add * 2] = M_cur;
        sc.part_ml[slot_add * 2 + 1] = L_add;
        sc.part_ml[slot_sub * 2] = M_cur;
        sc.part_ml[slot_sub * 2 + 1] = L_sub;
    }
}

template <int E, bool Q_OUT>
__global__ void __launch_bounds__(128) bnkv_refine_final_k(BnkvLayerBuf lb, BnkvScratch sc,
                                                           const float * __restrict__ gate, float * __restrict__ out,
                                                           int T, int H, int Hkv, ActQ8 act, int q_row0,
                                                           bool interleaved_gate, int n_ref_splits) {
    constexpr int D = 32 * E;
    constexpr int kW = 4;
    __shared__ float sm_m[kW];
    __shared__ float sm_la[kW], sm_ls[kW];
    __shared__ float sm_oa[kW][D], sm_os[kW][D];

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int hk = h / (H / Hkv);
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t th = (int64_t) t * H + h;

    const int n_ref = min(sc.ref_cnt[hk], kBnkvMaxRef);
    if (n_ref > 0) {
        float m_loc = (w == 0) ? sc.global_ml[th * 2] : -FLT_MAX;
        for (int rs = w; rs < n_ref_splits; rs += kW) {
            const int64_t sa = (int64_t) rs * T * H + th;
            const int64_t ss = (int64_t) (n_ref_splits + rs) * T * H + th;
            if (sc.part_ml[sa * 2 + 1] > 0.f) m_loc = fmaxf(m_loc, sc.part_ml[sa * 2]);
            if (sc.part_ml[ss * 2 + 1] > 0.f) m_loc = fmaxf(m_loc, sc.part_ml[ss * 2]);
        }
        if (lane == 0) sm_m[w] = m_loc;
        __syncthreads();
        const float M_final = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));

        float la_w = 0.f, ls_w = 0.f;
        float oa_w[E], os_w[E];
#pragma unroll
        for (int i = 0; i < E; ++i) { oa_w[i] = 0.f; os_w[i] = 0.f; }

        for (int rs = w; rs < n_ref_splits; rs += kW) {
            const int64_t sa = (int64_t) rs * T * H + th;
            const int64_t ss = (int64_t) (n_ref_splits + rs) * T * H + th;
            const float la = sc.part_ml[sa * 2 + 1];
            if (la > 0.f) {
                const float ca = __expf(sc.part_ml[sa * 2] - M_final);
                la_w += la * ca;
                float ta[E];
                load_f32_lane<E>(sc.part_o + sa * D, ta);
#pragma unroll
                for (int i = 0; i < E; ++i) oa_w[i] += ta[i] * ca;
            }
            const float ls = sc.part_ml[ss * 2 + 1];
            if (ls > 0.f) {
                const float cs = __expf(sc.part_ml[ss * 2] - M_final);
                ls_w += ls * cs;
                float ts[E];
                load_f32_lane<E>(sc.part_o + ss * D, ts);
#pragma unroll
                for (int i = 0; i < E; ++i) os_w[i] += ts[i] * cs;
            }
        }
        store_f32_lane<E>(sm_oa[w], oa_w);
        store_f32_lane<E>(sm_os[w], os_w);
        if (lane == 0) { sm_la[w] = la_w; sm_ls[w] = ls_w; }
        __syncthreads();

        if (w != 0) return;

        float M_g = sc.global_ml[th * 2];
        float L_cur = sc.global_ml[th * 2 + 1];
        float O_cur[E];
        load_f32_lane<E>(sc.out_coarse + th * D, O_cur);
        const float c_g = __expf(M_g - M_final);
        L_cur *= c_g;
#pragma unroll
        for (int i = 0; i < E; ++i) O_cur[i] *= c_g;

        const float L_add = sm_la[0] + sm_la[1] + sm_la[2] + sm_la[3];
        const float L_sub = sm_ls[0] + sm_ls[1] + sm_ls[2] + sm_ls[3];
        float O_add[E], O_sub_wht[E];
#pragma unroll
        for (int i = 0; i < E; ++i) { O_add[i] = oa_w[i]; O_sub_wht[i] = os_w[i]; }
        for (int wi = 1; wi < kW; ++wi) {
            float ta[E], ts[E];
            load_f32_lane<E>(sm_oa[wi], ta);
            load_f32_lane<E>(sm_os[wi], ts);
#pragma unroll
            for (int i = 0; i < E; ++i) { O_add[i] += ta[i]; O_sub_wht[i] += ts[i]; }
        }

        bnkv_rht_inv<E>(O_sub_wht);
        float muv[E];
        load_f32_lane<E>(lb.mu_v + (int64_t) hk * D, muv);

        L_cur = fmaxf(L_cur - L_sub, 0.f) + L_add;
#pragma unroll
        for (int i = 0; i < E; ++i) O_cur[i] = (O_cur[i] - (O_sub_wht[i] + L_sub * muv[i])) + O_add[i];

        const float inv = (L_cur > 0.f) ? (1.f / L_cur) : 0.f;
        float res[E];
        if (gate) {
            float gv[E];
            const int64_t g_off = interleaved_gate ? ((th * 2 + 1) * D) : (th * D);
            load_f32_lane<E>(gate + g_off, gv);
#pragma unroll
            for (int i = 0; i < E; ++i) res[i] = O_cur[i] * inv * bnkv_sigmoid(gv[i]);
        } else {
#pragma unroll
            for (int i = 0; i < E; ++i) res[i] = O_cur[i] * inv;
        }
        if (out) store_f32_lane<E>(out + th * D, res);
        if constexpr (Q_OUT) {
            const int64_t base_q = ((int64_t) (q_row0 + t) * H + h) * D + lane * E;
            quant4_store(make_float4(res[0], res[1], res[2], res[3]), base_q, act);
            if constexpr (E == 8) quant4_store(make_float4(res[4], res[5], res[6], res[7]), base_q + 4, act);
        }
        return;
    }

    if (w != 0) return;
    float L_cur = sc.global_ml[th * 2 + 1];
    float O_cur[E];
    load_f32_lane<E>(sc.out_coarse + th * D, O_cur);
    const float inv = (L_cur > 0.f) ? (1.f / L_cur) : 0.f;
    float res[E];
    if (gate) {
        float gv[E];
        const int64_t g_off = interleaved_gate ? ((th * 2 + 1) * D) : (th * D);
        load_f32_lane<E>(gate + g_off, gv);
#pragma unroll
        for (int i = 0; i < E; ++i) res[i] = O_cur[i] * inv * bnkv_sigmoid(gv[i]);
    } else {
#pragma unroll
        for (int i = 0; i < E; ++i) res[i] = O_cur[i] * inv;
    }

    if (out) store_f32_lane<E>(out + th * D, res);
    if constexpr (Q_OUT) {
        const int64_t base_q = ((int64_t) (q_row0 + t) * H + h) * D + lane * E;
        quant4_store(make_float4(res[0], res[1], res[2], res[3]), base_q, act);
        if constexpr (E == 8) {
            quant4_store(make_float4(res[4], res[5], res[6], res[7]), base_q + 4, act);
        }
    }
}

// ------------------------------------------------------------------------------------------------ Pass 2c: Race-Free 2-Way Set-Associative VRAM Cache Writeback
template <int E>
__global__ void __launch_bounds__(256) bnkv_cache_wb_k(BnkvLayerBuf lb, BnkvScratch sc, int Hkv) {
    if (!lb.cache_tag || !lb.cache_stamp) return;
    constexpr int D = 32 * E;
    const int hk = blockIdx.y;
    const int n_ref = min(sc.ref_cnt[hk], kBnkvMaxRef);
    const int32_t * toks = sc.ref_tok + (int64_t) hk * kBnkvMaxRef;
    const half * rk = sc.ref_k + (int64_t) hk * kBnkvMaxRef * D;
    const half * rv = sc.ref_v + (int64_t) hk * kBnkvMaxRef * D;
    const uint8_t * rmiss = sc.ref_miss + (int64_t) hk * kBnkvMaxRef;
    const uint32_t stamp = *sc.step_ctr;
    const int lane = threadIdx.x & 31;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_warps = gridDim.x * (blockDim.x >> 5);

    for (int u = warp_id; u < n_ref; u += n_warps) {
        if (!rmiss[u]) continue;
        const int tok = toks[u];
        int64_t idx;
        if (tok < kBnkvSinks) {
            idx = (int64_t) hk * kBnkvCacheCap + tok;
        } else {
            const int s0 = bnkv_cache_set_base(tok);
            const int64_t idx0 = (int64_t) hk * kBnkvCacheCap + s0;
            int way = 0;
            if (lane == 0) {
                if (lb.cache_tag[idx0] < 0) way = 0;
                else if (lb.cache_tag[idx0 + 1] < 0) way = 1;
                else if (lb.cache_stamp[idx0] == stamp && lb.cache_stamp[idx0 + 1] != stamp) way = 1;
                else if (lb.cache_stamp[idx0 + 1] == stamp && lb.cache_stamp[idx0] != stamp) way = 0;
                else way = (int) ((stamp ^ (uint32_t) tok) & 1u);
            }
            way = __shfl_sync(0xffffffff, way, 0);
            idx = idx0 + way;
        }
        int won = 0;
        if (lane == 0) won = (atomicExch(&lb.cache_stamp[idx], stamp) != stamp) ? 1 : 0;
        won = __shfl_sync(0xffffffff, won, 0);
        if (!won) continue;
        copy_f16_lane<E>(rk + (int64_t) u * D, lb.cache_k + idx * D);
        copy_f16_lane<E>(rv + (int64_t) u * D, lb.cache_v + idx * D);
        __syncwarp();
        if (lane == 0) lb.cache_tag[idx] = tok;
    }
}

template <int E>
void launch_bnkv_decode(const float * q, const BnkvLayerBuf & lb, const float * gate, float * out, int T, int H,
                        int Hkv, const int * pos0_dev, int pos0_val, float scale, const BnkvScratch & sc,
                        cudaStream_t s, ActQ8 * q_out, int q_row0, BnkvBias bias) {
    const float tau = bnkv_tau();
    static const int nsplit_env = [] {
        const char * e = std::getenv("BNK_BNKV_SPLITS");
        if (e && e[0]) {
            int v = std::atoi(e);
            if (v >= 1 && v <= kBnkvSplitsMax) return v;
        }
        return 0;
    }();
    const int G = H / Hkv;

    auto run_g = [&](auto g_blk_c, auto h_split_c) {
        constexpr int GB = decltype(g_blk_c)::value;
        constexpr int HS = decltype(h_split_c)::value;
        constexpr int kTargetCtas = (GB >= 16) ? 80 : 144;
        const int nsplit = nsplit_env > 0 ? nsplit_env : std::max(1, std::min(kBnkvSplitsMax, kTargetCtas / (Hkv * HS)));
        static const bool prof_env = std::getenv("BNK_BNKV_PROFILE") && std::atoi(std::getenv("BNK_BNKV_PROFILE")) != 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool prof = prof_env && (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone);
        cudaEvent_t ev[8];
        if (prof) { for (int i = 0; i < 8; ++i) cudaEventCreate(&ev[i]); cudaEventRecord(ev[0], s); }

        bnkv_qprep_k<E><<<dim3(H, T), 32, 0, s>>>(q, lb, sc, T, H, Hkv, scale, bias);
        if constexpr (E == 4) {
            if (T > 1) {
                bnkv_pass0_tc128_k<GB, HS><<<dim3((T + 7) / 8, Hkv * HS, kBnkvPass0Splits), 32 * GB, 0, s>>>(
                    q, lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias);
            } else {
                bnkv_pass0_smem_k<E, GB, HS><<<dim3(T, Hkv * HS, kBnkvPass0Splits), 32 * GB, 0, s>>>(
                    q, lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias);
            }
        } else {
            bnkv_pass0_smem_k<E, GB, HS><<<dim3(T, Hkv * HS, kBnkvPass0Splits), 32 * GB, 0, s>>>(
                q, lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias);
        }
        if (prof) cudaEventRecord(ev[1], s);

        // Use Volta Tensor-Core multi-row Pass 1 for D=128 when T > 1!
        if constexpr (E == 4) {
            if (T > 1) {
                static bool carve_set = false;
                if (!carve_set) {
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, false>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, true>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                    carve_set = true;
                }
                if (bias.table)
                    bnkv_pass1_tc128_k<GB, HS, true><<<dim3((T + 7) / 8, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                        lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, tau, nsplit, bias);
                else
                    bnkv_pass1_tc128_k<GB, HS, false><<<dim3((T + 7) / 8, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                        lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, tau, nsplit, bias);
            } else {
                bnkv_pass1_k<E, GB, HS><<<dim3(T, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                    lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, tau, nsplit, bias);
            }
        } else {
            bnkv_pass1_k<E, GB, HS><<<dim3(T, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, tau, nsplit, bias);
        }
        if (prof) cudaEventRecord(ev[2], s);

        bnkv_combine_coarse_k<E><<<dim3(H, T), 128, 0, s>>>(lb, sc, T, H, Hkv, kBnkvPass0Splits, nsplit, bias.sink_zero);
        if (prof) cudaEventRecord(ev[3], s);

        bnkv_filter_tiles_k<<<dim3(80, Hkv), 256, 0, s>>>(sc, T, H, Hkv, pos0_dev, pos0_val, tau);
        if constexpr (E == 4) {
            if (T <= 8) {
                bnkv_collect_tc128_k<GB><<<dim3(144 / Hkv, Hkv), 32 * GB, 0, s>>>(
                    lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, tau, bias);
            } else {
                bnkv_collect_union_k<E, GB><<<dim3(80, Hkv), 32 * GB, 0, s>>>(
                    lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, tau, bias);
            }
        } else {
            bnkv_collect_union_k<E, GB><<<dim3(80, Hkv), 32 * GB, 0, s>>>(
                lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, tau, bias);
        }
        if (prof) cudaEventRecord(ev[4], s);

        bnkv_fetch_exact_k<E><<<dim3(80, Hkv), 256, 0, s>>>(lb, sc, Hkv);
        if (prof) cudaEventRecord(ev[5], s);

        if constexpr (E == 4) {
            if (T > 1) {
                if (bias.table)
                    bnkv_refine_tc128_k<GB, HS, true><<<dim3((T + 7) / 8, Hkv * HS, 2 * kBnkvRefSplits), 32 * GB, 0, s>>>(
                        q, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias);
                else
                    bnkv_refine_tc128_k<GB, HS, false><<<dim3((T + 7) / 8, Hkv * HS, 2 * kBnkvRefSplits), 32 * GB, 0, s>>>(
                        q, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias);
            } else {
                bnkv_refine_split_k<E, GB, HS><<<dim3(T, Hkv * HS, kBnkvRefSplits), 32 * GB, 0, s>>>(
                    q, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias);
            }
        } else {
            bnkv_refine_split_k<E, GB, HS><<<dim3(T, Hkv * HS, kBnkvRefSplits), 32 * GB, 0, s>>>(
                q, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias);
        }
        if (q_out)
            bnkv_refine_final_k<E, true><<<dim3(H, T), 128, 0, s>>>(lb, sc, gate, out, T, H, Hkv, *q_out, q_row0, bias.interleaved_gate, kBnkvRefSplits);
        else
            bnkv_refine_final_k<E, false><<<dim3(H, T), 128, 0, s>>>(lb, sc, gate, out, T, H, Hkv, ActQ8{}, 0, bias.interleaved_gate, kBnkvRefSplits);
        if (prof) cudaEventRecord(ev[6], s);

        bnkv_cache_wb_k<E><<<dim3(80, Hkv), 256, 0, s>>>(lb, sc, Hkv);
        if (prof) {
            cudaEventRecord(ev[7], s);
            cudaEventSynchronize(ev[7]);
            float t_ms[7];
            for (int i = 0; i < 7; ++i) cudaEventElapsedTime(&t_ms[i], ev[i], ev[i + 1]);
            int32_t h_act = 0, h_ref = 0;
            cudaMemcpy(&h_act, sc.active_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&h_ref, sc.ref_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
            int n_miss = 0;
            const int nr = std::min<int>(h_ref, kBnkvMaxRef);
            if (nr > 0) {
                std::vector<uint8_t> hm(nr);
                cudaMemcpy(hm.data(), sc.ref_miss, nr, cudaMemcpyDeviceToHost);
                for (uint8_t v : hm) n_miss += v;
            }
            printf("  [bnkv_prof T=%d us] p0=%.1f p1=%.1f comb=%.1f coll=%.1f fetch=%.1f ref=%.1f wb=%.1f | tot=%.1f (act=%d ref=%d miss=%d)\n",
                   T, t_ms[0]*1e3f, t_ms[1]*1e3f, t_ms[2]*1e3f, t_ms[3]*1e3f, t_ms[4]*1e3f, t_ms[5]*1e3f, t_ms[6]*1e3f,
                   (t_ms[0]+t_ms[1]+t_ms[2]+t_ms[3]+t_ms[4]+t_ms[5]+t_ms[6])*1e3f, h_act, h_ref, n_miss);
            for (int i = 0; i < 8; ++i) cudaEventDestroy(ev[i]);
        }
    };

    if (G == 16) run_g(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
    else if (G == 8) run_g(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
    else if (G == 4) run_g(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    else if (G == 3) run_g(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});
    else if (G == 2) run_g(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    else run_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
}

}  // namespace

void bnkv_layer_reset(const BnkvLayerBuf & lb, int Hkv, int D, cudaStream_t s) {
    CUDA_CHECK(cudaMemsetAsync(lb.mu_k, 0, (size_t) Hkv * D * sizeof(float), s));
    CUDA_CHECK(cudaMemsetAsync(lb.mu_v, 0, (size_t) Hkv * D * sizeof(float), s));
    bnkv_cache_reset(lb, Hkv, s);
}

void bnkv_cache_reset(const BnkvLayerBuf & lb, int Hkv, cudaStream_t s) {
    if (lb.cache_tag && lb.cache_stamp) {
        const int n = Hkv * kBnkvCacheCap;
        bnkv_reset_tags_k<<<(n + 255) / 256, 256, 0, s>>>(lb.cache_tag, lb.cache_stamp, n);
    }
}

void bnkv_freeze_mean_and_repack(const BnkvLayerBuf & lb, int Hkv, int D, int mean_beg, int mean_end,
                                 int repack_end, cudaStream_t s) {
    if (D == 128) {
        bnkv_freeze_mean_k<4><<<Hkv * 2, 32, 0, s>>>(lb.host_k, lb.host_v, lb.mu_k, lb.mu_v, Hkv, mean_beg, mean_end);
        bnkv_repack_k<4><<<dim3(repack_end, Hkv * 2), 32, 0, s>>>(
            lb.host_k, lb.host_v, lb.mu_k, lb.mu_v, lb.k_q4, lb.k_sc, lb.v_q4, lb.v_sc, Hkv, repack_end);
    } else if (D == 256) {
        bnkv_freeze_mean_k<8><<<Hkv * 2, 32, 0, s>>>(lb.host_k, lb.host_v, lb.mu_k, lb.mu_v, Hkv, mean_beg, mean_end);
        bnkv_repack_k<8><<<dim3(repack_end, Hkv * 2), 32, 0, s>>>(
            lb.host_k, lb.host_v, lb.mu_k, lb.mu_v, lb.k_q4, lb.k_sc, lb.v_q4, lb.v_sc, Hkv, repack_end);
    } else {
        throw std::runtime_error("bnkv: unsupported head dim " + std::to_string(D));
    }
}

void bnkv_store_kv(const float * k, const float * v, const BnkvLayerBuf & lb, int T, int Hkv, int D,
                   const int * pos0_dev, int pos0_val, cudaStream_t s, int64_t ldk, int64_t ldv) {
    if (T <= 0) return;
    if (ldk <= 0) ldk = (int64_t) Hkv * D;
    if (ldv <= 0) ldv = (int64_t) Hkv * D;
    if (D == 128)
        bnkv_store_kv_k<4><<<dim3(T, Hkv * 2), 32, 0, s>>>(k, v, lb, T, Hkv, pos0_dev, pos0_val, ldk, ldv);
    else if (D == 256)
        bnkv_store_kv_k<8><<<dim3(T, Hkv * 2), 32, 0, s>>>(k, v, lb, T, Hkv, pos0_dev, pos0_val, ldk, ldv);
    else
        throw std::runtime_error("bnkv_store_kv: unsupported head dim " + std::to_string(D));
}

// ------------------------------------------------------------------------------------------------ Sparse-Selection bnkv Decode (Qwen4 QSA / NemoChonk DSA)
constexpr int kBnkvSparseSplits = 16;

__device__ __forceinline__ int bnkv_sparse_cell(int idx, const int32_t * sl, int ns, int ratio, int tail_start,
                                                bool has_tail) {
    if (ns == 0) return idx;
    if (!has_tail) return sl[idx];
    const int n_sel_cells = ns * ratio;
    if (idx < n_sel_cells) return sl[idx / ratio] * ratio + (idx % ratio);
    return tail_start + (idx - n_sel_cells);
}

// Volta mma.m8n8k4 Tensor-Core Sparse Pass 1 for D = 256 (G = 16 for NemoChonk DSA, G = 8 for Qwen4 QSA).
// Loads WHT-4b K/V ONCE across all G query heads per KV head, double-buffers indices, and computes S & O on Tensor Cores!
template <int G>
__global__ void __launch_bounds__(256, 2) bnkv_sparse_pass1_tc256_k(BnkvLayerBuf lb, BnkvScratch sc,
                                                                    const int32_t * __restrict__ sel,
                                                                    const int32_t * __restrict__ n_sel, int T, int H,
                                                                    int Hkv, int ratio, int top_blocks, bool has_tail,
                                                                    const int * __restrict__ pos0_dev, int pos0_val,
                                                                    float scale, int nsplit, bool save_scores) {
    constexpr int kD = 256, kTile = 32, kKS = kD + 8;
    __shared__ __align__(16) half ks[kTile * kKS];       // 16,896 B
    __shared__ __align__(16) half vs[kTile * kKS];       // 16,896 B
    __shared__ float ss[16][kTile + 1];                  //  2,112 B
    __shared__ __align__(16) half ps[16][kTile + 4];     //  1,152 B
    __shared__ half2 sm_lut[256];                        //  1,024 B
    __shared__ int ks_idx[2][kTile];                     //    256 B
    __shared__ float m_smem[16], l_smem[16], corr_smem[16], qmu_smem[16];

    const int t = blockIdx.x, hk = blockIdx.y, split = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;

    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos = pos0 + t;
    const int ns = n_sel[t];
    const int tail_start = has_tail ? ((qpos + 1) / ratio * ratio) : (qpos + 1);
    const int n_keys = (ns == 0) ? (qpos + 1) : (ns * ratio + (has_tail ? (qpos + 1 - tail_start) : 0));
    const int n_tiles = (n_keys + kTile - 1) / kTile;
    const int t_per = (n_tiles + nsplit - 1) / nsplit;
    const int tbeg = split * t_per;
    const int tend = min(n_tiles, tbeg + t_per);

    if (tid < G) {
        m_smem[tid] = -FLT_MAX;
        l_smem[tid] = 0.f;
        corr_smem[tid] = 1.f;
        qmu_smem[tid] = sc.q_dot_mu[(int64_t) t * H + hk * G + tid] * kLog2e;
    }
    if (tbeg >= tend) {
        if (tid < G) {
            const int64_t slot_th = ((int64_t) split * T + t) * H + hk * G + tid;
            sc.part_ml[slot_th * 2] = -FLT_MAX;
            sc.part_ml[slot_th * 2 + 1] = 0.f;
        }
        return;
    }

    sm_lut[tid] = __floats2half2_rn(kBnkvLm4Levels[tid & 0xfu], kBnkvLm4Levels[(tid >> 4) & 0xfu]);

    const float sc2 = scale * kLog2e;
    const int32_t * sl = sel + (int64_t) t * top_blocks;
    const int hg = (G == 16) ? (warp & 1) : 0;
    const int w4 = warp >> 1;
    const int b_part = (G == 8) ? (warp & 1) : 0;

    uint32_t qa0[16], qa1[16];
    if constexpr (G == 16) {
        const float * qr = sc.q_rot + ((int64_t) t * H + hk * 16 + hg * 8 + j) * kD;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f0 = *(const float4 *) (qr + qp * 32 + 4 * i);
            qa0[2 * i] = h2u(__floats2half2_rn(sat_h(f0.x * sc2), sat_h(f0.y * sc2)));
            qa0[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f0.z * sc2), sat_h(f0.w * sc2)));
            const float4 f1 = *(const float4 *) (qr + (qp + 4) * 32 + 4 * i);
            qa1[2 * i] = h2u(__floats2half2_rn(sat_h(f1.x * sc2), sat_h(f1.y * sc2)));
            qa1[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f1.z * sc2), sat_h(f1.w * sc2)));
        }
    } else {
        const float * qr = sc.q_rot + ((int64_t) t * H + hk * 8 + j) * kD + (qp + 4 * b_part) * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = *(const float4 *) (qr + 4 * i);
            qa0[2 * i] = h2u(__floats2half2_rn(sat_h(f.x * sc2), sat_h(f.y * sc2)));
            qa0[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z * sc2), sat_h(f.w * sc2)));
        }
    }

    float o[2][8];
#pragma unroll
    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[nn][i] = 0.f;

    if (tid < kTile) {
        const int idx = tbeg * kTile + tid;
        ks_idx[0][tid] = (idx < n_keys) ? bnkv_sparse_cell(idx, sl, ns, ratio, tail_start, has_tail) : -1;
    }
    __syncthreads();

    int tile_i = 0;
    for (int tile = tbeg; tile < tend; ++tile, ++tile_i) {
        const int k0 = tile * kTile;
        const int nk = min(kTile, n_keys - k0);
        const int cur = tile_i & 1, nxt = cur ^ 1;
        for (int i = tid; i < kTile * 32; i += 256) {
            const int key = i >> 5, c8 = i & 31;
            const int s = ks_idx[cur][key];
            uint4 uk = make_uint4(0u, 0u, 0u, 0u), uv = make_uint4(0u, 0u, 0u, 0u);
            if (s >= 0) {
                const int64_t row = (int64_t) s * Hkv + hk;
                const uint32_t pk = ((const uint32_t *) (lb.k_q4 + row * 128))[c8];
                const uint32_t pv = ((const uint32_t *) (lb.v_q4 + row * 128))[c8];
                const half2 ksc2 = __half2half2(lb.k_sc[row]);
                const half2 vsc2 = __half2half2(lb.v_sc[row]);
                half2 * hk2 = (half2 *) &uk;
                half2 * hv2 = (half2 *) &uv;
                hk2[0] = __hmul2(sm_lut[pk & 0xffu], ksc2);
                hk2[1] = __hmul2(sm_lut[(pk >> 8) & 0xffu], ksc2);
                hk2[2] = __hmul2(sm_lut[(pk >> 16) & 0xffu], ksc2);
                hk2[3] = __hmul2(sm_lut[(pk >> 24) & 0xffu], ksc2);
                hv2[0] = __hmul2(sm_lut[pv & 0xffu], vsc2);
                hv2[1] = __hmul2(sm_lut[(pv >> 8) & 0xffu], vsc2);
                hv2[2] = __hmul2(sm_lut[(pv >> 16) & 0xffu], vsc2);
                hv2[3] = __hmul2(sm_lut[(pv >> 24) & 0xffu], vsc2);
            }
            *(uint4 *) (ks + key * kKS + c8 * 8) = uk;
            *(uint4 *) (vs + key * kKS + c8 * 8) = uv;
        }
        if (tile + 1 < tend && tid < kTile) {
            const int idx = (tile + 1) * kTile + tid;
            ks_idx[nxt][tid] = (idx < n_keys) ? bnkv_sparse_cell(idx, sl, ns, ratio, tail_start, has_tail) : -1;
        }
        __syncthreads();

        // ---- S = Q_rot K_q4^T
        float sv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) sv[i] = 0.f;
        const half * kr = ks + (w4 * 8 + j) * kKS;
        if constexpr (G == 16) {
            uint32_t kb[16];
            const uint4 * kp0 = (const uint4 *) (kr + qp * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) ((uint4 *) kb)[i] = kp0[i];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) mma884(sv, qa0[2 * kk], qa0[2 * kk + 1], kb[2 * kk], kb[2 * kk + 1]);
            const uint4 * kp1 = (const uint4 *) (kr + (qp + 4) * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) ((uint4 *) kb)[i] = kp1[i];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) mma884(sv, qa1[2 * kk], qa1[2 * kk + 1], kb[2 * kk], kb[2 * kk + 1]);
        } else {
            uint32_t kb[16];
            const uint4 * kp = (const uint4 *) (kr + (qp + 4 * b_part) * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) ((uint4 *) kb)[i] = kp[i];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) mma884(sv, qa0[2 * kk], qa0[2 * kk + 1], kb[2 * kk], kb[2 * kk + 1]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sv[i] += __shfl_xor_sync(0xffffffffu, sv[i], 4);
            sv[i] += __shfl_xor_sync(0xffffffffu, sv[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h_loc = (i & 2) ? crow1 : crow0;
                const int hh = (G == 16) ? (hg * 8 + h_loc) : (b_part * 8 + h_loc);
                const int kk = w4 * 8 + (i & 4) + (lane & 2) + (i & 1);
                ss[hh][kk] = sv[i];
            }
        }
        __syncthreads();

        // ---- Online softmax + saved coarse logit write (zero-rescan collection when save_scores!)
        if constexpr (G == 16) {
            const int sh_h = tid >> 4, sl_k = tid & 15;
            const int ka = sl_k, kb_i = sl_k + 16;
            const float qm = qmu_smem[sh_h];
            const float va = ka < nk ? (ss[sh_h][ka] + qm) : -FLT_MAX;
            const float vb = kb_i < nk ? (ss[sh_h][kb_i] + qm) : -FLT_MAX;
            if (save_scores) {
                if (ka < nk) sc.tile_max[((int64_t) t * kBnkvSparseScoreCap + (k0 + ka)) * H + hk * 16 + sh_h] = bnkv_f2h(va * kLn2 + 0.05f);
                if (kb_i < nk) sc.tile_max[((int64_t) t * kBnkvSparseScoreCap + (k0 + kb_i)) * H + hk * 16 + sh_h] = bnkv_f2h(vb * kLn2 + 0.05f);
            }
            float mt = fmaxf(va, vb);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float m_old = m_smem[sh_h];
            const float mn = fmaxf(m_old, mt);
            const float corr = (m_old == -FLT_MAX || mn == -FLT_MAX) ? 0.f : exp2f(m_old - mn);
            const float pa = (ka < nk && mn != -FLT_MAX) ? exp2f(va - mn) : 0.f;
            const float pb = (kb_i < nk && mn != -FLT_MAX) ? exp2f(vb - mn) : 0.f;
            ps[sh_h][ka] = __float2half_rn(pa);
            ps[sh_h][kb_i] = __float2half_rn(pb);
            float ls = pa + pb;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
            if (sl_k == 0) {
                m_smem[sh_h] = mn;
                l_smem[sh_h] = l_smem[sh_h] * corr + ls;
                corr_smem[sh_h] = corr;
                if (!save_scores)
                    sc.tile_max[((int64_t) tile * T + t) * H + hk * 16 + sh_h] = bnkv_f2h(mt * kLn2 + 0.05f);
            }
        } else {
            const int sh_h = warp;
            const float va = lane < nk ? (ss[sh_h][lane] + ss[8 + sh_h][lane] + qmu_smem[sh_h]) : -FLT_MAX;
            if (save_scores && lane < nk)
                sc.tile_max[((int64_t) t * kBnkvSparseScoreCap + (k0 + lane)) * H + hk * 8 + sh_h] = bnkv_f2h(va * kLn2 + 0.05f);
            float mt = va;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float m_old = m_smem[sh_h];
            const float mn = fmaxf(m_old, mt);
            const float corr = (m_old == -FLT_MAX || mn == -FLT_MAX) ? 0.f : exp2f(m_old - mn);
            const float pa = (lane < nk && mn != -FLT_MAX) ? exp2f(va - mn) : 0.f;
            ps[sh_h][lane] = __float2half_rn(pa);
            float ls = bnkv_wsum(pa);
            if (lane == 0) {
                m_smem[sh_h] = mn;
                l_smem[sh_h] = l_smem[sh_h] * corr + ls;
                corr_smem[sh_h] = corr;
                if (!save_scores)
                    sc.tile_max[((int64_t) tile * T + t) * H + hk * 8 + sh_h] = bnkv_f2h(mt * kLn2 + 0.05f);
            }
        }
        __syncthreads();

        // ---- O = O * corr + P V_q4 via mma884_rr
        {
            const float c0 = corr_smem[hg * 8 + crow0], c1 = corr_smem[hg * 8 + crow1];
            if (!__all_sync(0xffffffffu, c0 == 1.f && c1 == 1.f)) {
                constexpr int kNN = (G == 16) ? 2 : 1;
#pragma unroll
                for (int nn = 0; nn < kNN; ++nn)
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
            if constexpr (G == 16) {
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
            } else {
                const int col_tile = warp * 4 + qp;
                const int vc0 = col_tile * 8 + b_col4;
#pragma unroll
                for (int sstep = 0; sstep < 8; ++sstep) {
                    const uint2 b = *(const uint2 *) (vs + (sstep * 4 + b_row) * kKS + vc0);
                    mma884_rr(o[0], pa[sstep][0], pa[sstep][1], b.x, b.y);
                }
            }
        }
        __syncthreads();
    }

    // ---- Store partial O and (m * ln2, l)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int hh = hg * 8 + ((i & 2) ? crow1 : crow0);
        const int64_t slot_th = ((int64_t) split * T + t) * H + hk * G + hh;
        float * po = sc.part_o + slot_th * kD;
        if constexpr (G == 16) {
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                const int d = (w4 * 8 + qp + 4 * nn) * 8 + (i & 4) + (lane & 2) + (i & 1);
                po[d] = o[nn][i];
            }
            if (w4 == 0 && qp == 0 && (lane & 2) == 0 && (i & 5) == 0) {
                const float mv = m_smem[hh];
                sc.part_ml[slot_th * 2] = (mv == -FLT_MAX) ? -FLT_MAX : (mv * kLn2);
                sc.part_ml[slot_th * 2 + 1] = l_smem[hh];
            }
        } else {
            const int d = (warp * 4 + qp) * 8 + (i & 4) + (lane & 2) + (i & 1);
            po[d] = o[0][i];
            if (warp == 0 && qp == 0 && (lane & 2) == 0 && (i & 5) == 0) {
                const float mv = m_smem[hh];
                sc.part_ml[slot_th * 2] = (mv == -FLT_MAX) ? -FLT_MAX : (mv * kLn2);
                sc.part_ml[slot_th * 2 + 1] = l_smem[hh];
            }
        }
    }
}

template <int E>
__global__ void bnkv_sparse_prep_k(const float * __restrict__ q, BnkvLayerBuf lb, BnkvScratch sc, int T, int H,
                                   int Hkv, float scale, BnkvBias bias) {
    constexpr int D = 32 * E;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int G = H / Hkv;
    const int hk = h / G;
    const int lane = threadIdx.x & 31;
    const int64_t th = (int64_t) t * H + h;
    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * D;

    if (t == 0 && h == hk * G && lane == 0) {
        sc.ref_cnt[hk] = 0;
        if (hk == 0) atomicAdd(sc.step_ctr, 1u);
    }

    float qv[E], muk[E];
    load_f32_lane<E>(q + (int64_t) t * ldq + (int64_t) h * D, qv);
    load_f32_lane<E>(lb.mu_k + (int64_t) hk * D, muk);
    float qmu = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) qmu += qv[i] * muk[i];
    qmu = bnkv_wsum(qmu) * scale;
    if (lane == 0) {
        sc.q_dot_mu[th] = qmu;
        sc.part_ml[th * 2] = -FLT_MAX;
        sc.part_ml[th * 2 + 1] = 0.f;
    }
    bnkv_rht_fwd<E>(qv);
    store_f32_lane<E>(sc.q_rot + th * D, qv);
}

template <int E, int G_BLK, int H_SPLIT>
__global__ void __launch_bounds__(32 * G_BLK) bnkv_sparse_pass1_k(BnkvLayerBuf lb, BnkvScratch sc,
                                                                  const int32_t * __restrict__ sel,
                                                                  const int32_t * __restrict__ n_sel, int T, int H,
                                                                  int Hkv, int ratio, int top_blocks, bool has_tail,
                                                                  const int * __restrict__ pos0_dev, int pos0_val,
                                                                  float scale) {
    constexpr int D = 32 * E;
    constexpr int kRowBytes = D / 2;
    constexpr int kThreads = 32 * G_BLK;
    constexpr int kVecPerRow = kRowBytes / 16;

    __shared__ __align__(16) uint8_t sm_k[kBnkvTile * kRowBytes];
    __shared__ __align__(16) uint8_t sm_v[kBnkvTile * kRowBytes];
    __shared__ float sm_ksc[kBnkvTile];
    __shared__ float sm_vsc[kBnkvTile];

    const int t = blockIdx.x;
    const int hk = blockIdx.y / H_SPLIT;
    const int hsub = blockIdx.y % H_SPLIT;
    const int split = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = (hk * H_SPLIT + hsub) * G_BLK + warp;
    const int64_t th = (int64_t) t * H + h;
    const int64_t slot_th = (int64_t) split * T * H + th;

    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos = pos0 + t;
    const int ns = n_sel[t];
    const int tail_start = has_tail ? ((qpos + 1) / ratio * ratio) : (qpos + 1);
    const int n_keys = (ns == 0) ? (qpos + 1) : (ns * ratio + (has_tail ? (qpos + 1 - tail_start) : 0));
    const int n_tiles = (n_keys + kBnkvTile - 1) / kBnkvTile;
    const int t_per = (n_tiles + kBnkvSparseSplits - 1) / kBnkvSparseSplits;
    const int tbeg = split * t_per;
    const int tend = min(n_tiles, tbeg + t_per);

    if (tbeg >= tend) {
        if (lane == 0) {
            sc.part_ml[slot_th * 2] = -FLT_MAX;
            sc.part_ml[slot_th * 2 + 1] = 0.f;
        }
        return;
    }

    const int32_t * sl = sel + (int64_t) t * top_blocks;
    float qv[E], acc[E];
    load_f32_lane<E>(sc.q_rot + th * D, qv);
    const float qmu = sc.q_dot_mu[th];
    float m = -FLT_MAX, l = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) acc[i] = 0.f;
    const float my_lvl = bnkv_lm4_init_lane();

    for (int tile = tbeg; tile < tend; ++tile) {
        const int k0 = tile * kBnkvTile;
        const int n_cur = min(kBnkvTile, n_keys - k0);
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_cur * kVecPerRow; idx += kThreads) {
            const int j = idx / kVecPerRow, v4 = idx % kVecPerRow;
            const int key = bnkv_sparse_cell(k0 + j, sl, ns, ratio, tail_start, has_tail);
            const int64_t row = (int64_t) key * Hkv + hk;
            ((uint4 *) (sm_k + j * kRowBytes))[v4] = ((const uint4 *) (lb.k_q4 + row * kRowBytes))[v4];
            ((uint4 *) (sm_v + j * kRowBytes))[v4] = ((const uint4 *) (lb.v_q4 + row * kRowBytes))[v4];
        }
        if (threadIdx.x < n_cur) {
            const int key = bnkv_sparse_cell(k0 + threadIdx.x, sl, ns, ratio, tail_start, has_tail);
            const int64_t row = (int64_t) key * Hkv + hk;
            sm_ksc[threadIdx.x] = __half2float(lb.k_sc[row]);
            sm_vsc[threadIdx.x] = __half2float(lb.v_sc[row]);
        }
        __syncthreads();

        float tile_m = -FLT_MAX;
        for (int j = 0; j < n_cur; ++j) {
            const float dot = bnkv_wsum(bnkv_dot_q4_lane<E>(sm_k + j * kRowBytes, qv, my_lvl));
            const float s = dot * sm_ksc[j] * scale + qmu;
            tile_m = fmaxf(tile_m, s);
            const float mn = fmaxf(m, s);
            const float c = (m == -FLT_MAX) ? 0.f : __expf(m - mn);
            const float p = __expf(s - mn);
            l = l * c + p;
            const float wv = p * sm_vsc[j];
            if (c != 1.f) {
#pragma unroll
                for (int i = 0; i < E; ++i) acc[i] *= c;
            }
            bnkv_acc_q4_lane<E>(sm_v + j * kRowBytes, wv, acc, my_lvl);
            m = mn;
        }
        if (lane == 0) sc.tile_max[((int64_t) tile * T + t) * H + h] = bnkv_f2h(tile_m + 0.05f);
    }

    store_f32_lane<E>(sc.part_o + slot_th * D, acc);
    if (lane == 0) {
        sc.part_ml[slot_th * 2] = m;
        sc.part_ml[slot_th * 2 + 1] = l;
    }
}

template <int E, int G_BLK>
__global__ void __launch_bounds__(32 * G_BLK) bnkv_sparse_collect_k(BnkvLayerBuf lb, BnkvScratch sc,
                                                                    const int32_t * __restrict__ sel,
                                                                    const int32_t * __restrict__ n_sel, int T, int H,
                                                                    int Hkv, int ratio, int top_blocks, bool has_tail,
                                                                    const int * __restrict__ pos0_dev, int pos0_val,
                                                                    float scale, float tau) {
    constexpr int D = 32 * E;
    constexpr int kRowBytes = D / 2;
    constexpr int kThreads = 32 * G_BLK;
    constexpr int kVecPerRow = kRowBytes / 16;

    __shared__ __align__(16) uint8_t sm_k[kBnkvTile * kRowBytes];
    __shared__ float sm_ksc[kBnkvTile];
    __shared__ int32_t sm_tok[kBnkvTile];
    __shared__ int sm_hit[kBnkvTile];
    __shared__ float sm_thr[16];
    __shared__ float2 sm_lut[256];
    __shared__ uint32_t sm_act;

    const int hk = blockIdx.y;
    const int t = blockIdx.z;
    const int G = H / Hkv;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos = pos0 + t;
    const int ns = n_sel[t];
    const int tail_start = has_tail ? ((qpos + 1) / ratio * ratio) : (qpos + 1);
    const int n_keys = (ns == 0) ? (qpos + 1) : (ns * ratio + (has_tail ? (qpos + 1 - tail_start) : 0));
    const int n_tiles = (n_keys + kBnkvTile - 1) / kBnkvTile;
    if (blockIdx.x >= n_tiles) return;

    for (int b = threadIdx.x; b < 256; b += kThreads)
        sm_lut[b] = make_float2(kBnkvLm4Levels[b & 0xfu], kBnkvLm4Levels[(b >> 4) & 0xfu]);
    if (threadIdx.x < G) {
        const int64_t th = (int64_t) t * H + hk * G + threadIdx.x;
        sm_thr[threadIdx.x] = sc.global_ml[th * 2] + logf(fmaxf(tau * sc.global_ml[th * 2 + 1], 1e-30f));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool has_h1 = (warp + G_BLK < G);
    const int32_t * sl = sel + (int64_t) t * top_blocks;
    int32_t * out_ref = sc.ref_tok + (int64_t) hk * kBnkvMaxRef;
    uint16_t * out_tmask = sc.ref_tmask + (int64_t) hk * kBnkvMaxRef;

    float qv0[E], qv1[E];
    const int64_t th0 = (int64_t) t * H + hk * G + warp;
    const float qmu0 = sc.q_dot_mu[th0];
    const float thr0 = sm_thr[warp];
    float qmu1 = 0.f, thr1 = FLT_MAX;
    bool q_loaded = false;

    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        if (warp == 0) {
            uint32_t a = 0u;
            if (lane < G) {
                const float tm = __half2float(sc.tile_max[((int64_t) tile * T + t) * H + hk * G + lane]);
                if (tm > sm_thr[lane]) a = 1u;
            }
            const uint32_t mask = __ballot_sync(0xffffffff, a != 0u);
            if (lane == 0) sm_act = mask;
        }
        __syncthreads();
        const uint32_t act = sm_act;
        if (act == 0u) continue;

        if (!q_loaded) {
            load_f32_lane<E>(sc.q_rot + th0 * D, qv0);
            if (has_h1) {
                const int64_t th1 = (int64_t) t * H + hk * G + warp + G_BLK;
                load_f32_lane<E>(sc.q_rot + th1 * D, qv1);
                qmu1 = sc.q_dot_mu[th1];
                thr1 = sm_thr[warp + G_BLK];
            }
            q_loaded = true;
        }

        const int k0 = tile * kBnkvTile;
        const int n_cur = min(kBnkvTile, n_keys - k0);
        for (int idx = threadIdx.x; idx < n_cur * kVecPerRow; idx += kThreads) {
            const int j = idx / kVecPerRow, v4 = idx % kVecPerRow;
            const int key = bnkv_sparse_cell(k0 + j, sl, ns, ratio, tail_start, has_tail);
            const int64_t row = (int64_t) key * Hkv + hk;
            ((uint4 *) (sm_k + j * kRowBytes))[v4] = ((const uint4 *) (lb.k_q4 + row * kRowBytes))[v4];
        }
        if (threadIdx.x < n_cur) {
            const int key = bnkv_sparse_cell(k0 + threadIdx.x, sl, ns, ratio, tail_start, has_tail);
            const int64_t row = (int64_t) key * Hkv + hk;
            sm_ksc[threadIdx.x] = __half2float(lb.k_sc[row]);
            sm_tok[threadIdx.x] = key;
            sm_hit[threadIdx.x] = 0;
        }
        __syncthreads();

        if (act & (1u << warp)) {
            for (int j = 0; j < n_cur; ++j) {
                if (sm_hit[j]) continue;
                const float s = bnkv_wsum(bnkv_dot_q4_sm<E>(sm_k + j * kRowBytes, qv0, sm_lut)) * sm_ksc[j] * scale + qmu0;
                if (lane == 0 && s > thr0) sm_hit[j] = 1;
            }
        }
        if (has_h1 && (act & (1u << (warp + G_BLK)))) {
            for (int j = 0; j < n_cur; ++j) {
                if (sm_hit[j]) continue;
                const float s = bnkv_wsum(bnkv_dot_q4_sm<E>(sm_k + j * kRowBytes, qv1, sm_lut)) * sm_ksc[j] * scale + qmu1;
                if (lane == 0 && s > thr1) sm_hit[j] = 1;
            }
        }
        __syncthreads();
        if (threadIdx.x < n_cur && sm_hit[threadIdx.x]) {
            const int dst = atomicAdd(&sc.ref_cnt[hk], 1);
            if (dst < kBnkvMaxRef) {
                out_ref[dst] = sm_tok[threadIdx.x];
                out_tmask[dst] = (uint16_t) (1u << t);
            }
        }
    }
}

// Zero-rescan sparse collector: scans saved L2 FP16 logits from Pass 1 (~3-4 us, zero k_q4 loads!)
template <int G>
__global__ void __launch_bounds__(256) bnkv_sparse_collect_fast_k(BnkvScratch sc, const int32_t * __restrict__ sel,
                                                                  const int32_t * __restrict__ n_sel, int T, int H,
                                                                  int Hkv, int ratio, int top_blocks, bool has_tail,
                                                                  const int * __restrict__ pos0_dev, int pos0_val,
                                                                  float tau) {
    __shared__ float sm_thr[16];
    const int hk = blockIdx.y;
    const int t = blockIdx.z;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos = pos0 + t;
    const int ns = n_sel[t];
    const int tail_start = has_tail ? ((qpos + 1) / ratio * ratio) : (qpos + 1);
    const int n_keys = (ns == 0) ? (qpos + 1) : (ns * ratio + (has_tail ? (qpos + 1 - tail_start) : 0));
    if (n_keys > kBnkvSparseScoreCap) return;

    if (threadIdx.x < G) {
        const int64_t th = (int64_t) t * H + hk * G + threadIdx.x;
        sm_thr[threadIdx.x] = sc.global_ml[th * 2] + logf(fmaxf(tau * sc.global_ml[th * 2 + 1], 1e-30f));
    }
    __syncthreads();

    const int k = blockIdx.x * 256 + threadIdx.x;
    bool hit = false;
    if (k < n_keys) {
        const half * row = sc.tile_max + ((int64_t) t * kBnkvSparseScoreCap + k) * H + hk * G;
        const uint4 v0 = ((const uint4 *) row)[0];
        const half2 * h0 = (const half2 *) &v0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h0[i]);
            if (f.x > sm_thr[2 * i] || f.y > sm_thr[2 * i + 1]) hit = true;
        }
        if constexpr (G == 16) {
            if (!hit) {
                const uint4 v1 = ((const uint4 *) row)[1];
                const half2 * h1 = (const half2 *) &v1;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __half22float2(h1[i]);
                    if (f.x > sm_thr[8 + 2 * i] || f.y > sm_thr[8 + 2 * i + 1]) hit = true;
                }
            }
        }
    }
    const unsigned bal = __ballot_sync(0xffffffffu, hit);
    if (bal) {
        const int lane = threadIdx.x & 31;
        int base = 0;
        if (lane == 0) base = atomicAdd(&sc.ref_cnt[hk], __popc(bal));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (hit) {
            const int dst = base + __popc(bal & ((1u << lane) - 1u));
            if (dst < kBnkvMaxRef) {
                const int32_t * sl = sel + (int64_t) t * top_blocks;
                sc.ref_tok[(int64_t) hk * kBnkvMaxRef + dst] = bnkv_sparse_cell(k, sl, ns, ratio, tail_start, has_tail);
                sc.ref_tmask[(int64_t) hk * kBnkvMaxRef + dst] = (uint16_t) (1u << t);
            }
        }
    }
}

// Volta mma.m8n8k4 Tensor-Core Parallel Exact + Coarse Delta Refinement for D = 256 Sparse Decode (G = 8 or 16)!
// gridDim.z = 2 * kBnkvSparseRefSplits: z < n_rs computes exact FP16 (O_add), z >= n_rs computes coarse WHT-4b (O_sub_wht).
constexpr int kBnkvSparseRefSplits = 8;

template <int G>
__global__ void __launch_bounds__(256, 2)
bnkv_sparse_refine_tc256_k(const float * __restrict__ q, BnkvScratch sc, int T, int H, int Hkv, float scale,
                           BnkvBias bias) {
    constexpr int kD = 256, kTile = 32, kKS = kD + 8;
    __shared__ __align__(16) half ks[kTile * kKS];       // 16,896 B
    __shared__ __align__(16) half vs[kTile * kKS];       // 16,896 B
    __shared__ float ss[16][kTile + 1];                  //  2,112 B
    __shared__ __align__(16) half ps[16][kTile + 4];     //  1,152 B
    __shared__ half2 sm_lut[256];                        //  1,024 B
    __shared__ uint16_t sm_tmask[kTile];
    __shared__ float m_smem[16], l_smem[16], corr_smem[16], qmu_smem[16], q_up_smem[16], q_scale_smem[16];

    const int t = blockIdx.x, hk = blockIdx.y;
    const bool coarse = (blockIdx.z >= kBnkvSparseRefSplits);
    const int rs = coarse ? (blockIdx.z - kBnkvSparseRefSplits) : blockIdx.z;
    const int slot_z = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;

    const int n_ref = min(sc.ref_cnt[hk], kBnkvMaxRef);
    const int n_rtiles = (n_ref + kTile - 1) / kTile;
    const int per_t = (n_rtiles + kBnkvSparseRefSplits - 1) / kBnkvSparseRefSplits;
    const int tbeg = rs * per_t;
    const int tend = min(n_rtiles, tbeg + per_t);

    if (tbeg >= tend) {
        if (tid < G) {
            const int64_t slot_th = ((int64_t) slot_z * T + t) * H + hk * G + tid;
            sc.part_ml[slot_th * 2] = -FLT_MAX;
            sc.part_ml[slot_th * 2 + 1] = 0.f;
        }
        return;
    }

    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * kD;
    const float sc2 = scale * kLog2e;
    if (tid < G) {
        m_smem[tid] = -FLT_MAX;
        l_smem[tid] = 0.f;
        corr_smem[tid] = 1.f;
        qmu_smem[tid] = coarse ? (sc.q_dot_mu[(int64_t) t * H + hk * G + tid] * kLog2e) : 0.f;
    }
    if (coarse) {
        sm_lut[tid] = __floats2half2_rn(kBnkvLm4Levels[tid & 0xfu], kBnkvLm4Levels[(tid >> 4) & 0xfu]);
        if (tid < G) {
            q_up_smem[tid] = sc2;
            q_scale_smem[tid] = 1.f;
        }
    } else {
        for (int hh = warp; hh < G; hh += 8) {
            const int h_abs = hk * G + hh;
            const float * qr = q + (int64_t) t * ldq + (int64_t) h_abs * kD;
            float amax = 0.f;
            for (int d = lane; d < kD; d += 32) amax = fmaxf(amax, fabsf(qr[d]));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const int e = amax > 0.f ? (int) ((__float_as_uint(amax) >> 23) & 0xffu) - 127 : 0;
            const float up = ldexpf(1.f, 8 - e);
            if (lane == 0) {
                q_up_smem[hh] = up;
                q_scale_smem[hh] = sc2 / up;
            }
        }
    }
    __syncthreads();

    const int hg = (G == 16) ? (warp & 1) : 0;
    const int w4 = warp >> 1;
    const int b_part = (G == 8) ? (warp & 1) : 0;

    uint32_t qa0[16], qa1[16];
    if constexpr (G == 16) {
        const int h_loc = hg * 8 + j;
        const int h_abs = hk * 16 + h_loc;
        const float up = q_up_smem[h_loc];
        const float * qr = coarse ? (sc.q_rot + ((int64_t) t * H + h_abs) * kD)
                                  : (q + (int64_t) t * ldq + (int64_t) h_abs * kD);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f0 = *(const float4 *) (qr + qp * 32 + 4 * i);
            qa0[2 * i] = h2u(__floats2half2_rn(sat_h(f0.x * up), sat_h(f0.y * up)));
            qa0[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f0.z * up), sat_h(f0.w * up)));
            const float4 f1 = *(const float4 *) (qr + (qp + 4) * 32 + 4 * i);
            qa1[2 * i] = h2u(__floats2half2_rn(sat_h(f1.x * up), sat_h(f1.y * up)));
            qa1[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f1.z * up), sat_h(f1.w * up)));
        }
    } else {
        const int h_abs = hk * 8 + j;
        const float up = q_up_smem[j];
        const float * qr = (coarse ? (sc.q_rot + ((int64_t) t * H + h_abs) * kD)
                                   : (q + (int64_t) t * ldq + (int64_t) h_abs * kD)) + (qp + 4 * b_part) * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = *(const float4 *) (qr + 4 * i);
            qa0[2 * i] = h2u(__floats2half2_rn(sat_h(f.x * up), sat_h(f.y * up)));
            qa0[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z * up), sat_h(f.w * up)));
        }
    }

    const uint16_t * tmasks = sc.ref_tmask + (int64_t) hk * kBnkvMaxRef;
    const half * rk = sc.ref_k + (int64_t) hk * kBnkvMaxRef * kD;
    const half * rv = sc.ref_v + (int64_t) hk * kBnkvMaxRef * kD;
    const uint8_t * rkq4 = sc.ref_kq4 + (int64_t) hk * kBnkvMaxRef * 128;
    const uint8_t * rvq4 = sc.ref_vq4 + (int64_t) hk * kBnkvMaxRef * 128;
    const half * rksc = sc.ref_ksc + (int64_t) hk * kBnkvMaxRef;
    const half * rvsc = sc.ref_vsc + (int64_t) hk * kBnkvMaxRef;
    const uint16_t tbit = (uint16_t) (1u << t);

    float o[2][8];
#pragma unroll
    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[nn][i] = 0.f;

    for (int rt = tbeg; rt < tend; ++rt) {
        const int u0 = rt * kTile;
        const int nk = min(kTile, n_ref - u0);
        if (tid < kTile) sm_tmask[tid] = (tid < nk) ? tmasks[u0 + tid] : 0u;
        __syncthreads();
        // Fast skip if no key in this 32-token tile belongs to row t!
        if (!__syncthreads_or(tid < nk && (sm_tmask[tid] & tbit) != 0u)) continue;

        if (!coarse) {
            for (int i = tid; i < kTile * 32; i += 256) {
                const int key = i >> 5, c8 = i & 31;
                const bool ok = (key < nk) && ((sm_tmask[key] & tbit) != 0u);
                uint4 uk = make_uint4(0u, 0u, 0u, 0u), uv = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    const int uu = u0 + key;
                    uk = ((const uint4 *) (rk + (int64_t) uu * kD))[c8];
                    uv = ((const uint4 *) (rv + (int64_t) uu * kD))[c8];
                }
                *(uint4 *) (ks + key * kKS + c8 * 8) = uk;
                *(uint4 *) (vs + key * kKS + c8 * 8) = uv;
            }
        } else {
            for (int i = tid; i < kTile * 32; i += 256) {
                const int key = i >> 5, c8 = i & 31;
                const bool ok = (key < nk) && ((sm_tmask[key] & tbit) != 0u);
                uint4 uk = make_uint4(0u, 0u, 0u, 0u), uv = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    const int uu = u0 + key;
                    const uint32_t pk = ((const uint32_t *) (rkq4 + (int64_t) uu * 128))[c8];
                    const uint32_t pv = ((const uint32_t *) (rvq4 + (int64_t) uu * 128))[c8];
                    const half2 ksc2 = __half2half2(rksc[uu]);
                    const half2 vsc2 = __half2half2(rvsc[uu]);
                    half2 * hk2 = (half2 *) &uk;
                    half2 * hv2 = (half2 *) &uv;
                    hk2[0] = __hmul2(sm_lut[pk & 0xffu], ksc2);
                    hk2[1] = __hmul2(sm_lut[(pk >> 8) & 0xffu], ksc2);
                    hk2[2] = __hmul2(sm_lut[(pk >> 16) & 0xffu], ksc2);
                    hk2[3] = __hmul2(sm_lut[(pk >> 24) & 0xffu], ksc2);
                    hv2[0] = __hmul2(sm_lut[pv & 0xffu], vsc2);
                    hv2[1] = __hmul2(sm_lut[(pv >> 8) & 0xffu], vsc2);
                    hv2[2] = __hmul2(sm_lut[(pv >> 16) & 0xffu], vsc2);
                    hv2[3] = __hmul2(sm_lut[(pv >> 24) & 0xffu], vsc2);
                }
                *(uint4 *) (ks + key * kKS + c8 * 8) = uk;
                *(uint4 *) (vs + key * kKS + c8 * 8) = uv;
            }
        }
        __syncthreads();

        float sv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) sv[i] = 0.f;
        const half * kr = ks + (w4 * 8 + j) * kKS;
        if constexpr (G == 16) {
            uint32_t kb[16];
            const uint4 * kp0 = (const uint4 *) (kr + qp * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) ((uint4 *) kb)[i] = kp0[i];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) mma884(sv, qa0[2 * kk], qa0[2 * kk + 1], kb[2 * kk], kb[2 * kk + 1]);
            const uint4 * kp1 = (const uint4 *) (kr + (qp + 4) * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) ((uint4 *) kb)[i] = kp1[i];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) mma884(sv, qa1[2 * kk], qa1[2 * kk + 1], kb[2 * kk], kb[2 * kk + 1]);
        } else {
            uint32_t kb[16];
            const uint4 * kp = (const uint4 *) (kr + (qp + 4 * b_part) * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) ((uint4 *) kb)[i] = kp[i];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) mma884(sv, qa0[2 * kk], qa0[2 * kk + 1], kb[2 * kk], kb[2 * kk + 1]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sv[i] += __shfl_xor_sync(0xffffffffu, sv[i], 4);
            sv[i] += __shfl_xor_sync(0xffffffffu, sv[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h_loc = (i & 2) ? crow1 : crow0;
                const int hh = (G == 16) ? (hg * 8 + h_loc) : (b_part * 8 + h_loc);
                const int kk = w4 * 8 + (i & 4) + (lane & 2) + (i & 1);
                ss[hh][kk] = sv[i];
            }
        }
        __syncthreads();

        if constexpr (G == 16) {
            const int sh_h = tid >> 4, sl_k = tid & 15;
            const int ka = sl_k, kb_i = sl_k + 16;
            const bool oka = (ka < nk) && ((sm_tmask[ka] & tbit) != 0u);
            const bool okb = (kb_i < nk) && ((sm_tmask[kb_i] & tbit) != 0u);
            const float qm = qmu_smem[sh_h];
            const float qf = q_scale_smem[sh_h];
            const float va = oka ? (ss[sh_h][ka] * qf + qm) : -FLT_MAX;
            const float vb = okb ? (ss[sh_h][kb_i] * qf + qm) : -FLT_MAX;
            float mt = fmaxf(va, vb);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float m_old = m_smem[sh_h];
            const float mn = fmaxf(m_old, mt);
            const float corr = (m_old == -FLT_MAX || mn == -FLT_MAX) ? 0.f : exp2f(m_old - mn);
            const float pa = (oka && mn != -FLT_MAX) ? exp2f(va - mn) : 0.f;
            const float pb = (okb && mn != -FLT_MAX) ? exp2f(vb - mn) : 0.f;
            ps[sh_h][ka] = __float2half_rn(pa);
            ps[sh_h][kb_i] = __float2half_rn(pb);
            float ls = pa + pb;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
            if (sl_k == 0) {
                m_smem[sh_h] = mn;
                l_smem[sh_h] = l_smem[sh_h] * corr + ls;
                corr_smem[sh_h] = corr;
            }
        } else {
            const int sh_h = warp;
            const bool oka = (lane < nk) && ((sm_tmask[lane] & tbit) != 0u);
            const float qf = q_scale_smem[sh_h];
            const float va = oka ? ((ss[sh_h][lane] + ss[8 + sh_h][lane]) * qf + qmu_smem[sh_h]) : -FLT_MAX;
            float mt = va;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float m_old = m_smem[sh_h];
            const float mn = fmaxf(m_old, mt);
            const float corr = (m_old == -FLT_MAX || mn == -FLT_MAX) ? 0.f : exp2f(m_old - mn);
            const float pa = (oka && mn != -FLT_MAX) ? exp2f(va - mn) : 0.f;
            ps[sh_h][lane] = __float2half_rn(pa);
            float ls = bnkv_wsum(pa);
            if (lane == 0) {
                m_smem[sh_h] = mn;
                l_smem[sh_h] = l_smem[sh_h] * corr + ls;
                corr_smem[sh_h] = corr;
            }
        }
        __syncthreads();

        {
            const float c0 = corr_smem[hg * 8 + crow0], c1 = corr_smem[hg * 8 + crow1];
            if (!__all_sync(0xffffffffu, c0 == 1.f && c1 == 1.f)) {
                constexpr int kNN = (G == 16) ? 2 : 1;
#pragma unroll
                for (int nn = 0; nn < kNN; ++nn)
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
            if constexpr (G == 16) {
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
            } else {
                const int col_tile = warp * 4 + qp;
                const int vc0 = col_tile * 8 + b_col4;
#pragma unroll
                for (int sstep = 0; sstep < 8; ++sstep) {
                    const uint2 b = *(const uint2 *) (vs + (sstep * 4 + b_row) * kKS + vc0);
                    mma884_rr(o[0], pa[sstep][0], pa[sstep][1], b.x, b.y);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int hh = hg * 8 + ((i & 2) ? crow1 : crow0);
        const int64_t slot_th = ((int64_t) slot_z * T + t) * H + hk * G + hh;
        float * po = sc.part_o + slot_th * kD;
        if constexpr (G == 16) {
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                const int d = (w4 * 8 + qp + 4 * nn) * 8 + (i & 4) + (lane & 2) + (i & 1);
                po[d] = o[nn][i];
            }
            if (w4 == 0 && qp == 0 && (lane & 2) == 0 && (i & 5) == 0) {
                const float mv = m_smem[hh];
                sc.part_ml[slot_th * 2] = (mv == -FLT_MAX) ? -FLT_MAX : (mv * kLn2);
                sc.part_ml[slot_th * 2 + 1] = l_smem[hh];
            }
        } else {
            const int d = (warp * 4 + qp) * 8 + (i & 4) + (lane & 2) + (i & 1);
            po[d] = o[0][i];
            if (warp == 0 && qp == 0 && (lane & 2) == 0 && (i & 5) == 0) {
                const float mv = m_smem[hh];
                sc.part_ml[slot_th * 2] = (mv == -FLT_MAX) ? -FLT_MAX : (mv * kLn2);
                sc.part_ml[slot_th * 2 + 1] = l_smem[hh];
            }
        }
    }
}

template <int E>
void launch_bnkv_sparse(const float * q, const BnkvLayerBuf & lb, const float * gate, const int32_t * sel,
                        const int32_t * n_sel, float * out, int T, int H, int Hkv, int ratio, int top_blocks,
                        bool has_tail, const int * pos0_dev, int pos0_val, float scale, const BnkvScratch & sc,
                        cudaStream_t s, BnkvBias bias) {
    const float tau = bnkv_tau();
    const int G = H / Hkv;
    const int max_sel_keys = top_blocks * ratio + (has_tail ? ratio : 0);
    const bool fast_collect = (max_sel_keys <= kBnkvSparseScoreCap);
    auto run_g = [&](auto g_blk_c, auto h_split_c) {
        constexpr int GB = decltype(g_blk_c)::value;
        constexpr int HS = decltype(h_split_c)::value;
        const int nsplit = (E == 8 && G == 8) ? 8 : kBnkvSparseSplits;
        bnkv_sparse_prep_k<E><<<dim3(H, T), 32, 0, s>>>(q, lb, sc, T, H, Hkv, scale, bias);
        if constexpr (E == 8 && (GB * HS == 16 || GB * HS == 8)) {
            constexpr int kG = GB * HS;
            static bool carved[8] = {};
            int dev = 0;
            cudaGetDevice(&dev);
            if (dev >= 0 && dev < 8 && !carved[dev]) {
                cudaFuncSetAttribute(bnkv_sparse_pass1_tc256_k<kG>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(bnkv_sparse_refine_tc256_k<kG>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                carved[dev] = true;
            }
            bnkv_sparse_pass1_tc256_k<kG><<<dim3(T, Hkv, nsplit), 256, 0, s>>>(
                lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, nsplit, fast_collect);
            bnkv_combine_coarse_k<E><<<dim3(H, T), 128, 0, s>>>(lb, sc, T, H, Hkv, 0, nsplit, bias.sink_zero);
            if (fast_collect) {
                const int gx_c = std::max(1, (max_sel_keys + 255) / 256);
                bnkv_sparse_collect_fast_k<kG><<<dim3(gx_c, Hkv, T), 256, 0, s>>>(
                    sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, tau);
            } else {
                bnkv_sparse_collect_k<E, GB><<<dim3(64, Hkv, T), 32 * GB, 0, s>>>(
                    lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, tau);
            }
            bnkv_fetch_exact_k<E><<<dim3(80, Hkv), 256, 0, s>>>(lb, sc, Hkv);
            bnkv_sparse_refine_tc256_k<kG><<<dim3(T, Hkv, 2 * kBnkvSparseRefSplits), 256, 0, s>>>(
                q, sc, T, H, Hkv, scale, bias);
            bnkv_refine_final_k<E, false><<<dim3(H, T), 128, 0, s>>>(lb, sc, gate, out, T, H, Hkv, ActQ8{}, 0,
                                                                     bias.interleaved_gate, kBnkvSparseRefSplits);
            bnkv_cache_wb_k<E><<<dim3(80, Hkv), 256, 0, s>>>(lb, sc, Hkv);
        } else {
            bnkv_sparse_pass1_k<E, GB, HS><<<dim3(T, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale);
            bnkv_combine_coarse_k<E><<<dim3(H, T), 128, 0, s>>>(lb, sc, T, H, Hkv, 0, nsplit, bias.sink_zero);
            bnkv_sparse_collect_k<E, GB><<<dim3(64, Hkv, T), 32 * GB, 0, s>>>(
                lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, tau);
            bnkv_fetch_exact_k<E><<<dim3(80, Hkv), 256, 0, s>>>(lb, sc, Hkv);
            bnkv_refine_split_k<E, GB, HS, true><<<dim3(T, Hkv * HS, kBnkvRefSplits), 32 * GB, 0, s>>>(
                q, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias);
            bnkv_refine_final_k<E, false><<<dim3(H, T), 128, 0, s>>>(lb, sc, gate, out, T, H, Hkv, ActQ8{}, 0,
                                                                     bias.interleaved_gate, kBnkvRefSplits);
            bnkv_cache_wb_k<E><<<dim3(80, Hkv), 256, 0, s>>>(lb, sc, Hkv);
        }
    };
    if (G == 16) run_g(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
    else if (G == 8) run_g(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
    else if (G == 4) run_g(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    else if (G == 2) run_g(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    else run_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
}

void bnkv_sparse_decode(const float * q, const BnkvLayerBuf & lb, const float * gate, const int32_t * sel,
                        const int32_t * n_sel, float * out, int T, int H, int Hkv, int D, int ratio, int top_blocks,
                        bool has_tail, const int * pos0_dev, int pos0_val, float scale, const BnkvScratch & sc,
                        cudaStream_t s, BnkvBias bias) {
    if (D == 128)
        launch_bnkv_sparse<4>(q, lb, gate, sel, n_sel, out, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val,
                              scale, sc, s, bias);
    else if (D == 256)
        launch_bnkv_sparse<8>(q, lb, gate, sel, n_sel, out, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val,
                              scale, sc, s, bias);
    else
        throw std::runtime_error("bnkv_sparse_decode: unsupported head dim " + std::to_string(D));
}

void bnkv_attn_decode(const float * q, const BnkvLayerBuf & lb, const float * gate, float * out, int T, int H,
                      int Hkv, int D, const int * pos0_dev, int pos0_val, float scale, const BnkvScratch & sc,
                      cudaStream_t s, ActQ8 * q_out, int q_row0, BnkvBias bias) {
    if (D == 128)
        launch_bnkv_decode<4>(q, lb, gate, out, T, H, Hkv, pos0_dev, pos0_val, scale, sc, s, q_out, q_row0, bias);
    else if (D == 256)
        launch_bnkv_decode<8>(q, lb, gate, out, T, H, Hkv, pos0_dev, pos0_val, scale, sc, s, q_out, q_row0, bias);
    else
        throw std::runtime_error("bnkv_attn_decode: unsupported head dim " + std::to_string(D));
}

}  // namespace bnk
