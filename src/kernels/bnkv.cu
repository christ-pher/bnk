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

BnkvCachePlan bnkv_plan_cache(int max_ctx, int n_layers, int n_slots, int Hkv, int D, size_t avail_cache_bytes) {
    BnkvCachePlan plan;
    const size_t per_slot_layer = (size_t) Hkv * (2 * (size_t) D * sizeof(half) + sizeof(int32_t) + sizeof(uint32_t));
    const size_t per_slot_total = (size_t) std::max(1, n_layers) * (size_t) std::max(1, n_slots) * per_slot_layer;

    int cold_sets = kBnkvCacheColdSets;
    const char * env_k = std::getenv("BNK_BNKV_CACHE_K");
    if (env_k && env_k[0]) {
        const int req_toks = std::max(kBnkvCacheColdSets * kBnkvCacheWays, std::atoi(env_k) * 1024);
        int cs = kBnkvCacheColdSets;
        while (cs * kBnkvCacheWays < req_toks && cs < (1 << 17)) cs <<= 1;
        cold_sets = cs;
    } else {
        // Default auto-scaling cap: up to 64K tokens per slot (or larger if user sets BNK_BNKV_CACHE_K),
        // bounded by max_ctx and avail_cache_bytes so full-context elastic K/V never OOMs.
        const int max_auto_toks = std::min(std::max(kBnkvCacheColdSets * kBnkvCacheWays, max_ctx), 65536);
        while ((cold_sets << 1) * kBnkvCacheWays <= max_auto_toks) {
            const int next_cs = cold_sets << 1;
            const size_t need = (size_t) (kBnkvCacheBase + next_cs * kBnkvCacheWays) * per_slot_total;
            if (need <= avail_cache_bytes) cold_sets = next_cs;
            else break;
        }
    }

    plan.cache_cold_sets = cold_sets;
    plan.cache_cap = kBnkvCacheBase + cold_sets * kBnkvCacheWays;
    plan.vram_per_layer = (size_t) plan.cache_cap * per_slot_layer;

    // Adaptive Dual-Mode (Regime A native FP16 -> Regime B seamless bnkv spillover):
    // Enabled by default up to 4 * cold_sets (0 = force pure Regime B from token 0).
    int direct_cap = cold_sets * kBnkvCacheWays;
    const char * env_dir = std::getenv("BNK_BNKV_DIRECT");
    if (env_dir && env_dir[0]) {
        const int req = std::atoi(env_dir);
        if (req <= 0) direct_cap = 0;
        else direct_cap = std::min(req, cold_sets * kBnkvCacheWays);
    }
    plan.direct_cap = direct_cap;
    return plan;
}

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
    sz += align256(Hkv_s * kBnkvMaxRef * sizeof(uint32_t));
    sz += align256(Hkv_s * kBnkvMaxRef * sizeof(int32_t));
    sz += align256(Hkv_s * sizeof(int32_t));
    sz += align256(Hkv_s * kBnkvMaxRef * D * sizeof(half));
    sz += align256(Hkv_s * kBnkvMaxRef * D * sizeof(half));
    sz += align256(Hkv_s * kBnkvMaxRef * sizeof(uint8_t));
    sz += align256(Hkv_s * kBnkvMaxRef * sizeof(int32_t));
    sz += align256(Hkv_s * sizeof(int32_t));
    sz += align256(Hkv_s * kBnkvDedupCap * sizeof(uint64_t));
    sz += align256(Hkv_s * kBnkvDedupCap * sizeof(uint64_t));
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
    sc.ref_tmask = (uint32_t *) take(Hkv_s * kBnkvMaxRef * sizeof(uint32_t));
    sc.ref_cidx = (int32_t *) take(Hkv_s * kBnkvMaxRef * sizeof(int32_t));
    sc.ref_cnt = (int32_t *) take(Hkv_s * sizeof(int32_t));
    sc.ref_k = (half *) take(Hkv_s * kBnkvMaxRef * D * sizeof(half));
    sc.ref_v = (half *) take(Hkv_s * kBnkvMaxRef * D * sizeof(half));
    sc.ref_miss = (uint8_t *) take(Hkv_s * kBnkvMaxRef * sizeof(uint8_t));
    sc.miss_idx = (int32_t *) take(Hkv_s * kBnkvMaxRef * sizeof(int32_t));
    sc.miss_cnt = (int32_t *) take(Hkv_s * sizeof(int32_t));
    sc.dedup_key = (uint64_t *) take(Hkv_s * kBnkvDedupCap * sizeof(uint64_t));
    sc.dedup_slot = (uint64_t *) take(Hkv_s * kBnkvDedupCap * sizeof(uint64_t));
    sc.step_ctr = (uint32_t *) take(sizeof(uint32_t));
}

namespace {

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr int kBnkvRefSplits = 12;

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

// Dedicated non-overlapping cache slots (token-major [cache_cap][Hkv][D] for cache_k/v; [Hkv][cache_cap] for tags):
//   [0 .. kBnkvSinks)                 -> exact sinks (never evicted!)
//   [kBnkvSinks .. kBnkvCacheBase)    -> exact 64-token local ring (never evicted by Pass-2 writeback!)
//   [kBnkvCacheBase .. cache_cap)     -> cache_cold_sets x 4-way set-associative exact cache
// High-word Fibonacci XOR-folded 4-way hash:
//   - For tok < 4 * cache_cold_sets (direct_cap): hi == 0 -> fold == 0 -> bijective slot kBnkvCacheBase + tok!
//     Zero data movement on Regime A -> Regime B spillover (100% pre-warmed exact cache immediately!).
//   - For tok >= 4 * cache_cold_sets: epoch hi is multiplied by golden ratio 2654435761u and XORed into set_idx,
//     eliminating periodic power-of-2 set thrashing across [32K..1M]!
__device__ __forceinline__ int bnkv_cache_set_base(const BnkvLayerBuf & lb, int tok) {
    const uint32_t k = 31u - (uint32_t) __clz((unsigned int) lb.cache_cold_sets);
    const uint32_t hi = (uint32_t) tok >> (k + 2u);
    const uint32_t lo_set = ((uint32_t) tok >> 2u) & (uint32_t) (lb.cache_cold_sets - 1);
    const uint32_t fold = hi ? ((hi * 2654435761u) >> (32u - k)) : 0u;
    return kBnkvCacheBase + ((int) (lo_set ^ fold) << 2);
}

__device__ __forceinline__ int bnkv_local_slot(int tok) {
    return kBnkvSinks + (tok & (kBnkvLocal - 1));
}

// Single-thread O(1) cache probe: returns slot in [0..lb.cache_cap) on hit, or -1 on miss.
__device__ __forceinline__ int32_t bnkv_cache_probe(const BnkvLayerBuf & lb, int hk, int tok) {
    if (!lb.cache_tag) return -1;
    const int64_t tbase = (int64_t) hk * lb.cache_cap;
    if (tok < kBnkvSinks) {
        return (lb.cache_tag[tbase + tok] == tok) ? tok : -1;
    }
    const int lslot = bnkv_local_slot(tok);
    if (lb.cache_tag[tbase + lslot] == tok) return lslot;
    const int s0 = bnkv_cache_set_base(lb, tok);
    const int4 tags = *(const int4 *) &lb.cache_tag[tbase + s0];
    if (tags.x == tok) return s0;
    if (tags.y == tok) return s0 + 1;
    if (tags.z == tok) return s0 + 2;
    if (tags.w == tok) return s0 + 3;
    return -1;
}

__device__ __forceinline__ void bnkv_record_unique_ref(const BnkvLayerBuf & lb, const BnkvScratch & sc, int hk,
                                                       int slot, int32_t tok, uint32_t mask_val) {
    const int64_t off = (int64_t) hk * kBnkvMaxRef + slot;
    sc.ref_tok[off] = tok;
    sc.ref_tmask[off] = mask_val;
    const int32_t hit_slot = bnkv_cache_probe(lb, hk, tok);
    sc.ref_cidx[off] = hit_slot;
    sc.ref_miss[off] = (hit_slot < 0) ? 1 : 0;
    if (hit_slot >= 0) {
        // Pin this cache slot for the current step so Direct-to-Cache miss fetch never evicts an active hit!
        if (lb.cache_stamp) lb.cache_stamp[(int64_t) hk * lb.cache_cap + hit_slot] = *sc.step_ctr;
    } else {
        const int m = atomicAdd(&sc.miss_cnt[hk], 1);
        if (m < kBnkvMaxRef) sc.miss_idx[(int64_t) hk * kBnkvMaxRef + m] = slot;
    }
}

// Exact 32-element ActQ8 store when each lane holds 8 contiguous floats (E == 8, D == 256):
// 4 consecutive lanes = 32 contiguous elements -> 1 scale q.d and 2 sums q.s.
__device__ __forceinline__ void quant8_store(const float (&r)[8], int64_t i, ActQ8 q) {
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(r[k]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float dd = amax / 127.f;
    const float id = dd > 0.f ? 1.f / dd : 0.f;
    const int a0 = __float2int_rn(r[0] * id), b0 = __float2int_rn(r[1] * id),
              c0 = __float2int_rn(r[2] * id), e0 = __float2int_rn(r[3] * id);
    const int a1 = __float2int_rn(r[4] * id), b1 = __float2int_rn(r[5] * id),
              c1 = __float2int_rn(r[6] * id), e1 = __float2int_rn(r[7] * id);
    *(char4 *) (q.q + i) = make_char4((signed char) a0, (signed char) b0, (signed char) c0, (signed char) e0);
    *(char4 *) (q.q + i + 4) = make_char4((signed char) a1, (signed char) b1, (signed char) c1, (signed char) e1);
    const int lane = threadIdx.x & 31;
    if ((lane & 3) == 0) q.d[i / 32] = dd;
    if (q.s) {
        int sm = a0 + b0 + c0 + e0 + a1 + b1 + c1 + e1;
        sm += __shfl_xor_sync(0xffffffffu, sm, 1);
        if ((lane & 1) == 0) q.s[i / 16] = (int16_t) sm;
    }
    if (q.h) {
        *(half2 *) (q.h + i) = __floats2half2_rn(fminf(fmaxf(r[0], -65504.f), 65504.f), fminf(fmaxf(r[1], -65504.f), 65504.f));
        *(half2 *) (q.h + i + 2) = __floats2half2_rn(fminf(fmaxf(r[2], -65504.f), 65504.f), fminf(fmaxf(r[3], -65504.f), 65504.f));
        *(half2 *) (q.h + i + 4) = __floats2half2_rn(fminf(fmaxf(r[4], -65504.f), 65504.f), fminf(fmaxf(r[5], -65504.f), 65504.f));
        *(half2 *) (q.h + i + 6) = __floats2half2_rn(fminf(fmaxf(r[6], -65504.f), 65504.f), fminf(fmaxf(r[7], -65504.f), 65504.f));
    }
}

// ------------------------------------------------------------------------------------------------ Reset / Mean / Store
__global__ void bnkv_reset_tags_k(int32_t * tags, uint32_t * stamps, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        tags[i] = -1;
        stamps[i] = 0;
    }
}

__global__ void bnkv_invalidate_tags_from_k(int32_t * tags, int n, int from_pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && tags[i] >= from_pos) tags[i] = -1;
}

// One-shot spillover cache initializer: copies sinks [0..16) and local tail [n_existing-64..n_existing)
// from direct_k/v (= cache_k/v[80..]) into [0..80), and tags [80+16..80+n_existing) in-place with ZERO cold copies!
template <int E>
__global__ void bnkv_spill_copy_special_k(BnkvLayerBuf lb, int n_existing, int Hkv) {
    constexpr int D = 32 * E;
    const int idx = blockIdx.x;
    const int hk = blockIdx.y % Hkv;
    const bool is_v = blockIdx.y >= Hkv;
    const int sink_n = min(n_existing, kBnkvSinks);
    const int loc_beg = max(kBnkvSinks, n_existing - kBnkvLocal);
    const int loc_n = max(0, n_existing - loc_beg);
    int tok = -1, dst_slot = -1;
    if (idx < sink_n) {
        tok = idx;
        dst_slot = idx;
    } else if (idx < sink_n + loc_n) {
        tok = loc_beg + (idx - sink_n);
        dst_slot = bnkv_local_slot(tok);
    } else {
        return;
    }
    half * base = is_v ? lb.cache_v : lb.cache_k;
    const int64_t src_row = (int64_t) (kBnkvCacheBase + tok) * Hkv + hk;
    const int64_t dst_row = (int64_t) dst_slot * Hkv + hk;
    copy_f16_lane<E>(base + src_row * D, base + dst_row * D);
}

__global__ void bnkv_spill_init_tags_k(BnkvLayerBuf lb, int n_existing, int Hkv) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    const int hk = blockIdx.y;
    if (slot >= lb.cache_cap) return;
    const int64_t tidx = (int64_t) hk * lb.cache_cap + slot;
    int32_t tag = -1;
    if (slot < kBnkvSinks) {
        tag = (slot < n_existing) ? slot : -1;
    } else if (slot < kBnkvCacheBase) {
        const int loc_beg = max(kBnkvSinks, n_existing - kBnkvLocal);
        const int rem = slot - kBnkvSinks;
        // Find the unique tok in [loc_beg .. n_existing) with (tok & (kBnkvLocal - 1)) == rem
        if (n_existing > loc_beg) {
            const int hi = n_existing - 1;
            const int cand = (hi & ~(kBnkvLocal - 1)) | rem;
            const int tok = (cand <= hi) ? cand : (cand - kBnkvLocal);
            if (tok >= loc_beg && tok < n_existing) tag = tok;
        }
    } else {
        // Under high-word XOR-folded hashing, all p in [kBnkvSinks..n_existing) have hi == 0 and are ALREADY
        // sitting in-place at slot kBnkvCacheBase + p -> 100% pre-warmed 4-way cache with zero data movement!
        const int p = slot - kBnkvCacheBase;
        if (p >= kBnkvSinks && p < n_existing) tag = p;
    }
    lb.cache_tag[tidx] = tag;
    lb.cache_stamp[tidx] = 0u;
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
    // Populate exact VRAM sink slots [0..16), local ring [16..80), and pre-warm cold slots [80..80+cold_cap)
    // for the first cold_cap tokens (bijective hi==0 mapping: zero races, instant 100% cache warmup even in Regime B!).
    if (lb.cache_k && lb.cache_v && lb.cache_tag) {
        const int64_t tbase = (int64_t) hk * lb.cache_cap;
        const int cold_cap = lb.cache_cold_sets * kBnkvCacheWays;
        if (pos < kBnkvSinks) {
            const int64_t kv_row = (int64_t) pos * Hkv + hk;
            store_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + kv_row * D, x);
            if (!is_v && (threadIdx.x & 31) == 0) lb.cache_tag[tbase + pos] = pos;
        } else {
            const int s0 = bnkv_cache_set_base(lb, pos);
            if (pos < cold_cap) {
                const int cslot = kBnkvCacheBase + pos;
                const int64_t kv_row = (int64_t) cslot * Hkv + hk;
                store_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + kv_row * D, x);
                if (!is_v && (threadIdx.x & 31) == 0) {
                    const int w_self = pos & 3;
#pragma unroll
                    for (int w = 0; w < kBnkvCacheWays; ++w)
                        if (w != w_self && lb.cache_tag[tbase + s0 + w] == pos) lb.cache_tag[tbase + s0 + w] = -1;
                    lb.cache_tag[tbase + cslot] = pos;
                }
            } else if (!is_v && (threadIdx.x & 31) == 0) {
                // Invalidate any stale 4-way cold-cache entry for `pos` (critical on speculative rollback / rewind!)
#pragma unroll
                for (int w = 0; w < kBnkvCacheWays; ++w)
                    if (lb.cache_tag[tbase + s0 + w] == pos) lb.cache_tag[tbase + s0 + w] = -1;
            }
            if (t >= T - kBnkvLocal) {
                const int lslot = bnkv_local_slot(pos);
                const int64_t kv_row = (int64_t) lslot * Hkv + hk;
                store_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + kv_row * D, x);
                if (!is_v && (threadIdx.x & 31) == 0) lb.cache_tag[tbase + lslot] = pos;
            }
        }
    }
    load_f32_lane<E>((is_v ? lb.mu_v : lb.mu_k) + (int64_t) hk * D, mu);
#pragma unroll
    for (int i = 0; i < E; ++i) x[i] -= mu[i];
    bnkv_rht_fwd<E>(x);
    bnkv_quant_pack_warp<E>(x, (is_v ? lb.v_q4 : lb.k_q4) + dst_row * (D / 2), (is_v ? lb.v_sc : lb.k_sc) + dst_row);
}

// (bnkv_qprep_k fused directly into Pass 0 p0_split == 0!)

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

    if (p0_split == 0) {
        if (t == 0 && hsub == 0 && warp == 0 && lane == 0) {
            sc.ref_cnt[hk] = 0;
            sc.active_cnt[hk] = 0;
            sc.miss_cnt[hk] = 0;
            if (hk == 0) atomicAdd(sc.step_ctr, 1u);
        }
        float qv0[E], muk[E];
        load_f32_lane<E>(q + (int64_t) t * ldq + (int64_t) h * D, qv0);
        load_f32_lane<E>(lb.mu_k + (int64_t) hk * D, muk);
        float qmu = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) qmu += qv0[i] * muk[i];
        qmu = bnkv_wsum(qmu) * scale;
        if (lane == 0) sc.q_dot_mu[th] = qmu;
        bnkv_rht_fwd<E>(qv0);
        store_f32_lane<E>(sc.q_rot + th * D, qv0);
    }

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
            const int64_t tidx = (int64_t) hk * lb.cache_cap + slot;
            if (lb.cache_tag[tidx] == tok) {
                const int64_t kv_row = (int64_t) slot * Hkv + hk;
                src_k = lb.cache_k + kv_row * D;
                src_v = lb.cache_v + kv_row * D;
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

    if (p0_split == 0) {
        if (r0 == 0 && hsub == 0 && warp == 0 && lane == 0) {
            sc.ref_cnt[hk] = 0;
            sc.active_cnt[hk] = 0;
            sc.miss_cnt[hk] = 0;
            if (hk == 0) atomicAdd(sc.step_ctr, 1u);
        }
        float muk[4];
        load_f32_lane<4>(lb.mu_k + (int64_t) hk * kD, muk);
        const int r_end = min(T, r0 + kRows);
        for (int row = r0; row < r_end; ++row) {
            float qv[4];
            load_f32_lane<4>(q + (int64_t) row * ldq + (int64_t) h * kD, qv);
            float qmu = qv[0] * muk[0] + qv[1] * muk[1] + qv[2] * muk[2] + qv[3] * muk[3];
            qmu = bnkv_wsum(qmu) * scale;
            const int64_t th = (int64_t) row * H + h;
            if (lane == 0) sc.q_dot_mu[th] = qmu;
            bnkv_rht_fwd<4>(qv);
            store_f32_lane<4>(sc.q_rot + th * kD, qv);
        }
    }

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
            const int64_t tidx = (int64_t) hk * lb.cache_cap + slot;
            if (lb.cache_tag[tidx] == tok) {
                const int64_t kv_row = (int64_t) slot * Hkv + hk;
                src_k = lb.cache_k + kv_row * kD;
                src_v = lb.cache_v + kv_row * kD;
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
__global__ void __launch_bounds__(32 * G_BLK, (G_BLK <= 3) ? 4 : ((G_BLK <= 4) ? 3 : ((G_BLK >= 16) ? 1 : 2)))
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
            if (dst < kBnkvMaxRef)
                bnkv_record_unique_ref(lb, sc, hk, dst, k0 + threadIdx.x, (uint16_t) sm_hit[threadIdx.x]);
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
            if (dst < kBnkvMaxRef)
                bnkv_record_unique_ref(lb, sc, hk, dst, k0 + threadIdx.x, 0xffffu);
        }
    }
}

// ------------------------------------------------------------------------------------------------ Pass 2a: Zero-Copy Cache Hit + Miss-Only Exact FP16 Fetch (2-Way Set-Associative Cache)
template <int E>
__global__ void __launch_bounds__(256) bnkv_fetch_exact_k(BnkvLayerBuf lb, BnkvScratch sc, int Hkv) {
    constexpr int D = 32 * E;
    const int hk = blockIdx.y;
    const int n_ref = min(sc.ref_cnt[hk], kBnkvMaxRef);
    const int32_t * toks = sc.ref_tok + (int64_t) hk * kBnkvMaxRef;
    int32_t * rcidx = sc.ref_cidx + (int64_t) hk * kBnkvMaxRef;
    half * rk = sc.ref_k + (int64_t) hk * kBnkvMaxRef * D;
    half * rv = sc.ref_v + (int64_t) hk * kBnkvMaxRef * D;
    uint8_t * rmiss = sc.ref_miss + (int64_t) hk * kBnkvMaxRef;
    const int lane = threadIdx.x & 31;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_warps = gridDim.x * (blockDim.x >> 5);

    for (int u = warp_id; u < n_ref; u += n_warps) {
        const int tok = toks[u];
        int32_t hit_idx = (lane == 0) ? bnkv_cache_probe(lb, hk, tok) : -1;
        hit_idx = __shfl_sync(0xffffffffu, hit_idx, 0);
        if (hit_idx < 0) {
            const int64_t row = (int64_t) tok * Hkv + hk;
            copy_f16_lane<E>(lb.host_k + row * D, rk + (int64_t) u * D);
            copy_f16_lane<E>(lb.host_v + row * D, rv + (int64_t) u * D);
        }
        if (lane == 0) {
            rcidx[u] = hit_idx;
            rmiss[u] = (hit_idx < 0) ? 1 : 0;
            if (hit_idx < 0) {
                const int m = atomicAdd(&sc.miss_cnt[hk], 1);
                if (m < kBnkvMaxRef) sc.miss_idx[(int64_t) hk * kBnkvMaxRef + m] = u;
            }
        }
    }
}

// Direct-to-Cache Pinned Miss Fetch (all 80 SMs, zero writeback pass!):
// Every cache hit in this step was pinned with cache_stamp == stamp during collect, so any unpinned way
// (claimed via atomicExch != stamp) can be written DIRECTLY into lb.cache_k/v + lb.cache_tag + ref_cidx!
// Falls back to sc.ref_k/v only in the <0.1% case where all 4 ways of a set are pinned in the same step.
template <int E>
__global__ void __launch_bounds__(256) bnkv_fetch_misses_k(BnkvLayerBuf lb, BnkvScratch sc, int Hkv) {
    constexpr int D = 32 * E;
    const int hk = blockIdx.y;
    const int n_miss = min(sc.miss_cnt[hk], kBnkvMaxRef);
    if (n_miss <= 0) return;
    const int32_t * midx = sc.miss_idx + (int64_t) hk * kBnkvMaxRef;
    const int32_t * toks = sc.ref_tok + (int64_t) hk * kBnkvMaxRef;
    int32_t * rcidx = sc.ref_cidx + (int64_t) hk * kBnkvMaxRef;
    half * rk = sc.ref_k + (int64_t) hk * kBnkvMaxRef * D;
    half * rv = sc.ref_v + (int64_t) hk * kBnkvMaxRef * D;
    const uint32_t stamp = *sc.step_ctr;
    const int lane = threadIdx.x & 31;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_warps = gridDim.x * (blockDim.x >> 5);
    const bool has_cache = (lb.cache_k && lb.cache_v && lb.cache_tag && lb.cache_stamp);
    const int64_t tbase = (int64_t) hk * lb.cache_cap;

    for (int m = warp_id; m < n_miss; m += n_warps) {
        const int u = midx[m];
        const int tok = toks[u];
        int32_t won_slot = -1;
        if (lane == 0 && has_cache) {
            if (tok < kBnkvSinks) {
                if (atomicExch(&lb.cache_stamp[tbase + tok], stamp) != stamp) won_slot = tok;
            } else {
                const int s0 = bnkv_cache_set_base(lb, tok);
                const int64_t idx0 = tbase + s0;
                const int4 tags = *(const int4 *) &lb.cache_tag[idx0];
                const int32_t t_arr[4] = {tags.x, tags.y, tags.z, tags.w};
                const int base_w = (int) ((stamp ^ (uint32_t) tok) & 3u);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int cand = (base_w + k) & 3;
                    if (t_arr[cand] < 0 && atomicExch(&lb.cache_stamp[idx0 + cand], stamp) != stamp) {
                        won_slot = s0 + cand;
                        break;
                    }
                }
                if (won_slot < 0) {
                    const uint4 st4 = *(const uint4 *) &lb.cache_stamp[idx0];
                    const uint32_t st_arr[4] = {st4.x, st4.y, st4.z, st4.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int cand = (base_w + k) & 3;
                        if (st_arr[cand] != stamp && atomicExch(&lb.cache_stamp[idx0 + cand], stamp) != stamp) {
                            won_slot = s0 + cand;
                            break;
                        }
                    }
                }
            }
        }
        won_slot = __shfl_sync(0xffffffffu, won_slot, 0);
        const int64_t row = (int64_t) tok * Hkv + hk;
        if (won_slot >= 0) {
            const int64_t kv_row = (int64_t) won_slot * Hkv + hk;
            copy_f16_lane<E>(lb.host_k + row * D, lb.cache_k + kv_row * D);
            copy_f16_lane<E>(lb.host_v + row * D, lb.cache_v + kv_row * D);
            __syncwarp();
            if (lane == 0) {
                lb.cache_tag[tbase + won_slot] = tok;
                rcidx[u] = won_slot;
            }
        } else {
            copy_f16_lane<E>(lb.host_k + row * D, rk + (int64_t) u * D);
            copy_f16_lane<E>(lb.host_v + row * D, rv + (int64_t) u * D);
        }
    }
}

// ------------------------------------------------------------------------------------------------ Pass 2b (Volta TC): Parallel Exact + Coarse Delta Refinement (D = 128, T > 1)
// gridDim.z = 2 * kBnkvRefSplits: z in [0..kBnkvRefSplits) computes exact FP16 (O_add, m_add, l_add)
// while z in [kBnkvRefSplits..2*kBnkvRefSplits) computes coarse WHT-4b (O_sub_wht, m_sub, l_sub)
// concurrently across SMs in a single wave (~120 regs, 0 spills, 2 CTAs/SM)!
template <int G_BLK, int H_SPLIT, bool HAS_BIAS>
__global__ void __launch_bounds__(32 * G_BLK, 2)
bnkv_refine_tc128_k(const float * __restrict__ q, BnkvLayerBuf lb, BnkvScratch sc, int T, int H, int Hkv,
                    const int * __restrict__ pos0_dev, int pos0_val, float scale, BnkvBias bias, int n_rs) {
    constexpr int kD = 128, kRows = 8, kKeys = 32, kKS = kD + 8;
    constexpr int kThreads = 32 * G_BLK;
    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * kD;

    __shared__ __align__(16) half kv_s[kKeys * kKS];
    __shared__ __align__(16) half ps[G_BLK][kRows * kKeys];
    __shared__ half2 sm_lut[256];
    __shared__ int32_t sm_tok[kKeys];
    __shared__ int32_t sm_cidx[kKeys];
    __shared__ uint16_t sm_hmask[kKeys];
    __shared__ uint32_t sm_tile_hmask;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int r0 = blockIdx.x * kRows;
    const int hk = blockIdx.y / H_SPLIT;
    const int hsub = blockIdx.y % H_SPLIT;
    const int h = (hk * H_SPLIT + hsub) * G_BLK + warp;
    const bool coarse = (blockIdx.z >= n_rs);
    const int rs = coarse ? (blockIdx.z - n_rs) : blockIdx.z;
    const int slot_z = blockIdx.z;

    const int n_ref = min(sc.ref_cnt[hk], kBnkvMaxRef);
    const int n_rtiles = (n_ref + kKeys - 1) / kKeys;
    const int per_t = (n_rtiles + n_rs - 1) / n_rs;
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
    const uint32_t * hmasks = sc.ref_tmask + (int64_t) hk * kBnkvMaxRef;
    const int32_t * rcidx = sc.ref_cidx + (int64_t) hk * kBnkvMaxRef;
    const uint32_t h_local_bit = 1u << (hsub * G_BLK + warp);
    const uint32_t blk_hmask = ((1u << G_BLK) - 1u) << (hsub * G_BLK);
    const half * rk = sc.ref_k + (int64_t) hk * kBnkvMaxRef * kD;
    const half * rv = sc.ref_v + (int64_t) hk * kBnkvMaxRef * kD;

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
            sm_cidx[threadIdx.x] = ok ? rcidx[u0 + threadIdx.x] : -1;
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
                const int kidx = min(key, n_cur - 1);
                const int cslot = sm_cidx[kidx];
                const half * src_k = (cslot >= 0) ? (lb.cache_k + ((int64_t) cslot * Hkv + hk) * kD)
                                                  : (rk + (int64_t) (u0 + kidx) * kD);
                *(uint4 *) (kv_s + key * kKS + c8 * 8) = ((const uint4 *) src_k)[c8];
            }
        } else {
            for (int idx = threadIdx.x; idx < kKeys * 16; idx += kThreads) {
                const int key = idx >> 4, c8 = idx & 15;
                const int kidx = min(key, n_cur - 1);
                const int64_t row = (int64_t) sm_tok[kidx] * Hkv + hk;
                const uint32_t pk = ((const uint32_t *) (lb.k_q4 + row * 64))[c8];
                const half2 ksc2 = __half2half2(lb.k_sc[row]);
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
                const int kidx = min(key, n_cur - 1);
                const int cslot = sm_cidx[kidx];
                const half * src_v = (cslot >= 0) ? (lb.cache_v + ((int64_t) cslot * Hkv + hk) * kD)
                                                  : (rv + (int64_t) (u0 + kidx) * kD);
                *(uint4 *) (kv_s + key * kKS + c8 * 8) = ((const uint4 *) src_v)[c8];
            }
        } else {
            for (int idx = threadIdx.x; idx < kKeys * 16; idx += kThreads) {
                const int key = idx >> 4, c8 = idx & 15;
                const int kidx = min(key, n_cur - 1);
                const int64_t row = (int64_t) sm_tok[kidx] * Hkv + hk;
                const uint32_t pv = ((const uint32_t *) (lb.v_q4 + row * 64))[c8];
                const half2 vsc2 = __half2half2(lb.v_sc[row]);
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
__global__ void __launch_bounds__(32 * G_BLK) bnkv_refine_split_k(const float * __restrict__ q, BnkvLayerBuf lb,
                                                                  BnkvScratch sc, int T, int H, int Hkv,
                                                                  const int * __restrict__ pos0_dev, int pos0_val,
                                                                  float scale, BnkvBias bias) {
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
    __shared__ int32_t sm_cidx[kRTile];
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
    const uint32_t * tmasks = sc.ref_tmask + (int64_t) hk * kBnkvMaxRef;
    const int32_t * rcidx = sc.ref_cidx + (int64_t) hk * kBnkvMaxRef;
    const half * rk = sc.ref_k + (int64_t) hk * kBnkvMaxRef * D;
    const half * rv = sc.ref_v + (int64_t) hk * kBnkvMaxRef * D;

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
        if (threadIdx.x < n_cur) {
            const int tok = toks[u0 + threadIdx.x];
            const int64_t row = (int64_t) tok * Hkv + hk;
            sm_tok[threadIdx.x] = tok;
            sm_cidx[threadIdx.x] = rcidx[u0 + threadIdx.x];
            sm_ksc[threadIdx.x] = __half2float(lb.k_sc[row]);
            sm_vsc[threadIdx.x] = __half2float(lb.v_sc[row]);
            if constexpr (USE_TMASK) sm_tmask[threadIdx.x] = (uint16_t) tmasks[u0 + threadIdx.x];
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_cur * kF16Vec; idx += kThreads) {
            const int j = idx / kF16Vec, v4 = idx % kF16Vec;
            const int cslot = sm_cidx[j];
            const half * sk = (cslot >= 0) ? (lb.cache_k + ((int64_t) cslot * Hkv + hk) * D)
                                           : (rk + (int64_t) (u0 + j) * D);
            const half * sv = (cslot >= 0) ? (lb.cache_v + ((int64_t) cslot * Hkv + hk) * D)
                                           : (rv + (int64_t) (u0 + j) * D);
            ((uint4 *) (sm_rk + j * D))[v4] = ((const uint4 *) sk)[v4];
            ((uint4 *) (sm_rv + j * D))[v4] = ((const uint4 *) sv)[v4];
        }
        for (int idx = threadIdx.x; idx < n_cur * kQ4Vec; idx += kThreads) {
            const int j = idx / kQ4Vec, v4 = idx % kQ4Vec;
            const int64_t row = (int64_t) sm_tok[j] * Hkv + hk;
            ((uint4 *) (sm_kq4 + j * kRowBytes))[v4] = ((const uint4 *) (lb.k_q4 + row * kRowBytes))[v4];
            ((uint4 *) (sm_vq4 + j * kRowBytes))[v4] = ((const uint4 *) (lb.v_q4 + row * kRowBytes))[v4];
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
                                                           bool interleaved_gate, int64_t ldg, int n_ref_splits) {
    constexpr int D = 32 * E;
    constexpr int kW = 4;
    __shared__ float sm_m[kW];
    __shared__ float sm_la[kW], sm_ls[kW];
    __shared__ float sm_oa[kW][D], sm_os[kW][D];

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int G = H / Hkv;
    const int hk = h / G;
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

        if (w == 0) {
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
                const int64_t g_off = interleaved_gate ? ((th * 2 + 1) * D)
                                                       : (ldg ? ((int64_t) t * ldg + (int64_t) h * D) : (th * D));
                load_f32_lane<E>(gate + g_off, gv);
#pragma unroll
                for (int i = 0; i < E; ++i) res[i] = O_cur[i] * inv * bnkv_sigmoid(gv[i]);
            } else {
#pragma unroll
                for (int i = 0; i < E; ++i) res[i] = O_cur[i] * inv;
            }
            if (out) store_f32_lane<E>(out + th * D, res);
            if constexpr (Q_OUT) {
                const int64_t base_q = (int64_t) (q_row0 + t) * act.cols_pad + (int64_t) h * D + lane * E;
                if constexpr (E == 4)
                    quant4_store(make_float4(res[0], res[1], res[2], res[3]), base_q, act);
                else
                    quant8_store(res, base_q, act);
            }
        }
    } else if (w == 0) {
        float L_cur = sc.global_ml[th * 2 + 1];
        float O_cur[E];
        load_f32_lane<E>(sc.out_coarse + th * D, O_cur);
        const float inv = (L_cur > 0.f) ? (1.f / L_cur) : 0.f;
        float res[E];
        if (gate) {
            float gv[E];
            const int64_t g_off = interleaved_gate ? ((th * 2 + 1) * D)
                                                   : (ldg ? ((int64_t) t * ldg + (int64_t) h * D) : (th * D));
            load_f32_lane<E>(gate + g_off, gv);
#pragma unroll
            for (int i = 0; i < E; ++i) res[i] = O_cur[i] * inv * bnkv_sigmoid(gv[i]);
        } else {
#pragma unroll
            for (int i = 0; i < E; ++i) res[i] = O_cur[i] * inv;
        }
        if (out) store_f32_lane<E>(out + th * D, res);
        if constexpr (Q_OUT) {
            const int64_t base_q = (int64_t) (q_row0 + t) * act.cols_pad + (int64_t) h * D + lane * E;
            if constexpr (E == 4)
                quant4_store(make_float4(res[0], res[1], res[2], res[3]), base_q, act);
            else
                quant8_store(res, base_q, act);
        }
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
        constexpr int kTargetCtas = (GB >= 16) ? 80 : ((GB <= 4) ? 192 : 144);
        const int nsplit = nsplit_env > 0 ? nsplit_env : std::max(1, std::min(kBnkvSplitsMax, kTargetCtas / (Hkv * HS)));
        static const int rs_env = [] {
            const char * e = std::getenv("BNK_BNKV_RSPLITS");
            return (e && e[0]) ? std::atoi(e) : 0;
        }();
        const int n_rs_tc = rs_env > 0 ? std::max(1, std::min(40, rs_env))
                                       : std::max(4, std::min(24, 96 / std::max(1, Hkv * HS)));
        static const bool prof_env = std::getenv("BNK_BNKV_PROFILE") && std::atoi(std::getenv("BNK_BNKV_PROFILE")) != 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool prof = prof_env && (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone);
        cudaEvent_t ev[8];
        if (prof) { for (int i = 0; i < 8; ++i) cudaEventCreate(&ev[i]); cudaEventRecord(ev[0], s); }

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
                static bool carve_set[8] = {};
                int dev = 0;
                cudaGetDevice(&dev);
                if (dev >= 0 && dev < 8 && !carve_set[dev]) {
                    const int carve = (GB <= 4) ? 100 : 50;
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, false>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, carve);
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, true>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, carve);
                    cudaFuncSetAttribute(bnkv_refine_tc128_k<GB, HS, false>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(bnkv_refine_tc128_k<GB, HS, true>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    carve_set[dev] = true;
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
                bnkv_collect_tc128_k<GB><<<dim3(std::max(1, 320 / Hkv), Hkv), 32 * GB, 0, s>>>(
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

        bnkv_fetch_misses_k<E><<<dim3(80, Hkv), 256, 0, s>>>(lb, sc, Hkv);
        if (prof) cudaEventRecord(ev[5], s);

        int n_rs_used = kBnkvRefSplits;
        if constexpr (E == 4) {
            if (T > 1) {
                n_rs_used = n_rs_tc;
                if (bias.table)
                    bnkv_refine_tc128_k<GB, HS, true><<<dim3((T + 7) / 8, Hkv * HS, 2 * n_rs_tc), 32 * GB, 0, s>>>(
                        q, lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias, n_rs_tc);
                else
                    bnkv_refine_tc128_k<GB, HS, false><<<dim3((T + 7) / 8, Hkv * HS, 2 * n_rs_tc), 32 * GB, 0, s>>>(
                        q, lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias, n_rs_tc);
            } else {
                bnkv_refine_split_k<E, GB, HS><<<dim3(T, Hkv * HS, kBnkvRefSplits), 32 * GB, 0, s>>>(
                    q, lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias);
            }
        } else {
            bnkv_refine_split_k<E, GB, HS><<<dim3(T, Hkv * HS, kBnkvRefSplits), 32 * GB, 0, s>>>(
                q, lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias);
        }
        if (q_out)
            bnkv_refine_final_k<E, true><<<dim3(H, T), 128, 0, s>>>(lb, sc, gate, out, T, H, Hkv, *q_out, q_row0, bias.interleaved_gate, bias.ldg, n_rs_used);
        else
            bnkv_refine_final_k<E, false><<<dim3(H, T), 128, 0, s>>>(lb, sc, gate, out, T, H, Hkv, ActQ8{}, 0, bias.interleaved_gate, bias.ldg, n_rs_used);
        if (prof) cudaEventRecord(ev[6], s);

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

void bnkv_layer_reset(BnkvLayerBuf & lb, int Hkv, int D, cudaStream_t s) {
    CUDA_CHECK(cudaMemsetAsync(lb.mu_k, 0, (size_t) Hkv * D * sizeof(float), s));
    CUDA_CHECK(cudaMemsetAsync(lb.mu_v, 0, (size_t) Hkv * D * sizeof(float), s));
    lb.mu_frozen = false;
    lb.direct_active = (lb.direct_cap > 0);
    bnkv_cache_reset(lb, Hkv, s);
}

void bnkv_cache_reset(const BnkvLayerBuf & lb, int Hkv, cudaStream_t s) {
    if (lb.cache_tag && lb.cache_stamp) {
        const int n = Hkv * lb.cache_cap;
        bnkv_reset_tags_k<<<(n + 255) / 256, 256, 0, s>>>(lb.cache_tag, lb.cache_stamp, n);
    }
}

void bnkv_cache_invalidate_from(const BnkvLayerBuf & lb, int Hkv, int from_pos, cudaStream_t s) {
    if (lb.cache_tag) {
        const int n = Hkv * lb.cache_cap;
        bnkv_invalidate_tags_from_k<<<(n + 255) / 256, 256, 0, s>>>(lb.cache_tag, n, from_pos);
    }
}

void bnkv_spill_direct_to_compressed(BnkvLayerBuf & lb, int n_existing, int Hkv, int D, cudaStream_t s) {
    if (!lb.direct_active) return;
    const int n_tok = std::max(0, std::min(n_existing, lb.direct_cap));
    half * dk = lb.direct_k(Hkv, D);
    half * dv = lb.direct_v(Hkv, D);
    if (n_tok > 0) {
        const size_t bytes = (size_t) n_tok * Hkv * D * sizeof(half);
        CUDA_CHECK(cudaMemcpyAsync(lb.host_k, dk, bytes, cudaMemcpyDefault, s));
        CUDA_CHECK(cudaMemcpyAsync(lb.host_v, dv, bytes, cudaMemcpyDefault, s));
        if (n_tok >= kBnkvMeanWarmup) {
            if (D == 128)
                bnkv_freeze_mean_k<4><<<Hkv * 2, 32, 0, s>>>(dk, dv, lb.mu_k, lb.mu_v, Hkv, kBnkvSinks, kBnkvMeanWarmup);
            else if (D == 256)
                bnkv_freeze_mean_k<8><<<Hkv * 2, 32, 0, s>>>(dk, dv, lb.mu_k, lb.mu_v, Hkv, kBnkvSinks, kBnkvMeanWarmup);
            else
                throw std::runtime_error("bnkv_spill: unsupported head dim " + std::to_string(D));
            lb.mu_frozen = true;
        } else {
            CUDA_CHECK(cudaMemsetAsync(lb.mu_k, 0, (size_t) Hkv * D * sizeof(float), s));
            CUDA_CHECK(cudaMemsetAsync(lb.mu_v, 0, (size_t) Hkv * D * sizeof(float), s));
            lb.mu_frozen = false;
        }
        if (D == 128) {
            bnkv_repack_k<4><<<dim3(n_tok, Hkv * 2), 32, 0, s>>>(
                dk, dv, lb.mu_k, lb.mu_v, lb.k_q4, lb.k_sc, lb.v_q4, lb.v_sc, Hkv, n_tok);
            bnkv_spill_copy_special_k<4><<<dim3(kBnkvCacheBase, Hkv * 2), 32, 0, s>>>(lb, n_tok, Hkv);
        } else {
            bnkv_repack_k<8><<<dim3(n_tok, Hkv * 2), 32, 0, s>>>(
                dk, dv, lb.mu_k, lb.mu_v, lb.k_q4, lb.k_sc, lb.v_q4, lb.v_sc, Hkv, n_tok);
            bnkv_spill_copy_special_k<8><<<dim3(kBnkvCacheBase, Hkv * 2), 32, 0, s>>>(lb, n_tok, Hkv);
        }
    } else {
        CUDA_CHECK(cudaMemsetAsync(lb.mu_k, 0, (size_t) Hkv * D * sizeof(float), s));
        CUDA_CHECK(cudaMemsetAsync(lb.mu_v, 0, (size_t) Hkv * D * sizeof(float), s));
        lb.mu_frozen = false;
    }
    if (lb.cache_tag && lb.cache_stamp) {
        bnkv_spill_init_tags_k<<<dim3((lb.cache_cap + 255) / 256, Hkv), 256, 0, s>>>(lb, n_tok, Hkv);
    }
    lb.direct_active = false;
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
// Fuses Q-RHT + counter reset directly into Pass 1 (eliminates bnkv_sparse_prep_k launch and HBM q_rot read!).
template <int G>
__global__ void __launch_bounds__(256, 2) bnkv_sparse_pass1_tc256_k(const float * __restrict__ q, BnkvLayerBuf lb,
                                                                    BnkvScratch sc, const int32_t * __restrict__ sel,
                                                                    const int32_t * __restrict__ n_sel, int T, int H,
                                                                    int Hkv, int ratio, int top_blocks, bool has_tail,
                                                                    const int * __restrict__ pos0_dev, int pos0_val,
                                                                    float scale, int nsplit, bool save_scores,
                                                                    BnkvBias bias) {
    constexpr int kD = 256, kTile = 32, kKS = kD + 8;
    __shared__ __align__(16) half ks[kTile * kKS];       // 16,896 B (reused as float qrot[G][256] during fused prep!)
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

    // Fused Q-prep + counter reset (split == 0 writes sc.q_rot & sc.q_dot_mu for refine; all splits load qa from SMEM!)
    if (t == 0 && split == 0 && tid == 0) {
        sc.ref_cnt[hk] = 0;
        sc.miss_cnt[hk] = 0;
        if (hk == 0) atomicAdd(sc.step_ctr, 1u);
    }
    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * kD;
    float * qr_smem = (float *) ks;
    {
        float muk[8];
        load_f32_lane<8>(lb.mu_k + (int64_t) hk * kD, muk);
        for (int h_loc = warp; h_loc < G; h_loc += 8) {
            const int h_abs = hk * G + h_loc;
            const int64_t th = (int64_t) t * H + h_abs;
            float qv[8];
            load_f32_lane<8>(q + (int64_t) t * ldq + (int64_t) h_abs * kD, qv);
            float qmu = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) qmu += qv[i] * muk[i];
            qmu = bnkv_wsum(qmu) * scale;
            if (lane == 0) {
                qmu_smem[h_loc] = qmu * kLog2e;
                if (split == 0) sc.q_dot_mu[th] = qmu;
            }
            bnkv_rht_fwd<8>(qv);
            store_f32_lane<8>(qr_smem + h_loc * kD, qv);
            if (split == 0) store_f32_lane<8>(sc.q_rot + th * kD, qv);
        }
    }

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
    __syncthreads();

    const float sc2 = scale * kLog2e;
    const int32_t * sl = sel + (int64_t) t * top_blocks;
    const int hg = (G == 16) ? (warp & 1) : 0;
    const int w4 = warp >> 1;
    const int b_part = (G == 8) ? (warp & 1) : 0;

    uint32_t qa0[16], qa1[16];
    if constexpr (G == 16) {
        const float * qr = qr_smem + (hg * 8 + j) * kD;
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
        const float * qr = qr_smem + j * kD + (qp + 4 * b_part) * 32;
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
                const int64_t sbase = ((int64_t) t * H + hk * 16 + sh_h) * kBnkvSparseScoreCap + k0;
                if (ka < nk) sc.tile_max[sbase + ka] = bnkv_f2h(va * kLn2 + 0.05f);
                if (kb_i < nk) sc.tile_max[sbase + kb_i] = bnkv_f2h(vb * kLn2 + 0.05f);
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
                sc.tile_max[((int64_t) t * H + hk * 8 + sh_h) * kBnkvSparseScoreCap + (k0 + lane)] = bnkv_f2h(va * kLn2 + 0.05f);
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
        sc.miss_cnt[hk] = 0;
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
            if (dst < kBnkvMaxRef)
                bnkv_record_unique_ref(lb, sc, hk, dst, sm_tok[threadIdx.x], (1u << t) | 0xffff0000u);
        }
    }
}

// Zero-rescan sparse collector with lock-free 64-bit atomicCAS window-union deduplication + fused 4-way cache probe!
// Reads coalesced [t][h][k] L2 FP32 log2 logits from Pass 1, emits each unique token ONCE, saves exact FP32
// coarse logits into sc.ref_s_coarse (so coarse refine skips K_q4 loads & Q*K^T WMMA completely!), probes VRAM cache,
// and records ONLY cache misses into miss_idx so bnkv_fetch_misses_k skips 100% of hits!
template <int G>
__global__ void __launch_bounds__(256) bnkv_sparse_collect_fast_k(BnkvLayerBuf lb, BnkvScratch sc,
                                                                  const int32_t * __restrict__ sel,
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
    uint32_t hmask = 0u;
    if (k < n_keys) {
        const half * base = sc.tile_max + ((int64_t) t * H + hk * G) * kBnkvSparseScoreCap + k;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (__half2float(base[(int64_t) g * kBnkvSparseScoreCap]) > sm_thr[g]) hmask |= (1u << g);
        }
    }
    if (!hmask) return;

    const int32_t * sl = sel + (int64_t) t * top_blocks;
    const int32_t tok = bnkv_sparse_cell(k, sl, ns, ratio, tail_start, has_tail);
    const uint32_t mask_val = (1u << t) | (hmask << 16);
    if (T == 1) {
        const int dst = atomicAdd(&sc.ref_cnt[hk], 1);
        if (dst < kBnkvMaxRef) bnkv_record_unique_ref(lb, sc, hk, dst, tok, mask_val);
        return;
    }

    const uint32_t stamp = *sc.step_ctr;
    const uint64_t want = ((uint64_t) stamp << 32) | (uint32_t) tok;
    uint64_t * dkey = sc.dedup_key + (int64_t) hk * kBnkvDedupCap;
    uint64_t * dslot = sc.dedup_slot + (int64_t) hk * kBnkvDedupCap;
    uint32_t h = ((uint32_t) tok * 2654435761u) & (kBnkvDedupCap - 1u);
    for (int probe = 0; probe < 128; ++probe) {
        const uint64_t cur = *(volatile uint64_t *) &dkey[h];
        if (cur == want) {
            uint64_t sv;
            do { sv = *(volatile uint64_t *) &dslot[h]; } while ((uint32_t) (sv >> 32) != stamp);
            const int slot = (int) (uint32_t) sv;
            if (slot < kBnkvMaxRef) atomicOr(&sc.ref_tmask[(int64_t) hk * kBnkvMaxRef + slot], mask_val);
            return;
        }
        if ((uint32_t) (cur >> 32) != stamp) {
            const uint64_t old = (uint64_t) atomicCAS((unsigned long long *) &dkey[h],
                                                      (unsigned long long) cur, (unsigned long long) want);
            if (old == cur) {
                const int slot = atomicAdd(&sc.ref_cnt[hk], 1);
                if (slot < kBnkvMaxRef) bnkv_record_unique_ref(lb, sc, hk, slot, tok, mask_val);
                __threadfence();
                *(volatile uint64_t *) &dslot[h] =
                    ((uint64_t) stamp << 32) | (uint32_t) (slot < kBnkvMaxRef ? slot : kBnkvMaxRef);
                return;
            }
            if (old == want) {
                uint64_t sv;
                do { sv = *(volatile uint64_t *) &dslot[h]; } while ((uint32_t) (sv >> 32) != stamp);
                const int slot = (int) (uint32_t) sv;
                if (slot < kBnkvMaxRef) atomicOr(&sc.ref_tmask[(int64_t) hk * kBnkvMaxRef + slot], mask_val);
                return;
            }
        }
        h = (h + 1u) & (kBnkvDedupCap - 1u);
    }
    const int dst = atomicAdd(&sc.ref_cnt[hk], 1);
    if (dst < kBnkvMaxRef) bnkv_record_unique_ref(lb, sc, hk, dst, tok, mask_val);
}

// Volta mma.m8n8k4 Tensor-Core Parallel Exact + Coarse Delta Refinement for D = 256 Sparse Decode (G = 8 or 16)!
// - G == 16: 1 row x 16 heads = 16 logical rows per CTA (gridDim.x = T).
// - G == 8:  2 rows x 8 heads = 16 logical rows per CTA (gridDim.x = (T + 1) / 2), halving K/V loads!
// - gridDim.z = 2 * n_rs: z < n_rs computes exact FP16 (O_add), z >= n_rs computes coarse WHT-4b (O_sub_wht).
// - When use_saved_coarse is true, coarse CTAs read exact FP32 log2 Pass-1 scores from sc.ref_s_coarse (L2)
//   and SKIP k_q4 loads, ks[] SMEM writes, and Q*K^T WMMA completely!
template <int G>
__global__ void __launch_bounds__(256, 2)
bnkv_sparse_refine_tc256_k(const float * __restrict__ q, BnkvLayerBuf lb, BnkvScratch sc, int T, int H, int Hkv,
                           float scale, BnkvBias bias, int n_rs) {
    constexpr int kD = 256, kTile = 32, kKS = kD + 8;
    __shared__ __align__(16) half ks[kTile * kKS];       // 16,896 B
    __shared__ __align__(16) half vs[kTile * kKS];       // 16,896 B
    __shared__ float ss[16][kTile + 1];                  //  2,112 B
    __shared__ __align__(16) half ps[16][kTile + 4];     //  1,152 B
    __shared__ half2 sm_lut[256];                        //  1,024 B
    __shared__ uint32_t sm_tmask[kTile];
    __shared__ int32_t sm_tok[kTile];
    __shared__ int32_t sm_cidx[kTile];
    __shared__ float m_smem[16], l_smem[16], corr_smem[16], qmu_smem[16], q_up_smem[16], q_scale_smem[16];

    const int t0 = (G == 8) ? (2 * blockIdx.x) : blockIdx.x;
    const int t1 = t0 + 1;
    const bool has_t1 = (G == 8) ? (t1 < T) : false;
    const int t1_c = has_t1 ? t1 : t0;
    const int hk = blockIdx.y;
    const bool coarse = (blockIdx.z >= n_rs);
    const int rs = coarse ? (blockIdx.z - n_rs) : blockIdx.z;
    const int slot_z = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;

    const int n_ref = min(sc.ref_cnt[hk], kBnkvMaxRef);
    const int n_rtiles = (n_ref + kTile - 1) / kTile;
    const int per_t = (n_rtiles + n_rs - 1) / n_rs;
    const int tbeg = rs * per_t;
    const int tend = min(n_rtiles, tbeg + per_t);

    if (tbeg >= tend) {
        if (tid < 16) {
            if constexpr (G == 16) {
                const int64_t slot_th = ((int64_t) slot_z * T + t0) * H + hk * 16 + tid;
                sc.part_ml[slot_th * 2] = -FLT_MAX;
                sc.part_ml[slot_th * 2 + 1] = 0.f;
            } else {
                const bool ok = (tid < 8) || has_t1;
                if (ok) {
                    const int row_z = (tid < 8) ? t0 : t1;
                    const int64_t slot_th = ((int64_t) slot_z * T + row_z) * H + hk * 8 + (tid & 7);
                    sc.part_ml[slot_th * 2] = -FLT_MAX;
                    sc.part_ml[slot_th * 2 + 1] = 0.f;
                }
            }
        }
        return;
    }

    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * kD;
    const float sc2 = scale * kLog2e;
    if (tid < 16) {
        m_smem[tid] = -FLT_MAX;
        l_smem[tid] = 0.f;
        corr_smem[tid] = 1.f;
        const int row_h = (G == 16) ? t0 : ((tid < 8) ? t0 : t1_c);
        const int g_h = (G == 16) ? tid : (tid & 7);
        qmu_smem[tid] = coarse ? (sc.q_dot_mu[(int64_t) row_h * H + hk * G + g_h] * kLog2e) : 0.f;
    }
    if (coarse) {
        sm_lut[tid] = __floats2half2_rn(kBnkvLm4Levels[tid & 0xfu], kBnkvLm4Levels[(tid >> 4) & 0xfu]);
        if (tid < 16) {
            q_up_smem[tid] = sc2;
            q_scale_smem[tid] = 1.f;
        }
    } else {
        for (int hh = warp; hh < 16; hh += 8) {
            const int row_h = (G == 16) ? t0 : ((hh < 8) ? t0 : t1_c);
            const int g_h = (G == 16) ? hh : (hh & 7);
            const int h_abs = hk * G + g_h;
            const float * qr = q + (int64_t) row_h * ldq + (int64_t) h_abs * kD;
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

    const int hg = warp & 1;
    const int w4 = warp >> 1;

    uint32_t qa0[16], qa1[16];
    {
        const int h_loc = hg * 8 + j;
        const int row_q = (G == 16) ? t0 : (hg ? t1_c : t0);
        const int g_q = (G == 16) ? h_loc : j;
        const int h_abs = hk * G + g_q;
        const float up = q_up_smem[h_loc];
        const float * qr = coarse ? (sc.q_rot + ((int64_t) row_q * H + h_abs) * kD)
                                  : (q + (int64_t) row_q * ldq + (int64_t) h_abs * kD);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f0 = *(const float4 *) (qr + qp * 32 + 4 * i);
            qa0[2 * i] = h2u(__floats2half2_rn(sat_h(f0.x * up), sat_h(f0.y * up)));
            qa0[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f0.z * up), sat_h(f0.w * up)));
            const float4 f1 = *(const float4 *) (qr + (qp + 4) * 32 + 4 * i);
            qa1[2 * i] = h2u(__floats2half2_rn(sat_h(f1.x * up), sat_h(f1.y * up)));
            qa1[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f1.z * up), sat_h(f1.w * up)));
        }
    }

    const int32_t * toks = sc.ref_tok + (int64_t) hk * kBnkvMaxRef;
    const uint32_t * tmasks = sc.ref_tmask + (int64_t) hk * kBnkvMaxRef;
    const int32_t * rcidx = sc.ref_cidx + (int64_t) hk * kBnkvMaxRef;
    const half * rk = sc.ref_k + (int64_t) hk * kBnkvMaxRef * kD;
    const half * rv = sc.ref_v + (int64_t) hk * kBnkvMaxRef * kD;
    const uint32_t tmask_blk = (G == 16) ? (1u << t0) : ((1u << t0) | (has_t1 ? (1u << t1) : 0u));

    float o[2][8];
#pragma unroll
    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[nn][i] = 0.f;

    for (int rt = tbeg; rt < tend; ++rt) {
        const int u0 = rt * kTile;
        const int nk = min(kTile, n_ref - u0);
        if (tid < kTile) {
            const bool ok = tid < nk;
            sm_tmask[tid] = ok ? tmasks[u0 + tid] : 0u;
            sm_tok[tid] = ok ? toks[u0 + tid] : 0;
            sm_cidx[tid] = ok ? rcidx[u0 + tid] : -1;
        }
        __syncthreads();
        // Fast skip if no key in this 32-token tile belongs to row(s) handled by this CTA!
        if (!__syncthreads_or(tid < nk && (sm_tmask[tid] & tmask_blk) != 0u)) continue;

        if (!coarse) {
            for (int i = tid; i < kTile * 32; i += 256) {
                const int key = i >> 5, c8 = i & 31;
                const bool ok = (key < nk) && ((sm_tmask[key] & tmask_blk) != 0u);
                uint4 uk = make_uint4(0u, 0u, 0u, 0u), uv = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    const int cslot = sm_cidx[key];
                    const half * sk = (cslot >= 0) ? (lb.cache_k + ((int64_t) cslot * Hkv + hk) * kD)
                                                   : (rk + (int64_t) (u0 + key) * kD);
                    const half * sv_p = (cslot >= 0) ? (lb.cache_v + ((int64_t) cslot * Hkv + hk) * kD)
                                                     : (rv + (int64_t) (u0 + key) * kD);
                    uk = ((const uint4 *) sk)[c8];
                    uv = ((const uint4 *) sv_p)[c8];
                }
                *(uint4 *) (ks + key * kKS + c8 * 8) = uk;
                *(uint4 *) (vs + key * kKS + c8 * 8) = uv;
            }
        } else {
            for (int i = tid; i < kTile * 32; i += 256) {
                const int key = i >> 5, c8 = i & 31;
                const bool ok = (key < nk) && ((sm_tmask[key] & tmask_blk) != 0u);
                uint4 uk = make_uint4(0u, 0u, 0u, 0u), uv = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    const int64_t row = (int64_t) sm_tok[key] * Hkv + hk;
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
        }
        __syncthreads();

        {
            float sv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) sv[i] = 0.f;
            const half * kr = ks + (w4 * 8 + j) * kKS;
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
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sv[i] += __shfl_xor_sync(0xffffffffu, sv[i], 4);
                sv[i] += __shfl_xor_sync(0xffffffffu, sv[i], 8);
            }
            if (qp == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int h_loc = (i & 2) ? crow1 : crow0;
                    const int hh = hg * 8 + h_loc;
                    const int kk = w4 * 8 + (i & 4) + (lane & 2) + (i & 1);
                    ss[hh][kk] = sv[i];
                }
            }
            __syncthreads();
        }

        // Unified 16-row online softmax (G=16: 1 row x 16 heads; G=8: 2 rows x 8 heads)
        {
            const int sh_h = tid >> 4, sl_k = tid & 15;
            const int ka = sl_k, kb_i = sl_k + 16;
            const int row_s = (G == 16) ? t0 : ((sh_h < 8) ? t0 : t1_c);
            const bool row_ok = (G == 16) ? true : ((sh_h < 8) ? true : has_t1);
            const int g_s = (G == 16) ? sh_h : (sh_h & 7);
            const uint32_t th_need = (1u << row_s) | (1u << (16 + g_s));
            const bool oka = row_ok && (ka < nk) && ((sm_tmask[ka] & th_need) == th_need);
            const bool okb = row_ok && (kb_i < nk) && ((sm_tmask[kb_i] & th_need) == th_need);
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
        }
        __syncthreads();

        // Unified 16-row P * V WMMA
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

    if (G == 16 || hg == 0 || has_t1) {
        const int row_o = (G == 16) ? t0 : (hg ? t1 : t0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int hh = hg * 8 + ((i & 2) ? crow1 : crow0);
            const int g_o = (G == 16) ? hh : (hh & 7);
            const int64_t slot_th = ((int64_t) slot_z * T + row_o) * H + hk * G + g_o;
            float * po = sc.part_o + slot_th * kD;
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
        }
    }
}

template <int E>
void launch_bnkv_sparse(const float * q, const BnkvLayerBuf & lb, const float * gate, const int32_t * sel,
                        const int32_t * n_sel, float * out, int T, int H, int Hkv, int ratio, int top_blocks,
                        bool has_tail, const int * pos0_dev, int pos0_val, float scale, const BnkvScratch & sc,
                        cudaStream_t s, BnkvBias bias, ActQ8 * q_out, int q_row0) {
    const float tau = bnkv_tau();
    const int G = H / Hkv;
    const int max_sel_keys = top_blocks * ratio + (has_tail ? ratio : 0);
    const bool fast_collect = (max_sel_keys <= kBnkvSparseScoreCap);
    auto run_g = [&](auto g_blk_c, auto h_split_c) {
        constexpr int GB = decltype(g_blk_c)::value;
        constexpr int HS = decltype(h_split_c)::value;
        static const int sp_ns_env = [] {
            const char * e = std::getenv("BNK_BNKV_SP_SPLITS");
            return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const int sp_rs_env = [] {
            const char * e = std::getenv("BNK_BNKV_SP_RSPLITS");
            return (e && e[0]) ? std::atoi(e) : 0;
        }();
        const int nsplit = sp_ns_env > 0 ? std::min(kBnkvSplitsMax, sp_ns_env)
                                         : ((E == 8 && (G == 8 || G == 16)) ? 24 : kBnkvSparseSplits);
        static const bool prof_env = std::getenv("BNK_BNKV_SPARSE_PROFILE") && std::atoi(std::getenv("BNK_BNKV_SPARSE_PROFILE")) != 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool prof = prof_env && (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone);
        cudaEvent_t ev[8];
        if (prof) { for (int i = 0; i < 8; ++i) cudaEventCreate(&ev[i]); cudaEventRecord(ev[0], s); }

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
                q, lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, nsplit,
                fast_collect, bias);
            if (prof) cudaEventRecord(ev[1], s);
            bnkv_combine_coarse_k<E><<<dim3(H, T), 128, 0, s>>>(lb, sc, T, H, Hkv, 0, nsplit, bias.sink_zero);
            if (prof) cudaEventRecord(ev[2], s);
            if (fast_collect) {
                const int gx_c = std::max(1, (max_sel_keys + 255) / 256);
                bnkv_sparse_collect_fast_k<kG><<<dim3(gx_c, Hkv, T), 256, 0, s>>>(
                    lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, tau);
                if (prof) cudaEventRecord(ev[3], s);
                bnkv_fetch_misses_k<E><<<dim3(80, Hkv), 256, 0, s>>>(lb, sc, Hkv);
            } else {
                bnkv_sparse_collect_k<E, GB><<<dim3(64, Hkv, T), 32 * GB, 0, s>>>(
                    lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, tau);
                if (prof) cudaEventRecord(ev[3], s);
                bnkv_fetch_misses_k<E><<<dim3(80, Hkv), 256, 0, s>>>(lb, sc, Hkv);
            }
            if (prof) cudaEventRecord(ev[4], s);
            const int gx_ref = (kG == 8) ? ((T + 1) / 2) : T;
            const int n_rs = sp_rs_env > 0 ? std::min(32, sp_rs_env)
                                           : ((kG == 8) ? ((Hkv == 1) ? 16 : 8) : ((Hkv == 1) ? 16 : 8));
            bnkv_sparse_refine_tc256_k<kG><<<dim3(gx_ref, Hkv, 2 * n_rs), 256, 0, s>>>(
                q, lb, sc, T, H, Hkv, scale, bias, n_rs);
            if (prof) cudaEventRecord(ev[5], s);
            if (q_out)
                bnkv_refine_final_k<E, true><<<dim3(H, T), 128, 0, s>>>(lb, sc, gate, out, T, H, Hkv, *q_out, q_row0,
                                                                        bias.interleaved_gate, bias.ldg, n_rs);
            else
                bnkv_refine_final_k<E, false><<<dim3(H, T), 128, 0, s>>>(lb, sc, gate, out, T, H, Hkv, ActQ8{}, 0,
                                                                         bias.interleaved_gate, bias.ldg, n_rs);
            if (prof) {
                cudaEventRecord(ev[6], s);
                cudaEventSynchronize(ev[6]);
                float tm[6];
                for (int i = 0; i < 6; ++i) cudaEventElapsedTime(&tm[i], ev[i], ev[i + 1]);
                int32_t href = 0, hmiss = 0;
                cudaMemcpy(&href, sc.ref_cnt, 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&hmiss, sc.miss_cnt, 4, cudaMemcpyDeviceToHost);
                printf("  [bnkv_sp T=%d G=%d us] p1=%.1f comb=%.1f coll=%.1f fetch=%.1f ref=%.1f fin+wb=%.1f | tot=%.1f (ref=%d miss=%d)\n",
                       T, kG, tm[0]*1e3f, tm[1]*1e3f, tm[2]*1e3f, tm[3]*1e3f, tm[4]*1e3f, tm[5]*1e3f,
                       (tm[0]+tm[1]+tm[2]+tm[3]+tm[4]+tm[5])*1e3f, href, hmiss);
                for (int i = 0; i < 8; ++i) cudaEventDestroy(ev[i]);
            }
        } else {
            bnkv_sparse_prep_k<E><<<dim3(H, T), 32, 0, s>>>(q, lb, sc, T, H, Hkv, scale, bias);
            bnkv_sparse_pass1_k<E, GB, HS><<<dim3(T, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale);
            bnkv_combine_coarse_k<E><<<dim3(H, T), 128, 0, s>>>(lb, sc, T, H, Hkv, 0, nsplit, bias.sink_zero);
            bnkv_sparse_collect_k<E, GB><<<dim3(64, Hkv, T), 32 * GB, 0, s>>>(
                lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, tau);
            bnkv_fetch_misses_k<E><<<dim3(80, Hkv), 256, 0, s>>>(lb, sc, Hkv);
            bnkv_refine_split_k<E, GB, HS, true><<<dim3(T, Hkv * HS, kBnkvRefSplits), 32 * GB, 0, s>>>(
                q, lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, bias);
            if (q_out)
                bnkv_refine_final_k<E, true><<<dim3(H, T), 128, 0, s>>>(lb, sc, gate, out, T, H, Hkv, *q_out, q_row0,
                                                                        bias.interleaved_gate, bias.ldg, kBnkvRefSplits);
            else
                bnkv_refine_final_k<E, false><<<dim3(H, T), 128, 0, s>>>(lb, sc, gate, out, T, H, Hkv, ActQ8{}, 0,
                                                                         bias.interleaved_gate, bias.ldg, kBnkvRefSplits);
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
                        cudaStream_t s, BnkvBias bias, ActQ8 * q_out, int q_row0) {
    if (D == 128)
        launch_bnkv_sparse<4>(q, lb, gate, sel, n_sel, out, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val,
                              scale, sc, s, bias, q_out, q_row0);
    else if (D == 256)
        launch_bnkv_sparse<8>(q, lb, gate, sel, n_sel, out, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val,
                              scale, sc, s, bias, q_out, q_row0);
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
