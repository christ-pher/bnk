#include "kernels/bnkv.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "core/util.h"
#include "kernels/actq.cuh"
#include "kernels/bnkv.cuh"
#include "kernels/cutlass_opt.cuh"
#include "kernels/mma.cuh"

namespace bnk {

float bnkv_tau(int format) {
    static const float env_v = [] {
        const char * e = std::getenv("BNK_BNKV_TAU");
        if (!e || !e[0]) e = std::getenv("BNK_DREA_TAU");
        if (e && e[0]) {
            const float f = std::strtof(e, nullptr);
            if (f > 0.f && f < 1.f) return f;
        }
        return 0.f;
    }();
    if (env_v > 0.f) return env_v;
    return (format == BNKV_FMT_ULTRA_44 || format == BNKV_FMT_ULTRA_43) ? 3e-4f : 1e-3f;
}

int bnkv_zh_cold_sets() {
    static const int v = [] {
        const char * e = std::getenv("BNK_BNKV_ZH_SETS");
        if (!e || !e[0]) e = std::getenv("BNK_BNKV_S7_SETS");
        if (e && e[0]) {
            int n = std::atoi(e);
            if (n <= 0) return 0;
            int p = 1;
            while (p * 2 <= n && p * 2 <= kBnkvCacheColdSets) p *= 2;
            return p;
        }
        return 0;
    }();
    return v;
}

int bnkv_ultra_cold_sets() {
    static const int v = [] {
        const char * e = std::getenv("BNK_BNKV_ULTRA_SETS");
        if (e && e[0]) {
            int n = std::atoi(e);
            if (n <= 0) return kBnkvUltraColdSets;
            int p = 1;
            while (p * 2 <= n && p * 2 <= 32768) p *= 2;
            return p;
        }
        return kBnkvUltraColdSets;
    }();
    return v;
}

static size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

size_t bnkv_scratch_bytes(int max_W, int H, int Hkv, int D, int max_ctx, bool zero_host) {
    const int max_tiles = (max_ctx + kBnkvTile - 1) / kBnkvTile + 2;
    size_t sz = 0;
    const size_t WH = (size_t) max_W * H;
    const size_t Hkv_s = (size_t) Hkv;
    sz += align256(WH * D * sizeof(float));
    sz += align256(WH * sizeof(float));
    sz += align256((size_t) kBnkvSplitsMax * WH * D * sizeof(float));
    sz += align256((size_t) kBnkvSplitsMax * WH * 2 * sizeof(float));
    sz += align256(WH * 2 * sizeof(float));
    sz += align256(WH * D * sizeof(float));
    sz += align256(Hkv_s * sizeof(int32_t));   // miss_cnt (always 0 in zero_host)
    sz += align256(sizeof(uint32_t));          // step_ctr
    sz += align256(Hkv_s * 8192 * sizeof(float)); // sal_scratch (prefill salience scoring)
    if (!zero_host) {
        sz += align256((size_t) max_tiles * WH * sizeof(half));
        sz += align256(WH * kBnkvSparseScoreCap * sizeof(float));
        sz += align256(Hkv_s * max_tiles * sizeof(uint32_t));
        sz += align256(Hkv_s * max_tiles * sizeof(int32_t));
        sz += align256(Hkv_s * max_tiles * sizeof(uint32_t));
        sz += align256(Hkv_s * sizeof(int32_t));
        sz += align256(Hkv_s * kBnkvMaxRef * sizeof(int32_t));
        sz += align256(Hkv_s * kBnkvMaxRef * sizeof(uint32_t));
        sz += align256(Hkv_s * kBnkvMaxRef * D * sizeof(half));
        sz += align256(Hkv_s * kBnkvMaxRef * D * sizeof(half));
        sz += align256(Hkv_s * kBnkvMaxRef * D * sizeof(half));
        sz += align256(Hkv_s * kBnkvMaxRef * D * sizeof(half));
        sz += align256(Hkv_s * kBnkvDedupCap * sizeof(uint64_t));
        sz += align256(Hkv_s * kBnkvDedupCap * sizeof(uint64_t));
    }
    return sz;
}

void bnkv_scratch_bind(BnkvScratch & sc, void * base, int max_W, int H, int Hkv, int D, int max_ctx, bool zero_host) {
    sc = BnkvScratch{};
    const int max_tiles = (max_ctx + kBnkvTile - 1) / kBnkvTile + 2;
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
    sc.part_o = (float *) take((size_t) kBnkvSplitsMax * WH * D * sizeof(float));
    sc.part_ml = (float *) take((size_t) kBnkvSplitsMax * WH * 2 * sizeof(float));
    sc.global_ml = (float *) take(WH * 2 * sizeof(float));
    sc.out_coarse = (float *) take(WH * D * sizeof(float));
    sc.miss_cnt = (int32_t *) take(Hkv_s * sizeof(int32_t));
    sc.step_ctr = (uint32_t *) take(sizeof(uint32_t));
    sc.sal_scratch = (float *) take(Hkv_s * 8192 * sizeof(float));
    if (!zero_host) {
        sc.tile_max = (half *) take((size_t) max_tiles * WH * sizeof(half));
        sc.sp_scores = (float *) take(WH * kBnkvSparseScoreCap * sizeof(float));
        sc.tile_miss_mask = (uint32_t *) take(Hkv_s * max_tiles * sizeof(uint32_t));
        sc.active_tiles = (int32_t *) take(Hkv_s * max_tiles * sizeof(int32_t));
        sc.active_mask = (uint32_t *) take(Hkv_s * max_tiles * sizeof(uint32_t));
        sc.active_cnt = (int32_t *) take(Hkv_s * sizeof(int32_t));
        sc.miss_tok = (int32_t *) take(Hkv_s * kBnkvMaxRef * sizeof(int32_t));
        sc.miss_tmask = (uint32_t *) take(Hkv_s * kBnkvMaxRef * sizeof(uint32_t));
        sc.ref_ek = (half *) take(Hkv_s * kBnkvMaxRef * D * sizeof(half));
        sc.ref_ev = (half *) take(Hkv_s * kBnkvMaxRef * D * sizeof(half));
        sc.ref_qk = (half *) take(Hkv_s * kBnkvMaxRef * D * sizeof(half));
        sc.ref_qv = (half *) take(Hkv_s * kBnkvMaxRef * D * sizeof(half));
        sc.dedup_key = (uint64_t *) take(Hkv_s * kBnkvDedupCap * sizeof(uint64_t));
        sc.dedup_slot = (uint64_t *) take(Hkv_s * kBnkvDedupCap * sizeof(uint64_t));
    }
}

namespace {

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr int kBnkvSparseSplits = 16;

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
__device__ __forceinline__ void load_q4_deq_lane(const uint8_t * src, float sc_v, float (&v)[E], float my_lvl) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint32_t b = ((const uint16_t *) src)[lane];
        v[0] = __shfl_sync(0xffffffffu, my_lvl, b & 0xfu) * sc_v;
        v[1] = __shfl_sync(0xffffffffu, my_lvl, (b >> 4) & 0xfu) * sc_v;
        v[2] = __shfl_sync(0xffffffffu, my_lvl, (b >> 8) & 0xfu) * sc_v;
        v[3] = __shfl_sync(0xffffffffu, my_lvl, (b >> 12) & 0xfu) * sc_v;
    } else {
        const uint32_t b = ((const uint32_t *) src)[lane];
        v[0] = __shfl_sync(0xffffffffu, my_lvl, b & 0xfu) * sc_v;
        v[1] = __shfl_sync(0xffffffffu, my_lvl, (b >> 4) & 0xfu) * sc_v;
        v[2] = __shfl_sync(0xffffffffu, my_lvl, (b >> 8) & 0xfu) * sc_v;
        v[3] = __shfl_sync(0xffffffffu, my_lvl, (b >> 12) & 0xfu) * sc_v;
        v[4] = __shfl_sync(0xffffffffu, my_lvl, (b >> 16) & 0xfu) * sc_v;
        v[5] = __shfl_sync(0xffffffffu, my_lvl, (b >> 20) & 0xfu) * sc_v;
        v[6] = __shfl_sync(0xffffffffu, my_lvl, (b >> 24) & 0xfu) * sc_v;
        v[7] = __shfl_sync(0xffffffffu, my_lvl, (b >> 28) & 0xfu) * sc_v;
    }
}

// High-word Fibonacci XOR-folded 4-way cache hash:
//   [0 .. 16)       -> exact rotated sinks (never evicted)
//   [16 .. 80)      -> exact rotated 64-token local ring (never evicted by miss inserts)
//   [80 .. cap)     -> cache_cold_sets x 4-way set-associative exact rotated cache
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

__device__ __forceinline__ int32_t bnkv_cache_probe(const BnkvLayerBuf & lb, int hk, int tok) {
    if (!lb.cache_tag) return -1;
    const int64_t tbase = (int64_t) hk * lb.cache_cap;
    if (tok < kBnkvSinks) {
        return (lb.cache_tag[tbase + tok] == tok) ? tok : -1;
    }
    const int lslot = bnkv_local_slot(tok);
    if (lb.cache_tag[tbase + lslot] == tok) return lslot;
    if (lb.cache_cold_sets <= 0) return -1;
    const int s0 = bnkv_cache_set_base(lb, tok);
    const int4 tags = *(const int4 *) &lb.cache_tag[tbase + s0];
    if (tags.x == tok) return s0;
    if (tags.y == tok) return s0 + 1;
    if (tags.z == tok) return s0 + 2;
    if (tags.w == tok) return s0 + 3;
    return -1;
}

template <int E>
__device__ __forceinline__ void bnkv_cache_insert_warp(const BnkvLayerBuf & lb, int Hkv, int hk, int tok,
                                                       const float (&ek)[E], const float (&ev)[E],
                                                       const float (&rk)[E], const float (&rv)[E], uint32_t stamp) {
    constexpr int D = 32 * E;
    if (!lb.cache_k || !lb.cache_v || !lb.cache_tag || !lb.cache_stamp) return;
    if (lb.is_ultra() && (!lb.cache_rk || !lb.cache_rv || !lb.cache_rk_sc || !lb.cache_rv_sc)) return;
    const int lane = threadIdx.x & 31;
    const int64_t tbase = (int64_t) hk * lb.cache_cap;
    int32_t won_slot = -1;
    if (lane == 0) {
        if (tok < kBnkvSinks) {
            if (lb.cache_tag[tbase + tok] != tok &&
                atomicExch(&lb.cache_stamp[tbase + tok], stamp) != stamp) {
                won_slot = tok;
            }
        } else {
            const int s0 = bnkv_cache_set_base(lb, tok);
            const int64_t idx0 = tbase + s0;
            const int4 tags = *(const int4 *) &lb.cache_tag[idx0];
            if (tags.x != tok && tags.y != tok && tags.z != tok && tags.w != tok) {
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
                    for (int attempt = 0; attempt < 4; ++attempt) {
                        int best = -1;
                        uint32_t best_st = stamp;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int cand = (base_w + k) & 3;
                            const uint32_t cur_st = (attempt == 0) ? st_arr[cand] : lb.cache_stamp[idx0 + cand];
                            if (cur_st < best_st) {
                                best_st = cur_st;
                                best = cand;
                            }
                        }
                        if (best < 0) break;
                        if (atomicCAS(&lb.cache_stamp[idx0 + best], best_st, stamp) == best_st) {
                            won_slot = s0 + best;
                            break;
                        }
                    }
                }
            }
        }
    }
    won_slot = __shfl_sync(0xffffffffu, won_slot, 0);
    if (won_slot >= 0) {
        if (lb.is_ultra() && won_slot >= kBnkvCacheBase) {
            const int64_t cold_row = (int64_t) (won_slot - kBnkvCacheBase) * Hkv + hk;
            bnkv_store_q8res_warp<E>(rk, lb.cache_rk + cold_row * D, lb.cache_rk_sc + cold_row);
            bnkv_store_q8res_warp<E>(rv, lb.cache_rv + cold_row * D, lb.cache_rv_sc + cold_row);
        } else {
            const int64_t kv_row = (int64_t) won_slot * Hkv + hk;
            store_f16_lane<E>(lb.cache_k + kv_row * D, ek);
            store_f16_lane<E>(lb.cache_v + kv_row * D, ev);
        }
        __syncwarp();
        if (lane == 0) lb.cache_tag[tbase + won_slot] = tok;
    }
}

// Lock-free 64-bit atomicCAS window-union miss deduplicator: records each unique cold miss ONCE across all T rows!
__device__ __forceinline__ void bnkv_dedup_miss(const BnkvScratch & sc, int hk, int32_t tok, uint32_t mask_val,
                                                uint32_t stamp) {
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
            if (slot < kBnkvMaxRef) atomicOr(&sc.miss_tmask[(int64_t) hk * kBnkvMaxRef + slot], mask_val);
            return;
        }
        if ((uint32_t) (cur >> 32) != stamp) {
            const uint64_t old = (uint64_t) atomicCAS((unsigned long long *) &dkey[h],
                                                      (unsigned long long) cur, (unsigned long long) want);
            if (old == cur) {
                const int slot = atomicAdd(&sc.miss_cnt[hk], 1);
                if (slot < kBnkvMaxRef) {
                    const int64_t off = (int64_t) hk * kBnkvMaxRef + slot;
                    sc.miss_tok[off] = tok;
                    sc.miss_tmask[off] = mask_val;
                }
                __threadfence();
                *(volatile uint64_t *) &dslot[h] =
                    ((uint64_t) stamp << 32) | (uint32_t) (slot < kBnkvMaxRef ? slot : kBnkvMaxRef);
                return;
            }
            if (old == want) {
                uint64_t sv;
                do { sv = *(volatile uint64_t *) &dslot[h]; } while ((uint32_t) (sv >> 32) != stamp);
                const int slot = (int) (uint32_t) sv;
                if (slot < kBnkvMaxRef) atomicOr(&sc.miss_tmask[(int64_t) hk * kBnkvMaxRef + slot], mask_val);
                return;
            }
        }
        h = (h + 1u) & (kBnkvDedupCap - 1u);
    }
    const int slot = atomicAdd(&sc.miss_cnt[hk], 1);
    if (slot < kBnkvMaxRef) {
        const int64_t off = (int64_t) hk * kBnkvMaxRef + slot;
        sc.miss_tok[off] = tok;
        sc.miss_tmask[off] = mask_val;
    }
}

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

template <int E, bool Q_OUT>
__device__ __forceinline__ void bnkv_write_out_warp(const float (&O_wht)[E], const float (&muv)[E],
                                                    const float * bw_v_hk, float M, float L,
                                                    bool sink_zero, const float * gate, float * out, int t, int h,
                                                    int H, ActQ8 act, int q_row0, bool interleaved_gate, int64_t ldg) {
    constexpr int D = 32 * E;
    const int lane = threadIdx.x & 31;
    const int64_t th = (int64_t) t * H + h;
    float o_real[E];
#pragma unroll
    for (int i = 0; i < E; ++i) o_real[i] = O_wht[i];
    bnkv_rht_inv<E>(o_real);
    if (bw_v_hk) {
        float bv[E];
        load_f32_lane<E>(bw_v_hk, bv);
#pragma unroll
        for (int i = 0; i < E; ++i) o_real[i] *= __frcp_rn(bv[i]);
    }
    const float L_keys = sink_zero ? fmaxf(L - __expf(-M), 0.f) : L;
    const float inv = (L > 0.f) ? (1.f / L) : 0.f;
    float res[E];
    if (gate) {
        float gv[E];
        const int64_t g_off = interleaved_gate ? ((th * 2 + 1) * D)
                                               : (ldg ? ((int64_t) t * ldg + (int64_t) h * D) : (th * D));
        load_f32_lane<E>(gate + g_off, gv);
#pragma unroll
        for (int i = 0; i < E; ++i) res[i] = (o_real[i] + L_keys * muv[i]) * inv * bnkv_sigmoid(gv[i]);
    } else {
#pragma unroll
        for (int i = 0; i < E; ++i) res[i] = (o_real[i] + L_keys * muv[i]) * inv;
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

__global__ void bnkv_fill_ones_k(float * p, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 1.f;
}

// ------------------------------------------------------------------------------------------------ Reset / Mean / Store
__global__ void bnkv_reset_tags_k(int32_t * tags, uint32_t * stamps, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        tags[i] = -1;
        stamps[i] = 0u;
    }
}

__global__ void bnkv_invalidate_tags_from_k(int32_t * tags, int n, int from_pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && tags[i] >= from_pos) tags[i] = -1;
}

template <int E>
__global__ void bnkv_freeze_mean_k(BnkvLayerBuf lb, int Hkv, int beg, int end) {
    constexpr int D = 32 * E;
    constexpr int kResQhBytes = (5 * D) / 32;
    const int hk = blockIdx.x % Hkv;
    const bool is_v = blockIdx.x >= Hkv;
    float * dst = (is_v ? lb.mu_v : lb.mu_k) + (int64_t) hk * D;
    const float my_lvl4 = bnkv_lm4_init_lane();
    const float my_lvl3 = bnkv_lm3_init_lane();
    const bool is_v3 = is_v && lb.is_v3();
    const int base_stride = is_v3 ? ((3 * D) / 8) : (D / 2);
    float acc[E];
#pragma unroll
    for (int i = 0; i < E; ++i) acc[i] = 0.f;
    for (int p = beg; p < end; ++p) {
        const int64_t row = (int64_t) p * Hkv + hk;
        float v[E];
        if (!lb.is_ultra()) {
            load_f16_lane<E>((is_v ? lb.host_v : lb.host_k) + row * D, v);
        } else {
            float r[E];
            const float sc_b = __half2float((is_v ? lb.v_sc : lb.k_sc)[row]);
            if (is_v3) bnkv_load_q3_deq_lane<E>(lb.v_q4 + row * base_stride, sc_b, v, my_lvl3);
            else load_q4_deq_lane<E>((is_v ? lb.v_q4 : lb.k_q4) + row * base_stride, sc_b, v, my_lvl4);
            const float sc_r = __half2float((is_v ? lb.host_rv_sc : lb.host_rk_sc)[row]);
            load_e8dso_deq_lane<E, 1, 4>((is_v ? lb.host_rv_q4 : lb.host_rk_q4) + row * (D / 2),
                                         (is_v ? lb.host_rv_qh : lb.host_rk_qh) + row * kResQhBytes, sc_r, r);
#pragma unroll
            for (int i = 0; i < E; ++i) v[i] += r[i];
            bnkv_rht_inv<E>(v);
        }
#pragma unroll
        for (int i = 0; i < E; ++i) acc[i] += v[i];
    }
    const float inv = (end > beg) ? (1.f / (float) (end - beg)) : 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) acc[i] *= inv;
    store_f32_lane<E>(dst, acc);
}

// Exact FP32 chunk-0 online calibration (mean + RoPE-safe Cauchy-Schwarz DiagBW) BEFORE bnkv_store_kv.
// Dimensions d < n_rot (RoPE-rotated channels) keep bw_k = 1.0 to avoid chunk-0 RoPE phase overfitting.
template <int E>
__global__ void bnkv_freeze_from_f32_k(const float * __restrict__ q, const float * __restrict__ k,
                                       const float * __restrict__ v, BnkvLayerBuf lb, int H, int Hkv,
                                       int beg, int end, int64_t ldq, int64_t ldk, int64_t ldv, int n_rot) {
    constexpr int D = 32 * E;
    const int hk = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int G = H / Hkv;
    const int n = end - beg;
    if (n <= 0) return;
    const float inv_n = 1.f / (float) n;
    const float inv_ng = 1.f / (float) (n * G);

    float mk[E], mv[E], qss[E];
#pragma unroll
    for (int i = 0; i < E; ++i) { mk[i] = 0.f; mv[i] = 0.f; qss[i] = 0.f; }
    for (int p = beg; p < end; ++p) {
        float kv[E], vv[E];
        load_f32_lane<E>(k + (int64_t) p * ldk + (int64_t) hk * D, kv);
        load_f32_lane<E>(v + (int64_t) p * ldv + (int64_t) hk * D, vv);
#pragma unroll
        for (int i = 0; i < E; ++i) { mk[i] += kv[i]; mv[i] += vv[i]; }
        if (q) {
            for (int g = 0; g < G; ++g) {
                float qv[E];
                load_f32_lane<E>(q + (int64_t) p * ldq + (int64_t) (hk * G + g) * D, qv);
#pragma unroll
                for (int i = 0; i < E; ++i) qss[i] = fmaf(qv[i], qv[i], qss[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < E; ++i) { mk[i] *= inv_n; mv[i] *= inv_n; }
    store_f32_lane<E>(lb.mu_k + (int64_t) hk * D, mk);
    store_f32_lane<E>(lb.mu_v + (int64_t) hk * D, mv);

    if (lb.bw_k || lb.bw_v) {
        float vk[E], vv_var[E];
#pragma unroll
        for (int i = 0; i < E; ++i) { vk[i] = 0.f; vv_var[i] = 0.f; }
        for (int p = beg; p < end; ++p) {
            float kv[E], vv[E];
            load_f32_lane<E>(k + (int64_t) p * ldk + (int64_t) hk * D, kv);
            load_f32_lane<E>(v + (int64_t) p * ldv + (int64_t) hk * D, vv);
#pragma unroll
            for (int i = 0; i < E; ++i) {
                const float dk = kv[i] - mk[i];
                const float dv = vv[i] - mv[i];
                vk[i] = fmaf(dk, dk, vk[i]);
                vv_var[i] = fmaf(dv, dv, vv_var[i]);
            }
        }
        float bwk[E], bwv[E];
        float logk = 0.f, logv = 0.f;
        const int nope_dims = max(1, D - max(0, min(D, n_rot)));
#pragma unroll
        for (int i = 0; i < E; ++i) {
            const int d = lane * E + i;
            const bool is_rope = (d < n_rot);
            const float sig_k = sqrtf(vk[i] * inv_n) + 1e-4f;
            const float sig_v = sqrtf(vv_var[i] * inv_n) + 1e-4f;
            const float sig_q = q ? (sqrtf(qss[i] * inv_ng) + 1e-4f) : 1.f;
            bwk[i] = is_rope ? 1.f : sqrtf(sig_q / sig_k);
            bwv[i] = rsqrtf(sig_v);
            if (!is_rope) logk += logf(bwk[i]);
            logv += logf(bwv[i]);
        }
        const float gk = expf(bnkv_wsum(logk) / (float) nope_dims);
        const float gv = expf(bnkv_wsum(logv) / (float) D);
        const float igk = (gk > 1e-12f) ? (1.f / gk) : 1.f;
        const float igv = (gv > 1e-12f) ? (1.f / gv) : 1.f;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            const int d = lane * E + i;
            bwk[i] = (d < n_rot) ? 1.f : fminf(fmaxf(bwk[i] * igk, 0.5f), 2.0f);
            bwv[i] = fminf(fmaxf(bwv[i] * igv, 0.5f), 2.0f);
        }
        if (lb.bw_k) store_f32_lane<E>(lb.bw_k + (int64_t) hk * D, bwk);
        if (lb.bw_v) store_f32_lane<E>(lb.bw_v + (int64_t) hk * D, bwv);
    }
}

template <int E, int FMT>
__global__ void bnkv_freeze_mean_e8_k(BnkvLayerBuf lb, int Hkv, int beg, int end) {
    constexpr int D = 32 * E;
    constexpr int kKMode = (FMT == BNKV_FMT_E8_64) ? 64 : 45;
    constexpr int kVMode = (FMT == BNKV_FMT_E8_64) ? 64 : 324;
    const int hk = blockIdx.x % Hkv;
    const bool is_v = blockIdx.x >= Hkv;
    const uint8_t * q4 = is_v ? lb.v_q4 : lb.k_q4;
    const uint8_t * qh = is_v ? lb.v_qh : lb.k_qh;
    const half * sc = is_v ? lb.v_sc : lb.k_sc;
    float * dst = (is_v ? lb.mu_v : lb.mu_k) + (int64_t) hk * D;
    float acc[E];
#pragma unroll
    for (int i = 0; i < E; ++i) acc[i] = 0.f;
    for (int p = beg; p < end; ++p) {
        const int64_t row = (int64_t) p * Hkv + hk;
        float v[E];
        if (is_v) bnkv_e8_load_mode<E, kVMode>(q4 + row * (D / 2), qh + row * bnkv_e8_mode_qh_bytes(kVMode, D), __half2float(sc[row]), v);
        else bnkv_e8_load_mode<E, kKMode>(q4 + row * (D / 2), qh + row * bnkv_e8_mode_qh_bytes(kKMode, D), __half2float(sc[row]), v);
        bnkv_rht_inv<E>(v);
#pragma unroll
        for (int i = 0; i < E; ++i) acc[i] += v[i];
    }
    const float inv = (end > beg) ? (1.f / (float) (end - beg)) : 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) acc[i] *= inv;
    store_f32_lane<E>(dst, acc);
}

template <int E, int FMT>
__global__ void bnkv_repack_e8_k(BnkvLayerBuf lb, int Hkv, int n_tok) {
    constexpr int D = 32 * E;
    constexpr int kKMode = (FMT == BNKV_FMT_E8_64) ? 64 : 45;
    constexpr int kVMode = (FMT == BNKV_FMT_E8_64) ? 64 : 324;
    const int pos = blockIdx.x;
    if (pos >= n_tok) return;
    const int hk = blockIdx.y % Hkv;
    const bool is_v = blockIdx.y >= Hkv;
    const int64_t row = (int64_t) pos * Hkv + hk;
    const int cslot = bnkv_cache_probe(lb, hk, pos);

    float x[E], mu[E];
    if (cslot >= 0 && lb.cache_k && lb.cache_v) {
        const int64_t kv_row = (int64_t) cslot * Hkv + hk;
        load_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + kv_row * D, x);
    } else {
        const uint8_t * q4 = is_v ? lb.v_q4 : lb.k_q4;
        const uint8_t * qh = is_v ? lb.v_qh : lb.k_qh;
        const half * sc = is_v ? lb.v_sc : lb.k_sc;
        if (is_v) bnkv_e8_load_mode<E, kVMode>(q4 + row * (D / 2), qh + row * bnkv_e8_mode_qh_bytes(kVMode, D), __half2float(sc[row]), x);
        else bnkv_e8_load_mode<E, kKMode>(q4 + row * (D / 2), qh + row * bnkv_e8_mode_qh_bytes(kKMode, D), __half2float(sc[row]), x);
    }
    bnkv_rht_inv<E>(x);
    load_f32_lane<E>((is_v ? lb.mu_v : lb.mu_k) + (int64_t) hk * D, mu);
#pragma unroll
    for (int i = 0; i < E; ++i) x[i] -= mu[i];
    const float * bwp = is_v ? lb.bw_v : lb.bw_k;
    if (bwp) {
        float bw[E];
        load_f32_lane<E>(bwp + (int64_t) hk * D, bw);
#pragma unroll
        for (int i = 0; i < E; ++i) x[i] *= bw[i];
    }
    bnkv_rht_fwd<E>(x);
    if (is_v)
        bnkv_e8_pack_mode<E, kVMode>(x, lb.v_q4 + row * (D / 2), lb.v_qh + row * bnkv_e8_mode_qh_bytes(kVMode, D), lb.v_sc + row);
    else
        bnkv_e8_pack_mode<E, kKMode>(x, lb.k_q4 + row * (D / 2), lb.k_qh + row * bnkv_e8_mode_qh_bytes(kKMode, D), lb.k_sc + row);
    if (cslot >= 0 && lb.cache_k && lb.cache_v) {
        const int64_t kv_row = (int64_t) cslot * Hkv + hk;
        store_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + kv_row * D, x);
    }
}

template <int E>
__global__ void bnkv_copy_f32_to_f16_k(const float * __restrict__ src_k, const float * __restrict__ src_v,
                                       half * __restrict__ dst_k, half * __restrict__ dst_v,
                                       int n_tok, int Hkv, int64_t ldk, int64_t ldv) {
    constexpr int D = 32 * E;
    const int i = blockIdx.x;
    if (i >= n_tok) return;
    const int hk = blockIdx.y % Hkv;
    const bool is_v = blockIdx.y >= Hkv;
    const int64_t src_off = (int64_t) i * (is_v ? ldv : ldk) + (int64_t) hk * D;
    const int64_t dst_off = ((int64_t) i * Hkv + hk) * D;
    float x[E];
    load_f32_lane<E>((is_v ? src_v : src_k) + src_off, x);
    store_f16_lane<E>((is_v ? dst_v : dst_k) + dst_off, x);
}

// Deferred 64-step local-ring eviction -> 4-way Pure-VRAM Exact Salience Pool (strictly sequential per KV head, 0 races!)
template <int E>
__global__ void bnkv_promote_local_s7_k(BnkvLayerBuf lb, int T, int Hkv, const int * __restrict__ pos0_dev, int pos0_val) {
    constexpr int D = 32 * E;
    if (!lb.cache_k || !lb.cache_v || !lb.cache_tag || !lb.cache_stamp || lb.cache_cold_sets <= 0) return;
    const int hk = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int64_t tbase = (int64_t) hk * lb.cache_cap;
    const uint32_t kMinSal = 0x3b03126fu;  // 0.002f

    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        if (pos < kBnkvSinks + kBnkvLocal) continue;
        const int lslot = bnkv_local_slot(pos);
        int32_t victim = -1;
        int32_t old_pos = -1;
        uint32_t old_sal = 0u;
        if (lane == 0) {
            old_pos = lb.cache_tag[tbase + lslot];
            old_sal = lb.cache_stamp[tbase + lslot];
            if (old_pos >= kBnkvSinks && old_pos < pos && old_sal >= kMinSal) {
                const int s0 = bnkv_cache_set_base(lb, old_pos);
                int best_w = -1;
                uint32_t min_s = 0xffffffffu;
#pragma unroll
                for (int w = 0; w < kBnkvCacheWays; ++w) {
                    const int32_t tg = lb.cache_tag[tbase + s0 + w];
                    if (tg == old_pos) {
                        if (old_sal > lb.cache_stamp[tbase + s0 + w]) lb.cache_stamp[tbase + s0 + w] = old_sal;
                        best_w = -2;
                        break;
                    }
                    if (tg < 0) { best_w = w; min_s = 0u; break; }
                    const uint32_t st = lb.cache_stamp[tbase + s0 + w];
                    if (st < min_s) { min_s = st; best_w = w; }
                }
                if (best_w >= 0 && (min_s == 0u || old_sal > min_s)) victim = s0 + best_w;
            }
        }
        victim = __shfl_sync(0xffffffffu, victim, 0);
        if (victim >= 0) {
            const int64_t src_row = (int64_t) lslot * Hkv + hk;
            const int64_t dst_row = (int64_t) victim * Hkv + hk;
            float tk[E], tv[E];
            load_f16_lane<E>(lb.cache_k + src_row * D, tk);
            load_f16_lane<E>(lb.cache_v + src_row * D, tv);
            store_f16_lane<E>(lb.cache_k + dst_row * D, tk);
            store_f16_lane<E>(lb.cache_v + dst_row * D, tv);
            if (lane == 0) {
                lb.cache_tag[tbase + victim] = old_pos;
                lb.cache_stamp[tbase + victim] = old_sal;
            }
        }
    }
}

// Step 1 of Causal Prefill Salience Pinning: score M strided chunk queries causally against 16 sinks + current chunk keys,
// accumulating LONG-RANGE (distance >= kBnkvLocal = 64) attention mass into sal_scratch[hk * N + k].
template <int E>
__global__ void bnkv_prefill_salience_score_k(const float * __restrict__ q, const float * __restrict__ k,
                                              BnkvLayerBuf lb, int N, int H, int Hkv, int pos0, int M,
                                              float scale, bool sink_zero, float * __restrict__ sal_scratch,
                                              int64_t ldq, int64_t ldk) {
    constexpr int D = 32 * E;
    constexpr int kW = 4;
    __shared__ float sm_m[kW];
    __shared__ float sm_l[kW];
    __shared__ float sm_sinks[kBnkvSinks];

    const int m_idx = blockIdx.x;
    const int h = blockIdx.y;
    const int G = H / Hkv;
    const int hk = h / G;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int span = max(1, N - kBnkvLocal);
    const int t_q = min(N - 1, kBnkvLocal + ((m_idx + 1) * span) / M - 1);
    const int lr_end = t_q - kBnkvLocal;
    if (lr_end < 0) return;

    float qv[E];
    load_f32_lane<E>(q + (int64_t) t_q * ldq + (int64_t) h * D, qv);

    float m_loc = sink_zero ? 0.f : -FLT_MAX;
    if (pos0 > 0 && lb.cache_k) {
        float muk[E], qrot[E];
        load_f32_lane<E>(lb.mu_k + (int64_t) hk * D, muk);
        float qmu = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) { qmu += qv[i] * muk[i]; qrot[i] = qv[i]; }
        qmu = bnkv_wsum(qmu) * scale;
        if (lb.bw_k) {
            float bk[E];
            load_f32_lane<E>(lb.bw_k + (int64_t) hk * D, bk);
#pragma unroll
            for (int i = 0; i < E; ++i) qrot[i] *= __frcp_rn(bk[i]);
        }
        bnkv_rht_fwd<E>(qrot);
        const int n_sinks = min(kBnkvSinks, pos0);
        for (int sk = w; sk < n_sinks; sk += kW) {
            float ek[E];
            const int64_t kv_row = (int64_t) sk * Hkv + hk;
            load_f16_lane<E>(lb.cache_k + kv_row * D, ek);
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < E; ++i) dot += qrot[i] * ek[i];
            const float s = bnkv_wsum(dot) * scale + qmu;
            if (lane == 0) sm_sinks[sk] = s;
            m_loc = fmaxf(m_loc, s);
        }
    }

    for (int ki = w; ki <= t_q; ki += kW) {
        float kv[E];
        load_f32_lane<E>(k + (int64_t) ki * ldk + (int64_t) hk * D, kv);
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) dot += qv[i] * kv[i];
        const float s = bnkv_wsum(dot) * scale;
        m_loc = fmaxf(m_loc, s);
    }
    if (lane == 0) sm_m[w] = m_loc;
    __syncthreads();
    const float M_max = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));

    float l_loc = (w == 0 && sink_zero) ? __expf(-M_max) : 0.f;
    if (pos0 > 0 && lb.cache_k) {
        const int n_sinks = min(kBnkvSinks, pos0);
        for (int sk = w; sk < n_sinks; sk += kW) l_loc += __expf(sm_sinks[sk] - M_max);
    }
    for (int ki = w; ki <= t_q; ki += kW) {
        float kv[E];
        load_f32_lane<E>(k + (int64_t) ki * ldk + (int64_t) hk * D, kv);
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) dot += qv[i] * kv[i];
        const float s = bnkv_wsum(dot) * scale;
        l_loc += __expf(s - M_max);
    }
    if (lane == 0) sm_l[w] = l_loc;
    __syncthreads();
    const float inv_L = 1.f / (sm_l[0] + sm_l[1] + sm_l[2] + sm_l[3] + 1e-12f);

    // Accumulate ONLY long-range (distance >= 64) attention mass across all G query heads and M sampled queries!
    const float thresh_s = M_max + logf(1e-4f / inv_L + 1e-12f);
    float * dst_f = sal_scratch + (int64_t) hk * N;
    for (int ki = w; ki <= lr_end; ki += kW) {
        float kv[E];
        load_f32_lane<E>(k + (int64_t) ki * ldk + (int64_t) hk * D, kv);
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) dot += qv[i] * kv[i];
        const float s = bnkv_wsum(dot) * scale;
        if (lane == 0 && s > thresh_s) {
            const float p = __expf(s - M_max) * inv_L;
            if (p >= 1e-4f) atomicAdd(&dst_f[ki], p);
        }
    }
}

// Step 2 of Causal Prefill Salience Pinning: 1 warp per (set, hk), deterministic zero-atomic exact-pool insert!
template <int E>
__global__ void bnkv_prefill_salience_insert_k(const float * __restrict__ k, const float * __restrict__ v,
                                               BnkvLayerBuf lb, int N, int Hkv, int pos0, int M, int G,
                                               const float * __restrict__ sal_scratch, int64_t ldk, int64_t ldv) {
    constexpr int D = 32 * E;
    const int set = blockIdx.x;
    const int hk = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (lb.cache_cold_sets <= 0 || !lb.cache_k || !lb.cache_v || !lb.cache_tag || !lb.cache_stamp) return;

    const uint32_t kbits = 31u - (uint32_t) __clz((unsigned int) lb.cache_cold_sets);
    const int s0 = kBnkvCacheBase + (set << 2);
    const int64_t tbase = (int64_t) hk * lb.cache_cap;
    const int beg_tok = max(kBnkvSinks, pos0);
    const int end_tok = pos0 + max(0, N - kBnkvLocal);
    if (beg_tok >= end_tok) return;

    const uint32_t hi_min = (uint32_t) beg_tok >> (kbits + 2u);
    const uint32_t hi_max = (uint32_t) (end_tok - 1) >> (kbits + 2u);
    const float * sal_f = sal_scratch + (int64_t) hk * N;
    const float span = (float) max(1, N - kBnkvLocal);

    float muk[E], muv[E], bwk[E], bwv[E];
    bool loaded_params = false;

    for (uint32_t hi = hi_min; hi <= hi_max; ++hi) {
        const uint32_t fold = hi ? ((hi * 2654435761u) >> (32u - kbits)) : 0u;
        const uint32_t lo_set = (uint32_t) set ^ fold;
        const uint32_t tok_base = (hi << (kbits + 2u)) | (lo_set << 2u);
#pragma unroll
        for (int off = 0; off < 4; ++off) {
            const int tok = (int) (tok_base + (uint32_t) off);
            if (tok < beg_tok || tok >= end_tok) continue;
            const int ki = tok - pos0;
            const float raw_sum = sal_f[ki];
            if (raw_sum <= 0.f) continue;
            // Normalize by number of sampled long-range queries after ki (unbiased across position & chunk!)
            const float frac_seen = fmaxf(1.f / (float) M, (span - (float) ki) / span);
            const float mean_sal = raw_sum / (frac_seen * (float) M * (float) G);
            const uint32_t sal = __float_as_uint(mean_sal);
            if (mean_sal < 1e-5f) continue;

            int32_t win_w = -1;
            if (lane == 0) {
                uint32_t min_s = 0xffffffffu;
#pragma unroll
                for (int w = 0; w < kBnkvCacheWays; ++w) {
                    const int32_t tg = lb.cache_tag[tbase + s0 + w];
                    if (tg == tok) {
                        if (sal > lb.cache_stamp[tbase + s0 + w]) lb.cache_stamp[tbase + s0 + w] = sal;
                        win_w = -2;
                        break;
                    }
                    if (tg < 0) { win_w = w; min_s = 0u; break; }
                    const uint32_t st = lb.cache_stamp[tbase + s0 + w];
                    if (st < min_s) { min_s = st; win_w = w; }
                }
                if (win_w >= 0 && min_s != 0u && sal <= min_s) win_w = -1;
            }
            win_w = __shfl_sync(0xffffffffu, win_w, 0);
            if (win_w < 0) continue;

            if (!loaded_params) {
                load_f32_lane<E>(lb.mu_k + (int64_t) hk * D, muk);
                load_f32_lane<E>(lb.mu_v + (int64_t) hk * D, muv);
                if (lb.bw_k && lb.bw_v) {
                    load_f32_lane<E>(lb.bw_k + (int64_t) hk * D, bwk);
                    load_f32_lane<E>(lb.bw_v + (int64_t) hk * D, bwv);
                } else {
#pragma unroll
                    for (int i = 0; i < E; ++i) { bwk[i] = 1.f; bwv[i] = 1.f; }
                }
                loaded_params = true;
            }

            float ek[E], ev[E];
            load_f32_lane<E>(k + (int64_t) ki * ldk + (int64_t) hk * D, ek);
            load_f32_lane<E>(v + (int64_t) ki * ldv + (int64_t) hk * D, ev);
#pragma unroll
            for (int i = 0; i < E; ++i) {
                ek[i] = (ek[i] - muk[i]) * bwk[i];
                ev[i] = (ev[i] - muv[i]) * bwv[i];
            }
            bnkv_rht_fwd<E>(ek);
            bnkv_rht_fwd<E>(ev);
            const int cslot = s0 + win_w;
            const int64_t kv_row = (int64_t) cslot * Hkv + hk;
            store_f16_lane<E>(lb.cache_k + kv_row * D, ek);
            store_f16_lane<E>(lb.cache_v + kv_row * D, ev);
            if (lane == 0) {
                lb.cache_tag[tbase + cslot] = tok;
                lb.cache_stamp[tbase + cslot] = sal;
            }
        }
    }
}

// Reconstruct [pos0 .. pos0 + n_tok) FP16 K/V directly in VRAM for zero-host & ULTRA prefill staging.
// When blk_mask is non-null: blk_mask[0] bit 0 indicates dense fallback (1 = all tokens active); otherwise
// block b = (pos - mask_pos0) / mask_ratio is checked in blk_mask[1 + (b >> 5)] bit (b & 31) for pos < tail_from.
template <int E>
__global__ void bnkv_dequant_to_f16_k(BnkvLayerBuf lb, int Hkv, int pos0, int n_tok,
                                      half * __restrict__ dst_k, half * __restrict__ dst_v,
                                      const uint32_t * __restrict__ blk_mask, int mask_pos0, int mask_ratio, int tail_from) {
    constexpr int D = 32 * E;
    constexpr int kResQhBytes = (5 * D) / 32;
    const int i = blockIdx.x;
    if (i >= n_tok) return;
    const int pos = pos0 + i;
    if (blk_mask && pos < tail_from && !(blk_mask[0] & 1u)) {
        const int b = (pos - mask_pos0) / mask_ratio;
        if (!((blk_mask[1 + (b >> 5)] >> (b & 31)) & 1u)) return;
    }
    const int hk = blockIdx.y % Hkv;
    const bool is_v = blockIdx.y >= Hkv;
    const int64_t src_row = (int64_t) pos * Hkv + hk;
    const int64_t dst_row = (int64_t) i * Hkv + hk;
    const int cs = bnkv_cache_probe(lb, hk, pos);
    float x[E], mu[E];
    if (cs >= 0 && lb.cache_k && lb.cache_v && (!lb.is_ultra() || cs < kBnkvCacheBase)) {
        const int64_t kv_row = (int64_t) cs * Hkv + hk;
        load_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + kv_row * D, x);
    } else if (lb.is_ultra()) {
        const float my_lvl4 = bnkv_lm4_init_lane();
        const float my_lvl3 = bnkv_lm3_init_lane();
        const bool is_v3 = is_v && lb.is_v3();
        const int base_stride = is_v3 ? ((3 * D) / 8) : (D / 2);
        const float sc_b = __half2float((is_v ? lb.v_sc : lb.k_sc)[src_row]);
        if (is_v3) bnkv_load_q3_deq_lane<E>(lb.v_q4 + src_row * base_stride, sc_b, x, my_lvl3);
        else load_q4_deq_lane<E>((is_v ? lb.v_q4 : lb.k_q4) + src_row * base_stride, sc_b, x, my_lvl4);
        float r[E];
        if (cs >= kBnkvCacheBase) {
            const int64_t cold_row = (int64_t) (cs - kBnkvCacheBase) * Hkv + hk;
            const float rsc = __half2float((is_v ? lb.cache_rv_sc : lb.cache_rk_sc)[cold_row]);
            bnkv_load_q8res_lane<E>((is_v ? lb.cache_rv : lb.cache_rk) + cold_row * D, rsc, r);
        } else {
            const float sc_r = __half2float((is_v ? lb.host_rv_sc : lb.host_rk_sc)[src_row]);
            load_e8dso_deq_lane<E, 1, 4>((is_v ? lb.host_rv_q4 : lb.host_rk_q4) + src_row * (D / 2),
                                         (is_v ? lb.host_rv_qh : lb.host_rk_qh) + src_row * kResQhBytes, sc_r, r);
        }
#pragma unroll
        for (int k = 0; k < E; ++k) x[k] += r[k];
    } else if (lb.is_e8_64()) {
        const uint8_t * q4 = is_v ? lb.v_q4 : lb.k_q4;
        const uint8_t * qh = is_v ? lb.v_qh : lb.k_qh;
        const half * sc = is_v ? lb.v_sc : lb.k_sc;
        bnkv_e8_load_mode<E, 64>(q4 + src_row * (D / 2), qh + src_row * bnkv_e8_mode_qh_bytes(64, D), __half2float(sc[src_row]), x);
    } else if (lb.is_e8_4532()) {
        const uint8_t * q4 = is_v ? lb.v_q4 : lb.k_q4;
        const uint8_t * qh = is_v ? lb.v_qh : lb.k_qh;
        const half * sc = is_v ? lb.v_sc : lb.k_sc;
        if (is_v) bnkv_e8_load_mode<E, 324>(q4 + src_row * (D / 2), qh + src_row * bnkv_e8_mode_qh_bytes(324, D), __half2float(sc[src_row]), x);
        else bnkv_e8_load_mode<E, 45>(q4 + src_row * (D / 2), qh + src_row * bnkv_e8_mode_qh_bytes(45, D), __half2float(sc[src_row]), x);
    } else {
        const float my_lvl = bnkv_lm4_init_lane();
        const uint8_t * q4 = is_v ? lb.v_q4 : lb.k_q4;
        const half * sc = is_v ? lb.v_sc : lb.k_sc;
        load_q4_deq_lane<E>(q4 + src_row * (D / 2), __half2float(sc[src_row]), x, my_lvl);
    }
    bnkv_rht_inv<E>(x);
    const float * bwp = is_v ? lb.bw_v : lb.bw_k;
    if (bwp) {
        float bw[E];
        load_f32_lane<E>(bwp + (int64_t) hk * D, bw);
#pragma unroll
        for (int k = 0; k < E; ++k) x[k] *= __frcp_rn(bw[k]);
    }
    load_f32_lane<E>((is_v ? lb.mu_v : lb.mu_k) + (int64_t) hk * D, mu);
#pragma unroll
    for (int k = 0; k < E; ++k) x[k] += mu[k];
    store_f16_lane<E>((is_v ? dst_v : dst_k) + dst_row * D, x);
}

template <int E>
__global__ void bnkv_repack_k(BnkvLayerBuf lb, int Hkv, int n_tok, bool prewarm) {
    constexpr int D = 32 * E;
    constexpr int kResQhBytes = (5 * D) / 32;
    const int pos = blockIdx.x;
    if (pos >= n_tok) return;
    const int hk = blockIdx.y % Hkv;
    const bool is_v = blockIdx.y >= Hkv;
    const int64_t row = (int64_t) pos * Hkv + hk;
    const bool is_v3 = is_v && lb.is_v3();
    const int base_stride = is_v3 ? ((3 * D) / 8) : (D / 2);

    float x[E], mu[E];
    if (!lb.is_ultra()) {
        load_f16_lane<E>((is_v ? lb.host_v : lb.host_k) + row * D, x);
    } else {
        const float my_lvl4 = bnkv_lm4_init_lane();
        const float my_lvl3 = bnkv_lm3_init_lane();
        float r_old[E];
        const float sc_b = __half2float((is_v ? lb.v_sc : lb.k_sc)[row]);
        if (is_v3) bnkv_load_q3_deq_lane<E>(lb.v_q4 + row * base_stride, sc_b, x, my_lvl3);
        else load_q4_deq_lane<E>((is_v ? lb.v_q4 : lb.k_q4) + row * base_stride, sc_b, x, my_lvl4);
        const float sc_r = __half2float((is_v ? lb.host_rv_sc : lb.host_rk_sc)[row]);
        load_e8dso_deq_lane<E, 1, 4>((is_v ? lb.host_rv_q4 : lb.host_rk_q4) + row * (D / 2),
                                     (is_v ? lb.host_rv_qh : lb.host_rk_qh) + row * kResQhBytes, sc_r, r_old);
#pragma unroll
        for (int i = 0; i < E; ++i) x[i] += r_old[i];
        bnkv_rht_inv<E>(x);
    }
    load_f32_lane<E>((is_v ? lb.mu_v : lb.mu_k) + (int64_t) hk * D, mu);
#pragma unroll
    for (int i = 0; i < E; ++i) x[i] -= mu[i];
    bnkv_rht_fwd<E>(x);

    float x_base[E], r[E];
    if (is_v3) bnkv_quant_pack_v3_warp_ret<E>(x, lb.v_q4 + row * base_stride, lb.v_sc + row, x_base);
    else bnkv_quant_pack_warp_ret<E>(x, (is_v ? lb.v_q4 : lb.k_q4) + row * base_stride, (is_v ? lb.v_sc : lb.k_sc) + row, x_base);

    if (lb.is_ultra()) {
#pragma unroll
        for (int i = 0; i < E; ++i) r[i] = x[i] - x_base[i];
        bnkv_quant_pack_e8_res_warp<E>(r, (is_v ? lb.host_rv_q4 : lb.host_rk_q4) + row * (D / 2),
                                       (is_v ? lb.host_rv_qh : lb.host_rk_qh) + row * kResQhBytes,
                                       (is_v ? lb.host_rv_sc : lb.host_rk_sc) + row);
    }

    if (lb.cache_k && lb.cache_v && lb.cache_tag) {
        const int64_t tbase = (int64_t) hk * lb.cache_cap;
        const uint32_t k_bits = (lb.cache_cold_sets > 0) ? (31u - (uint32_t) __clz((unsigned int) lb.cache_cold_sets)) : 0u;
        const int end_pos = n_tok - 1;
        const bool same_epoch = prewarm && (lb.cache_cold_sets > 0) &&
                                (((uint32_t) pos >> (k_bits + 2u)) == ((uint32_t) end_pos >> (k_bits + 2u)));
        if (pos < kBnkvSinks) {
            const int64_t kv_row = (int64_t) pos * Hkv + hk;
            store_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + kv_row * D, x);
            if (!is_v && (threadIdx.x & 31) == 0) lb.cache_tag[tbase + pos] = pos;
        } else {
            if (same_epoch) {
                const int s0 = bnkv_cache_set_base(lb, pos);
                const int cslot = s0 + (pos & 3);
                if (lb.is_ultra()) {
                    const int64_t cold_row = (int64_t) (cslot - kBnkvCacheBase) * Hkv + hk;
                    bnkv_store_q8res_warp<E>(r, (is_v ? lb.cache_rv : lb.cache_rk) + cold_row * D,
                                             (is_v ? lb.cache_rv_sc : lb.cache_rk_sc) + cold_row);
                } else {
                    const int64_t kv_row = (int64_t) cslot * Hkv + hk;
                    store_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + kv_row * D, x);
                }
                if (!is_v && (threadIdx.x & 31) == 0) lb.cache_tag[tbase + cslot] = pos;
            }
            if (pos >= n_tok - kBnkvLocal) {
                const int lslot = bnkv_local_slot(pos);
                const int64_t kv_row = (int64_t) lslot * Hkv + hk;
                store_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + kv_row * D, x);
                if (!is_v && (threadIdx.x & 31) == 0) lb.cache_tag[tbase + lslot] = pos;
            }
        }
    }
}

template <int E, int FMT>
__global__ void bnkv_store_kv_k(const float * __restrict__ k, const float * __restrict__ v, BnkvLayerBuf lb, int T,
                                int Hkv, const int * __restrict__ pos0_dev, int pos0_val, int64_t ldk, int64_t ldv,
                                bool prewarm) {
    constexpr int D = 32 * E;
    constexpr int kResQhBytes = (5 * D) / 32;
    constexpr bool IS_ZH = (FMT == BNKV_FMT_E8_64 || FMT == BNKV_FMT_E8_4532);
    constexpr bool IS_ULTRA = (FMT == BNKV_FMT_ULTRA_44 || FMT == BNKV_FMT_ULTRA_43);
    constexpr bool IS_V3 = (FMT == BNKV_FMT_ULTRA_43);
    const int t = blockIdx.x;
    const int hk = blockIdx.y % Hkv;
    const bool is_v = blockIdx.y >= Hkv;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int pos = pos0 + t;
    const int64_t src_off = (int64_t) t * (is_v ? ldv : ldk) + (int64_t) hk * D;
    const int64_t dst_row = (int64_t) pos * Hkv + hk;

    float x[E], mu[E];
    load_f32_lane<E>((is_v ? v : k) + src_off, x);
    if constexpr (!IS_ZH && !IS_ULTRA) {
        if (lb.host_k && lb.host_v) store_f16_lane<E>((is_v ? lb.host_v : lb.host_k) + dst_row * D, x);
    }

    load_f32_lane<E>((is_v ? lb.mu_v : lb.mu_k) + (int64_t) hk * D, mu);
#pragma unroll
    for (int i = 0; i < E; ++i) x[i] -= mu[i];
    if constexpr (IS_ZH) {
        const float * bwp = is_v ? lb.bw_v : lb.bw_k;
        if (bwp) {
            float bw[E];
            load_f32_lane<E>(bwp + (int64_t) hk * D, bw);
#pragma unroll
            for (int i = 0; i < E; ++i) x[i] *= bw[i];
        }
    }
    bnkv_rht_fwd<E>(x);
    float r[E];
    if constexpr (IS_ZH) {
        constexpr int kKMode = (FMT == BNKV_FMT_E8_64) ? 64 : 45;
        constexpr int kVMode = (FMT == BNKV_FMT_E8_64) ? 64 : 324;
        if (is_v)
            bnkv_e8_pack_mode<E, kVMode>(x, lb.v_q4 + dst_row * (D / 2), lb.v_qh + dst_row * bnkv_e8_mode_qh_bytes(kVMode, D), lb.v_sc + dst_row);
        else
            bnkv_e8_pack_mode<E, kKMode>(x, lb.k_q4 + dst_row * (D / 2), lb.k_qh + dst_row * bnkv_e8_mode_qh_bytes(kKMode, D), lb.k_sc + dst_row);
    } else if constexpr (IS_ULTRA) {
        float x_base[E];
        if (IS_V3 && is_v) {
            bnkv_quant_pack_v3_warp_ret<E>(x, lb.v_q4 + dst_row * ((3 * D) / 8), lb.v_sc + dst_row, x_base);
        } else {
            bnkv_quant_pack_warp_ret<E>(x, (is_v ? lb.v_q4 : lb.k_q4) + dst_row * (D / 2), (is_v ? lb.v_sc : lb.k_sc) + dst_row, x_base);
        }
#pragma unroll
        for (int i = 0; i < E; ++i) r[i] = x[i] - x_base[i];
        bnkv_quant_pack_e8_res_warp<E>(r, (is_v ? lb.host_rv_q4 : lb.host_rk_q4) + dst_row * (D / 2),
                                       (is_v ? lb.host_rv_qh : lb.host_rk_qh) + dst_row * kResQhBytes,
                                       (is_v ? lb.host_rv_sc : lb.host_rk_sc) + dst_row);
    } else {
        bnkv_quant_pack_warp<E>(x, (is_v ? lb.v_q4 : lb.k_q4) + dst_row * (D / 2), (is_v ? lb.v_sc : lb.k_sc) + dst_row);
    }

    if (lb.cache_k && lb.cache_v && lb.cache_tag) {
        const int64_t tbase = (int64_t) hk * lb.cache_cap;
        if (pos < kBnkvSinks) {
            const int64_t kv_row = (int64_t) pos * Hkv + hk;
            store_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + kv_row * D, x);
            if (!is_v && (threadIdx.x & 31) == 0) lb.cache_tag[tbase + pos] = pos;
        } else {
            if constexpr (!IS_ZH) {
                if (lb.cache_cold_sets > 0) {
                    const uint32_t k_bits = 31u - (uint32_t) __clz((unsigned int) lb.cache_cold_sets);
                    const int cold_cap = lb.cache_cold_sets * kBnkvCacheWays;
                    const int end_pos = pos0 + T - 1;
                    const bool same_epoch = prewarm && (((uint32_t) pos >> (k_bits + 2u)) == ((uint32_t) end_pos >> (k_bits + 2u)));
                    const int s0 = bnkv_cache_set_base(lb, pos);
                    if (same_epoch && t >= T - cold_cap) {
                        const int w_self = pos & 3;
                        const int cslot = s0 + w_self;
                        if constexpr (IS_ULTRA) {
                            const int64_t cold_row = (int64_t) (cslot - kBnkvCacheBase) * Hkv + hk;
                            bnkv_store_q8res_warp<E>(r, (is_v ? lb.cache_rv : lb.cache_rk) + cold_row * D,
                                                     (is_v ? lb.cache_rv_sc : lb.cache_rk_sc) + cold_row);
                        } else {
                            const int64_t kv_row = (int64_t) cslot * Hkv + hk;
                            store_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + kv_row * D, x);
                        }
                        if (!is_v && (threadIdx.x & 31) == 0) {
#pragma unroll
                            for (int w = 0; w < kBnkvCacheWays; ++w)
                                if (w != w_self && lb.cache_tag[tbase + s0 + w] == pos) lb.cache_tag[tbase + s0 + w] = -1;
                            lb.cache_tag[tbase + cslot] = pos;
                        }
                    } else if (!is_v && (threadIdx.x & 31) == 0) {
#pragma unroll
                        for (int w = 0; w < kBnkvCacheWays; ++w)
                            if (lb.cache_tag[tbase + s0 + w] == pos) lb.cache_tag[tbase + s0 + w] = -1;
                    }
                }
            } else {
                if (!is_v && lb.cache_cold_sets > 0 && (threadIdx.x & 31) == 0) {
                    const int s0 = bnkv_cache_set_base(lb, pos);
#pragma unroll
                    for (int w = 0; w < kBnkvCacheWays; ++w)
                        if (lb.cache_tag[tbase + s0 + w] == pos) lb.cache_tag[tbase + s0 + w] = -1;
                }
            }
            if (t >= T - kBnkvLocal) {
                const int lslot = bnkv_local_slot(pos);
                const int64_t kv_row = (int64_t) lslot * Hkv + hk;
                store_f16_lane<E>((is_v ? lb.cache_v : lb.cache_k) + kv_row * D, x);
                if (!is_v && (threadIdx.x & 31) == 0) {
                    lb.cache_tag[tbase + lslot] = pos;
                    if constexpr (IS_ZH) {
                        if (lb.cache_stamp) lb.cache_stamp[tbase + lslot] = 0u;
                    }
                }
            }
        }
    }
}

// ================================================================================================
// UNIFIED SHARED PASS-2 KERNELS (80-SM PARALLEL, WINDOW-UNION DEDUP, COLD MISSES ONLY!)
// ================================================================================================

// Shared Combine (4-warp parallel split-KV reduce, keeps O in WHT space)
template <int E>
__global__ void __launch_bounds__(128) bnkv_combine_wht_k(BnkvScratch sc, int T, int H, int nsplit, bool sink_zero) {
    constexpr int D = 32 * E;
    constexpr int kW = 4;
    __shared__ float sm_m[kW];
    __shared__ float sm_l[kW];
    __shared__ float sm_o[kW][D];

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t th = (int64_t) t * H + h;

    float m_loc = -FLT_MAX;
    for (int s = w; s < nsplit; s += kW) {
        const int64_t e = ((int64_t) s * T * H + th) * 2;
        if (sc.part_ml[e + 1] > 0.f) m_loc = fmaxf(m_loc, sc.part_ml[e]);
    }
    if (lane == 0) sm_m[w] = m_loc;
    __syncthreads();

    float M = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    if (sink_zero) M = fmaxf(M, 0.f);

    float l_w = 0.f;
    float o_w[E];
#pragma unroll
    for (int i = 0; i < E; ++i) o_w[i] = 0.f;
    for (int s = w; s < nsplit; s += kW) {
        const int64_t sth = (int64_t) s * T * H + th;
        const float ls = sc.part_ml[sth * 2 + 1];
        if (ls <= 0.f) continue;
        const float cs = __expf(sc.part_ml[sth * 2] - M);
        l_w += ls * cs;
        float tmp[E];
        load_f32_lane<E>(sc.part_o + sth * D, tmp);
#pragma unroll
        for (int i = 0; i < E; ++i) o_w[i] += tmp[i] * cs;
    }

    store_f32_lane<E>(sm_o[w], o_w);
    if (lane == 0) sm_l[w] = l_w;
    __syncthreads();

    if (w == 0) {
        const float L_keys = sm_l[0] + sm_l[1] + sm_l[2] + sm_l[3];
        for (int wi = 1; wi < kW; ++wi) {
            float tw[E];
            load_f32_lane<E>(sm_o[wi], tw);
#pragma unroll
            for (int i = 0; i < E; ++i) o_w[i] += tw[i];
        }
        store_f32_lane<E>(sc.out_coarse + th * D, o_w);
        if (lane == 0) {
            sc.global_ml[th * 2] = M;
            sc.global_ml[th * 2 + 1] = L_keys + (sink_zero ? __expf(-M) : 0.f);
        }
    }
}

// 80-SM Parallel Cold-Miss Fetch + Rotate/Residual-Reconstruct + 4-Way Cache Insert + L2 Scratch Pack
template <int E>
__global__ void __launch_bounds__(256) bnkv_fetch_misses_rotate_k(BnkvLayerBuf lb, BnkvScratch sc, int Hkv) {
    constexpr int D = 32 * E;
    constexpr int kRowBytes = D / 2;
    constexpr int kResQhBytes = (5 * D) / 32;
    const int hk = blockIdx.y;
    const int n_miss = min(sc.miss_cnt[hk], kBnkvMaxRef);
    if (n_miss <= 0) return;

    const int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_warps = gridDim.x * (blockDim.x >> 5);
    if (warp_id >= n_miss) return;

    const uint32_t stamp = (*sc.step_ctr) + 1u;
    const float my_lvl = bnkv_lm4_init_lane();
    const float my_lvl3 = bnkv_lm3_init_lane();
    const bool is_ultra = lb.is_ultra();
    const bool is_v3 = lb.is_v3();
    const int v_stride = is_v3 ? ((3 * D) / 8) : kRowBytes;

    float muk[E], muv[E];
    if (!is_ultra) {
        load_f32_lane<E>(lb.mu_k + (int64_t) hk * D, muk);
        load_f32_lane<E>(lb.mu_v + (int64_t) hk * D, muv);
    }

    const int32_t * mtok = sc.miss_tok + (int64_t) hk * kBnkvMaxRef;
    half * dst_ek = sc.ref_ek + (int64_t) hk * kBnkvMaxRef * D;
    half * dst_ev = sc.ref_ev + (int64_t) hk * kBnkvMaxRef * D;
    half * dst_qk = sc.ref_qk + (int64_t) hk * kBnkvMaxRef * D;
    half * dst_qv = sc.ref_qv + (int64_t) hk * kBnkvMaxRef * D;

    for (int m = warp_id; m < n_miss; m += n_warps) {
        const int tok = mtok[m];
        const int64_t row = (int64_t) tok * Hkv + hk;
        const float ksc = __half2float(lb.k_sc[row]);
        const float vsc = __half2float(lb.v_sc[row]);
        float qk[E], qv[E], ek[E], ev[E], rk[E], rv[E];
        load_q4_deq_lane<E>(lb.k_q4 + row * kRowBytes, ksc, qk, my_lvl);
        if (is_v3) bnkv_load_q3_deq_lane<E>(lb.v_q4 + row * v_stride, vsc, qv, my_lvl3);
        else load_q4_deq_lane<E>(lb.v_q4 + row * v_stride, vsc, qv, my_lvl);

        if (is_ultra) {
            const float rk_sc = __half2float(lb.host_rk_sc[row]);
            const float rv_sc = __half2float(lb.host_rv_sc[row]);
            load_e8dso_deq_lane<E, 1, 4>(lb.host_rk_q4 + row * kRowBytes, lb.host_rk_qh + row * kResQhBytes, rk_sc, rk);
            load_e8dso_deq_lane<E, 1, 4>(lb.host_rv_q4 + row * kRowBytes, lb.host_rv_qh + row * kResQhBytes, rv_sc, rv);
#pragma unroll
            for (int i = 0; i < E; ++i) {
                ek[i] = qk[i] + rk[i];
                ev[i] = qv[i] + rv[i];
            }
        } else {
            load_f16_lane<E>(lb.host_k + row * D, ek);
            load_f16_lane<E>(lb.host_v + row * D, ev);
#pragma unroll
            for (int i = 0; i < E; ++i) {
                ek[i] -= muk[i];
                ev[i] -= muv[i];
            }
            bnkv_rht_fwd<E>(ek);
            bnkv_rht_fwd<E>(ev);
#pragma unroll
            for (int i = 0; i < E; ++i) { rk[i] = 0.f; rv[i] = 0.f; }
        }
        store_f16_lane<E>(dst_ek + (int64_t) m * D, ek);
        store_f16_lane<E>(dst_ev + (int64_t) m * D, ev);
        store_f16_lane<E>(dst_qk + (int64_t) m * D, qk);
        store_f16_lane<E>(dst_qv + (int64_t) m * D, qv);
        bnkv_cache_insert_warp<E>(lb, Hkv, hk, tok, ek, ev, rk, rv, stamp);
    }
}

// 80-SM Parallel 4-Warp Cold-Miss Delta Refinement + Single Inverse-WHT + Gate + Fused ActQ8!
// Grid = dim3(H, T) -> 60-80 blocks across all SMs! Fast-exits in ~5 us when miss_cnt == 0!
template <int E, bool Q_OUT, bool TC_PASS1>
__global__ void __launch_bounds__(128)
bnkv_miss_delta_final_k(BnkvLayerBuf lb, BnkvScratch sc, const float * __restrict__ gate, float * __restrict__ out,
                        int T, int H, int Hkv, const int * __restrict__ pos0_dev, int pos0_val, float scale,
                        BnkvBias bias, ActQ8 act, int q_row0) {
    constexpr int D = 32 * E;
    constexpr int kW = 4;
    __shared__ float sm_ma[kW], sm_la[kW], sm_ms[kW], sm_ls[kW];
    __shared__ float sm_oa[kW][D], sm_os[kW][D];

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int G = H / Hkv;
    const int hk = h / G;
    const int g = h % G;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t th = (int64_t) t * H + h;

    const int n_miss = (lb.zero_host() || !sc.miss_cnt) ? 0 : min(sc.miss_cnt[hk], kBnkvMaxRef);
    if (n_miss <= 0) {
        if (w == 0) {
            float muv[E], O[E];
            load_f32_lane<E>(lb.mu_v + (int64_t) hk * D, muv);
            load_f32_lane<E>(sc.out_coarse + th * D, O);
            bnkv_write_out_warp<E, Q_OUT>(O, muv, lb.bw_v ? (lb.bw_v + (int64_t) hk * D) : nullptr,
                                          sc.global_ml[th * 2], sc.global_ml[th * 2 + 1], bias.sink_zero, gate,
                                          out, t, h, H, act, q_row0, bias.interleaved_gate, bias.ldg);
            if (!lb.zero_host() && h == 0 && t == 0 && lane == 0 && sc.step_ctr) atomicAdd(sc.step_ctr, 1u);
        }
        return;
    }

    float qrot[E], qh[E];
    load_f32_lane<E>(sc.q_rot + th * D, qrot);
    float co_scale = scale;
    if constexpr (TC_PASS1) {
        // Match Pass 1 mma884 FP16 Q quantization bit-for-bit so s_co cancels Pass 1's coarse contribution exactly!
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) amax = fmaxf(amax, fabsf(qrot[i]));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const int e = amax > 0.f ? (int) ((__float_as_uint(amax) >> 23) & 0xffu) - 127 : 0;
        const float up = ldexpf(1.f, 8 - e);
#pragma unroll
        for (int i = 0; i < E; ++i) qh[i] = __half2float(__float2half_rn(sat_h(qrot[i] * up)));
        co_scale = scale / up;
    } else {
#pragma unroll
        for (int i = 0; i < E; ++i) qh[i] = qrot[i];
    }
    const float qmu = sc.q_dot_mu[th];
    const int qpos = (pos0_dev ? *pos0_dev : pos0_val) + t;
    const uint32_t need = (1u << t) | (1u << (16 + g));

    const int32_t * mtok = sc.miss_tok + (int64_t) hk * kBnkvMaxRef;
    const uint32_t * mtmask = sc.miss_tmask + (int64_t) hk * kBnkvMaxRef;
    const half * ref_ek = sc.ref_ek + (int64_t) hk * kBnkvMaxRef * D;
    const half * ref_ev = sc.ref_ev + (int64_t) hk * kBnkvMaxRef * D;
    const half * ref_qk = sc.ref_qk + (int64_t) hk * kBnkvMaxRef * D;
    const half * ref_qv = sc.ref_qv + (int64_t) hk * kBnkvMaxRef * D;

    float ma = -FLT_MAX, la = 0.f, ms = -FLT_MAX, ls = 0.f;
    float oa[E], os[E];
#pragma unroll
    for (int i = 0; i < E; ++i) { oa[i] = 0.f; os[i] = 0.f; }

    for (int m = w; m < n_miss; m += kW) {
        if ((mtmask[m] & need) != need) continue;
        float ek[E], ev[E], qk[E], qv[E];
        load_f16_lane<E>(ref_ek + (int64_t) m * D, ek);
        load_f16_lane<E>(ref_qk + (int64_t) m * D, qk);
        float d_ex = 0.f, d_co = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            d_ex += qrot[i] * ek[i];
            d_co += qh[i] * qk[i];
        }
        float s_ex = bnkv_wsum(d_ex) * scale + qmu;
        float s_co = bnkv_wsum(d_co) * co_scale + qmu;
        if (bias.table) {
            const int d = min(qpos - mtok[m], bias.extent);
            const float b = bias.table[th * (bias.extent + 1) + d] * kLn2;
            s_ex += b;
            s_co += b;
        }
        load_f16_lane<E>(ref_ev + (int64_t) m * D, ev);
        load_f16_lane<E>(ref_qv + (int64_t) m * D, qv);

        const float mna = fmaxf(ma, s_ex);
        const float ca = (ma == -FLT_MAX) ? 0.f : __expf(ma - mna);
        const float pa = __expf(s_ex - mna);
        la = la * ca + pa;
#pragma unroll
        for (int i = 0; i < E; ++i) oa[i] = oa[i] * ca + pa * ev[i];
        ma = mna;

        const float mns = fmaxf(ms, s_co);
        const float cs = (ms == -FLT_MAX) ? 0.f : __expf(ms - mns);
        const float ps = __expf(s_co - mns);
        ls = ls * cs + ps;
#pragma unroll
        for (int i = 0; i < E; ++i) os[i] = os[i] * cs + ps * qv[i];
        ms = mns;
    }

    store_f32_lane<E>(sm_oa[w], oa);
    store_f32_lane<E>(sm_os[w], os);
    if (lane == 0) {
        sm_ma[w] = ma; sm_la[w] = la;
        sm_ms[w] = ms; sm_ls[w] = ls;
    }
    __syncthreads();

    if (w == 0) {
        float M_g = sc.global_ml[th * 2];
        float L_g = sc.global_ml[th * 2 + 1];
        float M_fin = M_g;
#pragma unroll
        for (int wi = 0; wi < kW; ++wi) {
            if (sm_la[wi] > 0.f) M_fin = fmaxf(M_fin, sm_ma[wi]);
            if (sm_ls[wi] > 0.f) M_fin = fmaxf(M_fin, sm_ms[wi]);
        }
        float O[E];
        load_f32_lane<E>(sc.out_coarse + th * D, O);
        const float cg = __expf(M_g - M_fin);
        L_g *= cg;
#pragma unroll
        for (int i = 0; i < E; ++i) O[i] *= cg;

        float L_add = 0.f, L_sub = 0.f;
#pragma unroll
        for (int wi = 0; wi < kW; ++wi) {
            if (sm_la[wi] > 0.f) {
                const float c = __expf(sm_ma[wi] - M_fin);
                L_add += sm_la[wi] * c;
                float ta[E];
                load_f32_lane<E>(sm_oa[wi], ta);
#pragma unroll
                for (int i = 0; i < E; ++i) O[i] += ta[i] * c;
            }
            if (sm_ls[wi] > 0.f) {
                const float c = __expf(sm_ms[wi] - M_fin);
                L_sub += sm_ls[wi] * c;
                float ts[E];
                load_f32_lane<E>(sm_os[wi], ts);
#pragma unroll
                for (int i = 0; i < E; ++i) O[i] -= ts[i] * c;
            }
        }
        L_g = fmaxf(L_g - L_sub, 0.f) + L_add;
        float muv[E];
        load_f32_lane<E>(lb.mu_v + (int64_t) hk * D, muv);
        bnkv_write_out_warp<E, Q_OUT>(O, muv, lb.bw_v ? (lb.bw_v + (int64_t) hk * D) : nullptr,
                                      M_fin, L_g, bias.sink_zero, gate, out, t, h, H, act, q_row0,
                                      bias.interleaved_gate, bias.ldg);
        if (h == 0 && t == 0 && lane == 0) atomicAdd(sc.step_ctr, 1u);
    }
}

// ================================================================================================
// PART 1: SPARSE-SELECTION PASS 1 + MISS-ONLY COLLECTOR (NemoChonk DSA / Qwen4 QSA)
// ================================================================================================

__device__ __forceinline__ int bnkv_sparse_cell(int idx, const int32_t * sl, int ns, int ratio, int tail_start,
                                                bool has_tail) {
    if (ns == 0) return idx;
    if (!has_tail) return sl[idx];
    const int n_sel_cells = ns * ratio;
    if (idx < n_sel_cells) return sl[idx / ratio] * ratio + (idx % ratio);
    return tail_start + (idx - n_sel_cells);
}

template <int G, int FMT>
__global__ void __launch_bounds__(256, 2) bnkv_sparse_pass1_tc256_k(const float * __restrict__ q, BnkvLayerBuf lb,
                                                                    BnkvScratch sc, const int32_t * __restrict__ sel,
                                                                    const int32_t * __restrict__ n_sel, int T, int H,
                                                                    int Hkv, int ratio, int top_blocks, bool has_tail,
                                                                    const int * __restrict__ pos0_dev, int pos0_val,
                                                                    float scale, int nsplit, BnkvBias bias) {
    constexpr bool IS_ZH = (FMT == BNKV_FMT_E8_64 || FMT == BNKV_FMT_E8_4532);
    constexpr bool IS_ULTRA = (FMT == BNKV_FMT_ULTRA_44 || FMT == BNKV_FMT_ULTRA_43);
    constexpr bool IS_V3 = (FMT == BNKV_FMT_ULTRA_43);
    constexpr int kKMode = (FMT == BNKV_FMT_E8_64) ? 64 : 45;
    constexpr int kVMode = (FMT == BNKV_FMT_E8_64) ? 64 : 324;
    constexpr int kD = 256, kTile = 32, kKS = kD + 8;
    __shared__ __align__(16) half ks[kTile * kKS];       // 16,896 B (reused as float qrot[G][256] during fused prep)
    __shared__ __align__(16) half vs[kTile * kKS];       // 16,896 B
    __shared__ float ss[16][kTile + 1];                  //  2,112 B
    __shared__ __align__(16) half ps[16][kTile + 4];     //  1,152 B
    __shared__ half2 sm_lut[256];                        //  1,024 B (Q4_HOST / ULTRA only)
    __shared__ half2 sm_lut3[64];                        //    256 B (ULTRA_43 V3 only)
    __shared__ int ks_idx[2][kTile];                     //    256 B
    __shared__ int ks_cslot[2][kTile];                   //    256 B
    __shared__ float m_smem[16], l_smem[16], corr_smem[16], qmu_smem[16], q_up_smem[16], q_scale_smem[16];

    const int t = blockIdx.x, hk = blockIdx.y, split = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;

    if (t == 0 && split == 0 && tid == 0) sc.miss_cnt[hk] = 0;

    // Compute this split's tile range BEFORE rotating Q so idle splits (e.g. short context with nsplit=24)
    // exit immediately without redundant WHT-256 / q_dot_mu work. split==0 always writes sc.q_rot & sc.q_dot_mu.
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos = pos0 + t;
    const int ns = n_sel[t];
    const int tail_start = has_tail ? ((qpos + 1) / ratio * ratio) : (qpos + 1);
    const int n_keys = (ns == 0) ? (qpos + 1) : (ns * ratio + (has_tail ? (qpos + 1 - tail_start) : 0));
    const int n_tiles = (n_keys + kTile - 1) / kTile;
    const int t_per = (n_tiles + nsplit - 1) / nsplit;
    const int tbeg = split * t_per;
    const int tend = min(n_tiles, tbeg + t_per);

    if (tbeg >= tend && split > 0) {
        if (tid < G) {
            const int64_t slot_th = ((int64_t) split * T + t) * H + hk * G + tid;
            sc.part_ml[slot_th * 2] = -FLT_MAX;
            sc.part_ml[slot_th * 2 + 1] = 0.f;
        }
        return;
    }

    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * kD;
    const float sc2 = scale * kLog2e;
    float * qr_smem = (float *) ks;
    {
        float muk[8], ibwk[8];
        load_f32_lane<8>(lb.mu_k + (int64_t) hk * kD, muk);
        if constexpr (IS_ZH) {
            if (lb.bw_k) {
                load_f32_lane<8>(lb.bw_k + (int64_t) hk * kD, ibwk);
#pragma unroll
                for (int i = 0; i < 8; ++i) ibwk[i] = __frcp_rn(ibwk[i]);
            }
        }
        for (int h_loc = warp; h_loc < G; h_loc += 8) {
            const int h_abs = hk * G + h_loc;
            const int64_t th = (int64_t) t * H + h_abs;
            float qv[8];
            load_f32_lane<8>(q + (int64_t) t * ldq + (int64_t) h_abs * kD, qv);
            float qmu = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) qmu += qv[i] * muk[i];
            qmu = bnkv_wsum(qmu) * scale;
            if constexpr (IS_ZH) {
                if (lb.bw_k) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) qv[i] *= ibwk[i];
                }
            }
            bnkv_rht_fwd<8>(qv);
            float amax = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qv[i]));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const int e = amax > 0.f ? (int) ((__float_as_uint(amax) >> 23) & 0xffu) - 127 : 0;
            const float up = ldexpf(1.f, 8 - e);
            if (lane == 0) {
                qmu_smem[h_loc] = qmu * kLog2e;
                q_up_smem[h_loc] = up;
                q_scale_smem[h_loc] = sc2 / up;
                if (split == 0) sc.q_dot_mu[th] = qmu;
            }
            store_f32_lane<8>(qr_smem + h_loc * kD, qv);
            if (split == 0) store_f32_lane<8>(sc.q_rot + th * kD, qv);
        }
    }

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

    if constexpr (!IS_ZH) {
        sm_lut[tid] = __floats2half2_rn(kBnkvLm4Levels[tid & 0xfu], kBnkvLm4Levels[(tid >> 4) & 0xfu]);
        if constexpr (IS_V3) {
            if (tid < 64) sm_lut3[tid] = __floats2half2_rn(kBnkvLm3Levels[tid & 7u], kBnkvLm3Levels[(tid >> 3) & 7u]);
        }
    }
    __syncthreads();

    const int32_t * sl = sel + (int64_t) t * top_blocks;
    const int hg = (G == 16) ? (warp & 1) : 0;
    const int w4 = warp >> 1;
    const int b_part = (G == 8) ? (warp & 1) : 0;

    uint32_t qa0[16], qa1[16];
    if constexpr (G == 16) {
        const int h_loc = hg * 8 + j;
        const float up = q_up_smem[h_loc];
        const float * qr = qr_smem + h_loc * kD;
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
        const float up = q_up_smem[j];
        const float * qr = qr_smem + j * kD + (qp + 4 * b_part) * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = *(const float4 *) (qr + 4 * i);
            qa0[2 * i] = h2u(__floats2half2_rn(sat_h(f.x * up), sat_h(f.y * up)));
            qa0[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z * up), sat_h(f.w * up)));
        }
    }

    float o[2][8];
#pragma unroll
    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[nn][i] = 0.f;

    if (tid < kTile) {
        const int idx = tbeg * kTile + tid;
        const int s = (idx < n_keys) ? bnkv_sparse_cell(idx, sl, ns, ratio, tail_start, has_tail) : -1;
        ks_idx[0][tid] = s;
        ks_cslot[0][tid] = (s >= 0) ? bnkv_cache_probe(lb, hk, s) : -1;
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
            const int cslot = ks_cslot[cur][key];
            uint4 uk = make_uint4(0u, 0u, 0u, 0u), uv = make_uint4(0u, 0u, 0u, 0u);
            if (cslot >= 0 && (!IS_ULTRA || cslot < kBnkvCacheBase)) {
                const int64_t kv_row = (int64_t) cslot * Hkv + hk;
                uk = ((const uint4 *) (lb.cache_k + kv_row * kD))[c8];
                uv = ((const uint4 *) (lb.cache_v + kv_row * kD))[c8];
            } else if (s >= 0) {
                const int64_t row = (int64_t) s * Hkv + hk;
                if constexpr (IS_ZH) {
                    uk = bnkv_e8_deq8_mode<kKMode>(lb.k_q4, lb.k_qh, row, kD, c8, lb.k_sc[row]);
                    uv = bnkv_e8_deq8_mode<kVMode>(lb.v_q4, lb.v_qh, row, kD, c8, lb.v_sc[row]);
                } else {
                    const uint32_t pk = ((const uint32_t *) (lb.k_q4 + row * 128))[c8];
                    const half2 ksc2 = __half2half2(lb.k_sc[row]);
                    const half2 vsc2 = __half2half2(lb.v_sc[row]);
                    half2 * hk2 = (half2 *) &uk;
                    hk2[0] = __hmul2(sm_lut[pk & 0xffu], ksc2);
                    hk2[1] = __hmul2(sm_lut[(pk >> 8) & 0xffu], ksc2);
                    hk2[2] = __hmul2(sm_lut[(pk >> 16) & 0xffu], ksc2);
                    hk2[3] = __hmul2(sm_lut[(pk >> 24) & 0xffu], ksc2);
                    if constexpr (IS_V3) {
                        uv = bnkv_deq_v3_8(lb.v_q4 + row * 96, kD, c8, vsc2, sm_lut3);
                    } else {
                        const uint32_t pv = ((const uint32_t *) (lb.v_q4 + row * 128))[c8];
                        half2 * hv2 = (half2 *) &uv;
                        hv2[0] = __hmul2(sm_lut[pv & 0xffu], vsc2);
                        hv2[1] = __hmul2(sm_lut[(pv >> 8) & 0xffu], vsc2);
                        hv2[2] = __hmul2(sm_lut[(pv >> 16) & 0xffu], vsc2);
                        hv2[3] = __hmul2(sm_lut[(pv >> 24) & 0xffu], vsc2);
                    }
                    if constexpr (IS_ULTRA) {
                        if (cslot >= kBnkvCacheBase) {
                            const int64_t cold_row = (int64_t) (cslot - kBnkvCacheBase) * Hkv + hk;
                            const uint2 rkq = ((const uint2 *) (lb.cache_rk + cold_row * kD))[c8];
                            const uint2 rvq = ((const uint2 *) (lb.cache_rv + cold_row * kD))[c8];
                            uk = bnkv_q8res_add8(uk, rkq, __half2half2(lb.cache_rk_sc[cold_row]));
                            uv = bnkv_q8res_add8(uv, rvq, __half2half2(lb.cache_rv_sc[cold_row]));
                        }
                    }
                }
            }
            *(uint4 *) (ks + key * kKS + c8 * 8) = uk;
            *(uint4 *) (vs + key * kKS + c8 * 8) = uv;
        }
        if (tile + 1 < tend && tid < kTile) {
            const int idx = (tile + 1) * kTile + tid;
            const int s = (idx < n_keys) ? bnkv_sparse_cell(idx, sl, ns, ratio, tail_start, has_tail) : -1;
            ks_idx[nxt][tid] = s;
            ks_cslot[nxt][tid] = (s >= 0) ? bnkv_cache_probe(lb, hk, s) : -1;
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

        // Save miss-only FP32 coarse scores: on cache hit, ONLY sh_h == 0 writes -FLT_MAX (16x fewer global writes!)
        if constexpr (G == 16) {
            const int sh_h = tid >> 4, sl_k = tid & 15;
            const int ka = sl_k, kb_i = sl_k + 16;
            const float qm = qmu_smem[sh_h];
            const float qf = q_scale_smem[sh_h];
            const float va = ka < nk ? (ss[sh_h][ka] * qf + qm) : -FLT_MAX;
            const float vb = kb_i < nk ? (ss[sh_h][kb_i] * qf + qm) : -FLT_MAX;
            if constexpr (!IS_ZH) {
                const int64_t sbase = ((int64_t) t * H + hk * 16 + sh_h) * kBnkvSparseScoreCap + k0;
                if (ka < nk && k0 + ka < kBnkvSparseScoreCap) {
                    if (ks_cslot[cur][ka] < 0) sc.sp_scores[sbase + ka] = va * kLn2;
                    else if (sh_h == 0) sc.sp_scores[sbase + ka] = -FLT_MAX;
                }
                if (kb_i < nk && k0 + kb_i < kBnkvSparseScoreCap) {
                    if (ks_cslot[cur][kb_i] < 0) sc.sp_scores[sbase + kb_i] = vb * kLn2;
                    else if (sh_h == 0) sc.sp_scores[sbase + kb_i] = -FLT_MAX;
                }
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
            const float l_new = l_smem[sh_h] * corr + ls;
            if constexpr (IS_ZH) {
                if (lb.cache_cold_sets > 0 && lb.cache_stamp && l_new > 0.f) {
                    const float inv_l = 1.f / l_new;
                    const int csa = (ka < nk) ? ks_cslot[cur][ka] : -1;
                    if (csa >= kBnkvSinks && csa < kBnkvCacheBase) {
                        const float p_loc = pa * inv_l;
                        if (p_loc >= 0.002f) atomicMax(&lb.cache_stamp[(int64_t) hk * lb.cache_cap + csa], __float_as_uint(p_loc));
                    }
                    const int csb = (kb_i < nk) ? ks_cslot[cur][kb_i] : -1;
                    if (csb >= kBnkvSinks && csb < kBnkvCacheBase) {
                        const float p_loc = pb * inv_l;
                        if (p_loc >= 0.002f) atomicMax(&lb.cache_stamp[(int64_t) hk * lb.cache_cap + csb], __float_as_uint(p_loc));
                    }
                }
            }
            if (sl_k == 0) {
                m_smem[sh_h] = mn;
                l_smem[sh_h] = l_new;
                corr_smem[sh_h] = corr;
            }
        } else {
            const int sh_h = warp;
            const float qm = qmu_smem[sh_h];
            const float qf = q_scale_smem[sh_h];
            const float va = lane < nk ? ((ss[sh_h][lane] + ss[8 + sh_h][lane]) * qf + qm) : -FLT_MAX;
            if constexpr (!IS_ZH) {
                if (lane < nk && k0 + lane < kBnkvSparseScoreCap) {
                    const int64_t sbase = ((int64_t) t * H + hk * 8 + sh_h) * kBnkvSparseScoreCap + k0;
                    if (ks_cslot[cur][lane] < 0) sc.sp_scores[sbase + lane] = va * kLn2;
                    else if (sh_h == 0) sc.sp_scores[sbase + lane] = -FLT_MAX;
                }
            }
            float mt = va;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float m_old = m_smem[sh_h];
            const float mn = fmaxf(m_old, mt);
            const float corr = (m_old == -FLT_MAX || mn == -FLT_MAX) ? 0.f : exp2f(m_old - mn);
            const float pa = (lane < nk && mn != -FLT_MAX) ? exp2f(va - mn) : 0.f;
            ps[sh_h][lane] = __float2half_rn(pa);
            float ls = bnkv_wsum(pa);
            const float l_new = l_smem[sh_h] * corr + ls;
            if constexpr (IS_ZH) {
                if (lb.cache_cold_sets > 0 && lb.cache_stamp && l_new > 0.f && lane < nk) {
                    const int csa = ks_cslot[cur][lane];
                    if (csa >= kBnkvSinks && csa < kBnkvCacheBase) {
                        const float p_loc = pa / l_new;
                        if (p_loc >= 0.002f) atomicMax(&lb.cache_stamp[(int64_t) hk * lb.cache_cap + csa], __float_as_uint(p_loc));
                    }
                }
            }
            if (lane == 0) {
                m_smem[sh_h] = mn;
                l_smem[sh_h] = l_new;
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

// Sparse Miss-Only Window-Union Collector: skips all cache hits in 1 L2 load, dedups ONLY cold misses > tau!
template <int G>
__global__ void __launch_bounds__(256)
bnkv_sparse_collect_misses_k(BnkvScratch sc, const int32_t * __restrict__ sel, const int32_t * __restrict__ n_sel,
                             int T, int H, int Hkv, int ratio, int top_blocks, bool has_tail,
                             const int * __restrict__ pos0_dev, int pos0_val, float tau) {
    __shared__ float sm_thr[16];
    const int hk = blockIdx.y;
    const int t = blockIdx.z;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos = pos0 + t;
    const int ns = n_sel[t];
    const int tail_start = has_tail ? ((qpos + 1) / ratio * ratio) : (qpos + 1);
    const int n_keys = min(kBnkvSparseScoreCap,
                           (ns == 0) ? (qpos + 1) : (ns * ratio + (has_tail ? (qpos + 1 - tail_start) : 0)));

    if (threadIdx.x < G) {
        const int64_t th = (int64_t) t * H + hk * G + threadIdx.x;
        sm_thr[threadIdx.x] = sc.global_ml[th * 2] + logf(fmaxf(tau * sc.global_ml[th * 2 + 1], 1e-30f));
    }
    __syncthreads();

    const int k = blockIdx.x * 256 + threadIdx.x;
    if (k >= n_keys) return;
    const float * sp_base = sc.sp_scores + ((int64_t) t * H + hk * G) * kBnkvSparseScoreCap;
    const float s0 = sp_base[k];
    if (s0 < -1e20f) return;  // Exact cache hit in Pass 1 -> ZERO work!

    uint32_t hmask = (s0 + 0.05f > sm_thr[0]) ? 1u : 0u;
#pragma unroll
    for (int g = 1; g < G; ++g) {
        if (sp_base[(int64_t) g * kBnkvSparseScoreCap + k] + 0.05f > sm_thr[g]) hmask |= (1u << g);
    }
    if (!hmask) return;

    const int32_t * sl = sel + (int64_t) t * top_blocks;
    const int32_t tok = bnkv_sparse_cell(k, sl, ns, ratio, tail_start, has_tail);
    const uint32_t mask_val = (1u << t) | (hmask << 16);
    if (T == 1) {
        const int slot = atomicAdd(&sc.miss_cnt[hk], 1);
        if (slot < kBnkvMaxRef) {
            const int64_t off = (int64_t) hk * kBnkvMaxRef + slot;
            sc.miss_tok[off] = tok;
            sc.miss_tmask[off] = mask_val;
        }
        return;
    }
    bnkv_dedup_miss(sc, hk, tok, mask_val, (*sc.step_ctr) + 1u);
}

// Scalar sparse Pass 1 fallback (D=128 or G not in {8, 16})
template <int E, int G_BLK, int H_SPLIT, int FMT, typename CutlassTag = cutlass_tag_t<E == 8>>
__global__ void __launch_bounds__(32 * G_BLK)
bnkv_sparse_pass1_scalar_k(const float * __restrict__ q, BnkvLayerBuf lb, BnkvScratch sc,
                           const int32_t * __restrict__ sel, const int32_t * __restrict__ n_sel, int T, int H,
                           int Hkv, int ratio, int top_blocks, bool has_tail, const int * __restrict__ pos0_dev,
                           int pos0_val, float scale, int nsplit, BnkvBias bias) {
    constexpr bool IS_ZH = (FMT == BNKV_FMT_E8_64 || FMT == BNKV_FMT_E8_4532);
    constexpr bool IS_ULTRA = (FMT == BNKV_FMT_ULTRA_44 || FMT == BNKV_FMT_ULTRA_43);
    constexpr bool IS_V3 = (FMT == BNKV_FMT_ULTRA_43);
    constexpr int kKMode = (FMT == BNKV_FMT_E8_64) ? 64 : 45;
    constexpr int kVMode = (FMT == BNKV_FMT_E8_64) ? 64 : 324;
    constexpr int D = 32 * E;
    constexpr int kRowBytes = D / 2;
    constexpr int kVBytes = IS_V3 ? ((3 * D) / 8) : kRowBytes;
    constexpr int kThreads = 32 * G_BLK;
    constexpr int kVecPerRow = kRowBytes / 16;
    constexpr int kVVec = kVBytes / 16;
    constexpr int kF16Vec = (D * 2) / 16;

    __shared__ __align__(16) uint8_t sm_k[kBnkvTile * kRowBytes];
    __shared__ __align__(16) uint8_t sm_v[kBnkvTile * kRowBytes];
    __shared__ __align__(16) half sm_ek[kBnkvTile * D];
    __shared__ __align__(16) half sm_ev[kBnkvTile * D];
    __shared__ float sm_ksc[kBnkvTile], sm_vsc[kBnkvTile];
    __shared__ int sm_cslot[kBnkvTile];

    const int t = blockIdx.x;
    const int hk = blockIdx.y / H_SPLIT;
    const int hsub = blockIdx.y % H_SPLIT;
    const int split = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = (hk * H_SPLIT + hsub) * G_BLK + warp;
    const int64_t th = (int64_t) t * H + h;
    const int64_t slot_th = (int64_t) split * T * H + th;
    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * D;

    float qv[E], muk[E];
    load_f32_lane<E>(q + (int64_t) t * ldq + (int64_t) h * D, qv);
    load_f32_lane<E>(lb.mu_k + (int64_t) hk * D, muk);
    float qmu = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) qmu += qv[i] * muk[i];
    qmu = bnkv_wsum(qmu) * scale;
    if constexpr (IS_ZH) {
        if (lb.bw_k) {
            float bk[E];
            load_f32_lane<E>(lb.bw_k + (int64_t) hk * D, bk);
#pragma unroll
            for (int i = 0; i < E; ++i) qv[i] *= __frcp_rn(bk[i]);
        }
    }
    bnkv_rht_fwd<E>(qv);
    if (split == 0) {
        if (lane == 0) sc.q_dot_mu[th] = qmu;
        store_f32_lane<E>(sc.q_rot + th * D, qv);
        if (t == 0 && hsub == 0 && warp == 0 && lane == 0) sc.miss_cnt[hk] = 0;
    }

    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos = pos0 + t;
    const int ns = n_sel[t];
    const int tail_start = has_tail ? ((qpos + 1) / ratio * ratio) : (qpos + 1);
    const int n_keys = (ns == 0) ? (qpos + 1) : (ns * ratio + (has_tail ? (qpos + 1 - tail_start) : 0));
    const int n_tiles = (n_keys + kBnkvTile - 1) / kBnkvTile;
    const int t_per = (n_tiles + nsplit - 1) / nsplit;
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
    float acc[E];
#pragma unroll
    for (int i = 0; i < E; ++i) acc[i] = 0.f;
    float m = -FLT_MAX, l = 0.f;
    const float my_lvl = bnkv_lm4_init_lane();
    const float my_lvl3 = bnkv_lm3_init_lane();

    for (int tile = tbeg; tile < tend; ++tile) {
        const int k0 = tile * kBnkvTile;
        const int n_cur = min(kBnkvTile, n_keys - k0);
        __syncthreads();
        if (threadIdx.x < n_cur) {
            const int key = bnkv_sparse_cell(k0 + threadIdx.x, sl, ns, ratio, tail_start, has_tail);
            sm_cslot[threadIdx.x] = bnkv_cache_probe(lb, hk, key);
            const int64_t row = (int64_t) key * Hkv + hk;
            sm_ksc[threadIdx.x] = __half2float(lb.k_sc[row]);
            sm_vsc[threadIdx.x] = __half2float(lb.v_sc[row]);
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_cur * kF16Vec; idx += kThreads) {
            const int j = idx / kF16Vec, v4 = idx % kF16Vec;
            const int cs = sm_cslot[j];
            if (cs >= 0 && (!IS_ULTRA || cs < kBnkvCacheBase)) {
                const int64_t kv_row = (int64_t) cs * Hkv + hk;
                ((uint4 *) (sm_ek + j * D))[v4] = ((const uint4 *) (lb.cache_k + kv_row * D))[v4];
                ((uint4 *) (sm_ev + j * D))[v4] = ((const uint4 *) (lb.cache_v + kv_row * D))[v4];
            } else if constexpr (IS_ZH) {
                const int key = bnkv_sparse_cell(k0 + j, sl, ns, ratio, tail_start, has_tail);
                const int64_t row = (int64_t) key * Hkv + hk;
                ((uint4 *) (sm_ek + j * D))[v4] = bnkv_e8_deq8_mode<kKMode>(lb.k_q4, lb.k_qh, row, D, v4, lb.k_sc[row]);
                ((uint4 *) (sm_ev + j * D))[v4] = bnkv_e8_deq8_mode<kVMode>(lb.v_q4, lb.v_qh, row, D, v4, lb.v_sc[row]);
            }
        }
        if constexpr (!IS_ZH) {
            for (int idx = threadIdx.x; idx < n_cur * kVecPerRow; idx += kThreads) {
                const int j = idx / kVecPerRow, v4 = idx % kVecPerRow;
                const int cs = sm_cslot[j];
                if (cs < 0 || (IS_ULTRA && cs >= kBnkvCacheBase)) {
                    const int key = bnkv_sparse_cell(k0 + j, sl, ns, ratio, tail_start, has_tail);
                    const int64_t row = (int64_t) key * Hkv + hk;
                    ((uint4 *) (sm_k + j * kRowBytes))[v4] = ((const uint4 *) (lb.k_q4 + row * kRowBytes))[v4];
                }
            }
            for (int idx = threadIdx.x; idx < n_cur * kVVec; idx += kThreads) {
                const int j = idx / kVVec, v4 = idx % kVVec;
                const int cs = sm_cslot[j];
                if (cs < 0 || (IS_ULTRA && cs >= kBnkvCacheBase)) {
                    const int key = bnkv_sparse_cell(k0 + j, sl, ns, ratio, tail_start, has_tail);
                    const int64_t row = (int64_t) key * Hkv + hk;
                    ((uint4 *) (sm_v + j * kVBytes))[v4] = ((const uint4 *) (lb.v_q4 + row * kVBytes))[v4];
                }
            }
        }
        __syncthreads();

        for (int j = 0; j < n_cur; ++j) {
            const int cs = sm_cslot[j];
            const bool use_f16 = IS_ZH || (cs >= 0 && (!IS_ULTRA || cs < kBnkvCacheBase));
            float s;
            if (use_f16) {
                float ek[E];
                load_f16_lane<E>(sm_ek + j * D, ek);
                float dot = 0.f;
#pragma unroll
                for (int i = 0; i < E; ++i) dot += qv[i] * ek[i];
                s = bnkv_wsum(dot) * scale + qmu;
            } else if (IS_ULTRA && cs >= kBnkvCacheBase) {
                float ek[E], rk[E];
                load_q4_deq_lane<E>(sm_k + j * kRowBytes, sm_ksc[j], ek, my_lvl);
                const int64_t cold_row = (int64_t) (cs - kBnkvCacheBase) * Hkv + hk;
                bnkv_load_q8res_lane<E>(lb.cache_rk + cold_row * D, __half2float(lb.cache_rk_sc[cold_row]), rk);
                float dot = 0.f;
#pragma unroll
                for (int i = 0; i < E; ++i) dot += qv[i] * (ek[i] + rk[i]);
                s = bnkv_wsum(dot) * scale + qmu;
            } else {
                const float dot = bnkv_wsum(bnkv_dot_q4_lane<E>(sm_k + j * kRowBytes, qv, my_lvl));
                s = dot * sm_ksc[j] * scale + qmu;
            }
            if constexpr (!IS_ZH) {
                if (lane == 0 && k0 + j < kBnkvSparseScoreCap)
                    sc.sp_scores[th * kBnkvSparseScoreCap + (k0 + j)] = (cs >= 0) ? -FLT_MAX : s;
            }
            const float mn = fmaxf(m, s);
            const float c = (m == -FLT_MAX) ? 0.f : __expf(m - mn);
            const float p = __expf(s - mn);
            l = l * c + p;
            if (c != 1.f) {
#pragma unroll
                for (int i = 0; i < E; ++i) acc[i] *= c;
            }
            if (use_f16) {
                float ev[E];
                load_f16_lane<E>(sm_ev + j * D, ev);
#pragma unroll
                for (int i = 0; i < E; ++i) acc[i] += p * ev[i];
            } else if (IS_ULTRA && cs >= kBnkvCacheBase) {
                float ev[E], rv[E];
                if constexpr (IS_V3) bnkv_load_q3_deq_lane<E>(sm_v + j * kVBytes, sm_vsc[j], ev, my_lvl3);
                else load_q4_deq_lane<E>(sm_v + j * kVBytes, sm_vsc[j], ev, my_lvl);
                const int64_t cold_row = (int64_t) (cs - kBnkvCacheBase) * Hkv + hk;
                bnkv_load_q8res_lane<E>(lb.cache_rv + cold_row * D, __half2float(lb.cache_rv_sc[cold_row]), rv);
#pragma unroll
                for (int i = 0; i < E; ++i) acc[i] += p * (ev[i] + rv[i]);
            } else {
                if constexpr (IS_V3) bnkv_acc_q3_lane<E>(sm_v + j * kVBytes, p * sm_vsc[j], acc, my_lvl3);
                else bnkv_acc_q4_lane<E>(sm_v + j * kVBytes, p * sm_vsc[j], acc, my_lvl);
            }
            m = mn;
        }
    }

    store_f32_lane<E>(sc.part_o + slot_th * D, acc);
    if (lane == 0) {
        sc.part_ml[slot_th * 2] = m;
        sc.part_ml[slot_th * 2 + 1] = l;
    }
}

// ================================================================================================
// PART 2: DENSE PASS 1 + FILTER + MISS-ONLY COLLECTOR (Inkling D=128 & General D=128/256)
// ================================================================================================

// Dense TC Pass 1 (D=128, T > 1) with zero-branch fast path for all-miss tiles (sm_mm == 0xffffffffu)!
template <int G_BLK, int H_SPLIT, bool HAS_BIAS, int FMT>
__global__ void __launch_bounds__(32 * G_BLK, (G_BLK <= 3) ? 4 : ((G_BLK <= 4) ? 3 : ((G_BLK >= 16) ? 1 : 2)))
bnkv_pass1_tc128_k(const float * __restrict__ q, BnkvLayerBuf lb, BnkvScratch sc, int T, int H, int Hkv,
                   const int * __restrict__ pos0_dev, int pos0_val, float scale, int nsplit, BnkvBias bias) {
    constexpr bool IS_ZH = (FMT == BNKV_FMT_E8_64 || FMT == BNKV_FMT_E8_4532);
    constexpr bool IS_ULTRA = (FMT == BNKV_FMT_ULTRA_44 || FMT == BNKV_FMT_ULTRA_43);
    constexpr bool IS_V3 = (FMT == BNKV_FMT_ULTRA_43);
    constexpr int kKMode = (FMT == BNKV_FMT_E8_64) ? 64 : 45;
    constexpr int kVMode = (FMT == BNKV_FMT_E8_64) ? 64 : 324;
    constexpr int kD = 128, kRows = 8, kKeys = 32, kKS = kD + 8;
    constexpr int kThreads = 32 * G_BLK;

    __shared__ __align__(16) half ks[kKeys * kKS];       // 8,704 B
    __shared__ __align__(16) half vs[kKeys * kKS];       // 8,704 B
    __shared__ __align__(16) half ps[G_BLK][kRows * kKeys];
    __shared__ half2 sm_lut[256];                        // Q4_HOST / ULTRA only
    __shared__ half2 sm_lut3[64];                        // ULTRA_43 V3 only
    __shared__ int sm_cslot[kKeys];
    __shared__ uint32_t sm_mm;
    __shared__ float sm_qmu[G_BLK][kRows];
    __shared__ float sm_qscale[G_BLK][kRows];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int r0 = blockIdx.x * kRows;
    const int hk = blockIdx.y / H_SPLIT;
    const int hsub = blockIdx.y % H_SPLIT;
    const int h = (hk * H_SPLIT + hsub) * G_BLK + warp;
    const int split = blockIdx.z;

    if (split == 0 && blockIdx.x == 0 && hsub == 0 && warp == 0 && lane == 0) {
        if constexpr (!IS_ZH) sc.active_cnt[hk] = 0;
        sc.miss_cnt[hk] = 0;
    }

    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * kD;
    const float sc2 = scale * kLog2e;
    {
        float muk[4], ibwk[4];
        load_f32_lane<4>(lb.mu_k + (int64_t) hk * kD, muk);
        if constexpr (IS_ZH) {
            if (lb.bw_k) {
                load_f32_lane<4>(lb.bw_k + (int64_t) hk * kD, ibwk);
#pragma unroll
                for (int i = 0; i < 4; ++i) ibwk[i] = __frcp_rn(ibwk[i]);
            }
        }
        const int n_rows = min(kRows, T - r0);
        for (int rr = 0; rr < n_rows; ++rr) {
            const int row = r0 + rr;
            const int64_t th = (int64_t) row * H + h;
            float qv[4];
            load_f32_lane<4>(q + (int64_t) row * ldq + (int64_t) h * kD, qv);
            float qmu = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) qmu += qv[i] * muk[i];
            qmu = bnkv_wsum(qmu) * scale;
            if constexpr (IS_ZH) {
                if (lb.bw_k) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) qv[i] *= ibwk[i];
                }
            }
            bnkv_rht_fwd<4>(qv);
            float amax = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(qv[i]));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const int e = amax > 0.f ? (int) ((__float_as_uint(amax) >> 23) & 0xffu) - 127 : 0;
            const float up = ldexpf(1.f, 8 - e);
            if (lane == 0) {
                sm_qmu[warp][rr] = qmu * kLog2e;
                sm_qscale[warp][rr] = sc2 / up;
                if (split == 0) sc.q_dot_mu[th] = qmu;
            }
            if (split == 0) store_f32_lane<4>(sc.q_rot + th * kD, qv);
            float qv_up[4] = {qv[0] * up, qv[1] * up, qv[2] * up, qv[3] * up};
            const int qslot = warp * kRows + rr;
            half * qdst = (qslot < 32) ? (ks + qslot * kD) : (vs + (qslot - 32) * kD);
            store_f16_lane<4>(qdst, qv_up);
        }
    }
    if constexpr (!IS_ZH) {
        for (int b = threadIdx.x; b < 256; b += kThreads) {
            sm_lut[b] = __floats2half2_rn(kBnkvLm4Levels[b & 0xfu], kBnkvLm4Levels[(b >> 4) & 0xfu]);
        }
        if constexpr (IS_V3) {
            for (int b = threadIdx.x; b < 64; b += kThreads) {
                sm_lut3[b] = __floats2half2_rn(kBnkvLm3Levels[b & 7u], kBnkvLm3Levels[(b >> 3) & 7u]);
            }
        }
    }
    __syncthreads();

    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int last_row = min(T - 1, r0 + kRows - 1);
    const int qpos_end = pos0 + last_row;
    const int qpos_all = pos0 + T - 1;
    const int n_tiles = (qpos_end + 1 + kKeys - 1) / kKeys;
    const int t_per = (n_tiles + nsplit - 1) / nsplit;
    const int tbeg = split * t_per;
    const int tend = min(n_tiles, tbeg + t_per);

    if (tbeg >= tend) {
        if (lane < kRows) {
            const int row = r0 + lane;
            if (row < T) {
                const int64_t slot_th = ((int64_t) split * T + row) * H + h;
                sc.part_ml[slot_th * 2] = -FLT_MAX;
                sc.part_ml[slot_th * 2 + 1] = 0.f;
            }
        }
        return;
    }

    const int my_rr = min(j, T - 1 - r0);
    uint32_t qa[16];
    {
        const int qslot = warp * kRows + my_rr;
        const half * qr = ((qslot < 32) ? (ks + qslot * kD) : (vs + (qslot - 32) * kD)) + qp * 32;
        const uint4 * q4 = (const uint4 *) qr;
#pragma unroll
        for (int i = 0; i < 4; ++i) ((uint4 *) qa)[i] = q4[i];
    }

    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;
    const int row0 = r0 + crow0, row1 = r0 + crow1;
    const bool r0_ok = (row0 < T), r1_ok = (row1 < T);
    const int qpos0 = pos0 + min(row0, T - 1), qpos1 = pos0 + min(row1, T - 1);
    const float qmu0 = r0_ok ? sm_qmu[warp][crow0] : 0.f;
    const float qmu1 = r1_ok ? sm_qmu[warp][crow1] : 0.f;
    const float qf0 = r0_ok ? sm_qscale[warp][crow0] : 0.f;
    const float qf1 = r1_ok ? sm_qscale[warp][crow1] : 0.f;

    const float * tab0 = nullptr, * tab1 = nullptr;
    float fb0 = 0.f, fb1 = 0.f;
    int far_end = 0;
    if constexpr (HAS_BIAS) {
        tab0 = r0_ok ? (bias.table + ((int64_t) row0 * H + h) * (bias.extent + 1)) : nullptr;
        tab1 = r1_ok ? (bias.table + ((int64_t) row1 * H + h) * (bias.extent + 1)) : nullptr;
        fb0 = tab0 ? tab0[bias.extent] : 0.f;
        fb1 = tab1 ? tab1[bias.extent] : 0.f;
        far_end = pos0 + r0 - bias.extent + 1;
    }

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.f, l1 = 0.f;
    float o[4][8];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[n][i] = 0.f;

    for (int tile = tbeg; tile < tend; ++tile) {
        const int k0 = tile * kKeys;
        __syncthreads();
        if (warp == 0) {
            const int kk = k0 + lane;
            const int cs = (kk <= qpos_all) ? bnkv_cache_probe(lb, hk, kk) : -1;
            sm_cslot[lane] = cs;
            const uint32_t mm = __ballot_sync(0xffffffffu, (kk <= qpos_all) && (cs < 0));
            if (lane == 0) {
                sm_mm = mm;
                if constexpr (!IS_ZH) {
                    if (hsub == 0 && blockIdx.x == 0) sc.tile_miss_mask[(int64_t) hk * sc.max_tiles + tile] = mm;
                }
            }
        }
        __syncthreads();
        const uint32_t mm = sm_mm;
        if (mm == 0xffffffffu) {
            // Fast path: 100% compressed cold tile (zero cache-branch overhead at 128K-1M context!)
            for (int idx = threadIdx.x; idx < kKeys * 16; idx += kThreads) {
                const int key = idx >> 4, c8 = idx & 15;
                const int64_t krow = (int64_t) (k0 + key) * Hkv + hk;
                uint4 uk, uv;
                if constexpr (IS_ZH) {
                    uk = bnkv_e8_deq8_mode<kKMode>(lb.k_q4, lb.k_qh, krow, kD, c8, lb.k_sc[krow]);
                    uv = bnkv_e8_deq8_mode<kVMode>(lb.v_q4, lb.v_qh, krow, kD, c8, lb.v_sc[krow]);
                } else {
                    const uint32_t pk = ((const uint32_t *) (lb.k_q4 + krow * 64))[c8];
                    const half2 ksc2 = __half2half2(lb.k_sc[krow]);
                    const half2 vsc2 = __half2half2(lb.v_sc[krow]);
                    half2 * hk2 = (half2 *) &uk;
                    hk2[0] = __hmul2(sm_lut[pk & 0xffu], ksc2);
                    hk2[1] = __hmul2(sm_lut[(pk >> 8) & 0xffu], ksc2);
                    hk2[2] = __hmul2(sm_lut[(pk >> 16) & 0xffu], ksc2);
                    hk2[3] = __hmul2(sm_lut[(pk >> 24) & 0xffu], ksc2);
                    if constexpr (IS_V3) {
                        uv = bnkv_deq_v3_8(lb.v_q4 + krow * 48, kD, c8, vsc2, sm_lut3);
                    } else {
                        const uint32_t pv = ((const uint32_t *) (lb.v_q4 + krow * 64))[c8];
                        half2 * hv2 = (half2 *) &uv;
                        hv2[0] = __hmul2(sm_lut[pv & 0xffu], vsc2);
                        hv2[1] = __hmul2(sm_lut[(pv >> 8) & 0xffu], vsc2);
                        hv2[2] = __hmul2(sm_lut[(pv >> 16) & 0xffu], vsc2);
                        hv2[3] = __hmul2(sm_lut[(pv >> 24) & 0xffu], vsc2);
                    }
                }
                *(uint4 *) (ks + key * kKS + c8 * 8) = uk;
                *(uint4 *) (vs + key * kKS + c8 * 8) = uv;
            }
        } else {
            for (int idx = threadIdx.x; idx < kKeys * 16; idx += kThreads) {
                const int key = idx >> 4, c8 = idx & 15;
                const int kk = min(k0 + key, qpos_end);
                const int cs = sm_cslot[key];
                uint4 uk, uv;
                if (cs >= 0 && (!IS_ULTRA || cs < kBnkvCacheBase)) {
                    const int64_t kv_row = (int64_t) cs * Hkv + hk;
                    uk = ((const uint4 *) (lb.cache_k + kv_row * kD))[c8];
                    uv = ((const uint4 *) (lb.cache_v + kv_row * kD))[c8];
                } else if constexpr (IS_ZH) {
                    const int64_t krow = (int64_t) kk * Hkv + hk;
                    uk = bnkv_e8_deq8_mode<kKMode>(lb.k_q4, lb.k_qh, krow, kD, c8, lb.k_sc[krow]);
                    uv = bnkv_e8_deq8_mode<kVMode>(lb.v_q4, lb.v_qh, krow, kD, c8, lb.v_sc[krow]);
                } else {
                    const int64_t krow = (int64_t) kk * Hkv + hk;
                    const uint32_t pk = ((const uint32_t *) (lb.k_q4 + krow * 64))[c8];
                    const half2 ksc2 = __half2half2(lb.k_sc[krow]);
                    const half2 vsc2 = __half2half2(lb.v_sc[krow]);
                    half2 * hk2 = (half2 *) &uk;
                    hk2[0] = __hmul2(sm_lut[pk & 0xffu], ksc2);
                    hk2[1] = __hmul2(sm_lut[(pk >> 8) & 0xffu], ksc2);
                    hk2[2] = __hmul2(sm_lut[(pk >> 16) & 0xffu], ksc2);
                    hk2[3] = __hmul2(sm_lut[(pk >> 24) & 0xffu], ksc2);
                    if constexpr (IS_V3) {
                        uv = bnkv_deq_v3_8(lb.v_q4 + krow * 48, kD, c8, vsc2, sm_lut3);
                    } else {
                        const uint32_t pv = ((const uint32_t *) (lb.v_q4 + krow * 64))[c8];
                        half2 * hv2 = (half2 *) &uv;
                        hv2[0] = __hmul2(sm_lut[pv & 0xffu], vsc2);
                        hv2[1] = __hmul2(sm_lut[(pv >> 8) & 0xffu], vsc2);
                        hv2[2] = __hmul2(sm_lut[(pv >> 16) & 0xffu], vsc2);
                        hv2[3] = __hmul2(sm_lut[(pv >> 24) & 0xffu], vsc2);
                    }
                    if constexpr (IS_ULTRA) {
                        if (cs >= kBnkvCacheBase) {
                            const int64_t cold_row = (int64_t) (cs - kBnkvCacheBase) * Hkv + hk;
                            const uint2 rkq = ((const uint2 *) (lb.cache_rk + cold_row * kD))[c8];
                            const uint2 rvq = ((const uint2 *) (lb.cache_rv + cold_row * kD))[c8];
                            uk = bnkv_q8res_add8(uk, rkq, __half2half2(lb.cache_rk_sc[cold_row]));
                            uv = bnkv_q8res_add8(uv, rvq, __half2half2(lb.cache_rv_sc[cold_row]));
                        }
                    }
                }
                *(uint4 *) (ks + key * kKS + c8 * 8) = uk;
                *(uint4 *) (vs + key * kKS + c8 * 8) = uv;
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
                s[st][i] = s[st][i] * ((i & 2) ? qf1 : qf0) + ((i & 2) ? qmu1 : qmu0);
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

        const bool need_mask = (k0 + kKeys > pos0 + r0 + 1);
        if (need_mask) {
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key = k0 + st * 8 + (i & 4) + (lane & 2) + (i & 1);
                    const int qend = (i & 2) ? qpos1 : qpos0;
                    if (key > qend) s[st][i] = -FLT_MAX;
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

        float tmq0, tmq1;
        if (mm == 0xffffffffu) {
            tmq0 = tm0; tmq1 = tm1;
        } else if (mm == 0u) {
            tmq0 = -FLT_MAX; tmq1 = -FLT_MAX;
        } else {
            tmq0 = -FLT_MAX; tmq1 = -FLT_MAX;
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int kl = st * 8 + (i & 4) + (lane & 2) + (i & 1);
                    if ((mm >> kl) & 1u) {
                        if (i & 2) tmq1 = fmaxf(tmq1, s[st][i]); else tmq0 = fmaxf(tmq0, s[st][i]);
                    }
                }
            tmq0 = fmaxf(tmq0, __shfl_xor_sync(0xffffffff, tmq0, 2));
            tmq1 = fmaxf(tmq1, __shfl_xor_sync(0xffffffff, tmq1, 2));
        }

        if constexpr (!IS_ZH) {
            if (qp == 0 && (lane & 2) == 0) {
                half * tbase_m = sc.tile_max + (int64_t) tile * T * H;
                if (r0_ok) tbase_m[(int64_t) row0 * H + h] = (tmq0 == -FLT_MAX) ? __float2half_rn(-65504.f) : bnkv_f2h(tmq0 * kLn2 + 0.05f);
                if (r1_ok) tbase_m[(int64_t) row1 * H + h] = (tmq1 == -FLT_MAX) ? __float2half_rn(-65504.f) : bnkv_f2h(tmq1 * kLn2 + 0.05f);
            }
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
            const bool track_loc = IS_ZH && (lb.cache_cold_sets > 0) && (lb.cache_stamp != nullptr) &&
                                   (k0 + kKeys > qpos_all - kBnkvLocal);
            const float il0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
            const float il1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool r1 = (i & 2) != 0;
                    const int rr = r1 ? crow1 : crow0, key = st * 8 + (i & 4) + (lane & 2) + (i & 1);
                    ps[warp][rr * kKeys + key] = __float2half_rn(s[st][i]);
                    if constexpr (IS_ZH) {
                        if (track_loc) {
                            const int cs = sm_cslot[key];
                            if (cs >= kBnkvSinks && cs < kBnkvCacheBase) {
                                const float pl = s[st][i] * (r1 ? il1 : il0);
                                if (pl >= 0.002f)
                                    atomicMax(&lb.cache_stamp[(int64_t) hk * lb.cache_cap + cs], __float_as_uint(pl));
                            }
                        }
                    }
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
        if (row >= T) continue;
        const int64_t slot_th = ((int64_t) split * T + row) * H + h;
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

template <int E, int G_BLK, int H_SPLIT, int FMT, typename CutlassTag = cutlass_tag_t<E == 8>>
__global__ void __launch_bounds__(32 * G_BLK)
bnkv_pass1_scalar_k(const float * __restrict__ q, BnkvLayerBuf lb, BnkvScratch sc, int T, int H, int Hkv,
                    const int * __restrict__ pos0_dev, int pos0_val, float scale, int nsplit, BnkvBias bias) {
    constexpr bool IS_ZH = (FMT == BNKV_FMT_E8_64 || FMT == BNKV_FMT_E8_4532);
    constexpr bool IS_ULTRA = (FMT == BNKV_FMT_ULTRA_44 || FMT == BNKV_FMT_ULTRA_43);
    constexpr bool IS_V3 = (FMT == BNKV_FMT_ULTRA_43);
    constexpr int kKMode = (FMT == BNKV_FMT_E8_64) ? 64 : 45;
    constexpr int kVMode = (FMT == BNKV_FMT_E8_64) ? 64 : 324;
    constexpr int D = 32 * E;
    constexpr int kRowBytes = D / 2;
    constexpr int kVBytes = IS_V3 ? ((3 * D) / 8) : kRowBytes;
    constexpr int kThreads = 32 * G_BLK;
    constexpr int kVecPerRow = kRowBytes / 16;
    constexpr int kVVec = kVBytes / 16;
    constexpr int kF16Vec = (D * 2) / 16;

    __shared__ __align__(16) uint8_t sm_k[kBnkvTile * kRowBytes];
    __shared__ __align__(16) uint8_t sm_v[kBnkvTile * kRowBytes];
    __shared__ __align__(16) half sm_ek[kBnkvTile * D];
    __shared__ __align__(16) half sm_ev[kBnkvTile * D];
    __shared__ float sm_ksc[kBnkvTile], sm_vsc[kBnkvTile];
    __shared__ int sm_cslot[kBnkvTile];

    const int t = blockIdx.x;
    const int hk = blockIdx.y / H_SPLIT;
    const int hsub = blockIdx.y % H_SPLIT;
    const int split = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = (hk * H_SPLIT + hsub) * G_BLK + warp;
    const int64_t th = (int64_t) t * H + h;
    const int64_t slot_th = (int64_t) split * T * H + th;
    const int64_t ldq = bias.ldq ? bias.ldq : (int64_t) H * D;

    float qv[E], muk[E];
    load_f32_lane<E>(q + (int64_t) t * ldq + (int64_t) h * D, qv);
    load_f32_lane<E>(lb.mu_k + (int64_t) hk * D, muk);
    float qmu = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) qmu += qv[i] * muk[i];
    qmu = bnkv_wsum(qmu) * scale;
    if constexpr (IS_ZH) {
        if (lb.bw_k) {
            float bk[E];
            load_f32_lane<E>(lb.bw_k + (int64_t) hk * D, bk);
#pragma unroll
            for (int i = 0; i < E; ++i) qv[i] *= __frcp_rn(bk[i]);
        }
    }
    bnkv_rht_fwd<E>(qv);
    if (split == 0) {
        if (lane == 0) sc.q_dot_mu[th] = qmu;
        store_f32_lane<E>(sc.q_rot + th * D, qv);
        if (t == 0 && hsub == 0 && warp == 0 && lane == 0) {
            if constexpr (!IS_ZH) sc.active_cnt[hk] = 0;
            sc.miss_cnt[hk] = 0;
        }
    }

    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos = pos0 + t;
    const int qpos_all = pos0 + T - 1;
    const int n_tiles = (qpos_all + 1 + kBnkvTile - 1) / kBnkvTile;
    const int t_per = (n_tiles + nsplit - 1) / nsplit;
    const int tbeg = split * t_per;
    const int tend = min(n_tiles, tbeg + t_per);

    if (tbeg >= tend) {
        if (lane == 0) {
            sc.part_ml[slot_th * 2] = -FLT_MAX;
            sc.part_ml[slot_th * 2 + 1] = 0.f;
        }
        return;
    }

    float acc[E];
#pragma unroll
    for (int i = 0; i < E; ++i) acc[i] = 0.f;
    float m = -FLT_MAX, l = 0.f;
    const float my_lvl = bnkv_lm4_init_lane();
    const float my_lvl3 = bnkv_lm3_init_lane();

    for (int tile = tbeg; tile < tend; ++tile) {
        const int k0 = tile * kBnkvTile;
        const int n_cur = min(kBnkvTile, qpos_all + 1 - k0);
        __syncthreads();
        if (warp == 0) {
            const int kk = k0 + lane;
            const int cs = (kk <= qpos_all) ? bnkv_cache_probe(lb, hk, kk) : -1;
            sm_cslot[lane] = cs;
            const uint32_t miss_mask = __ballot_sync(0xffffffffu, (kk <= qpos_all) && (cs < 0));
            if constexpr (!IS_ZH) {
                if (lane == 0 && hsub == 0 && t == 0)
                    sc.tile_miss_mask[(int64_t) hk * sc.max_tiles + tile] = miss_mask;
            }
        }
        if (threadIdx.x < n_cur) {
            const int64_t row = (int64_t) (k0 + threadIdx.x) * Hkv + hk;
            sm_ksc[threadIdx.x] = __half2float(lb.k_sc[row]);
            sm_vsc[threadIdx.x] = __half2float(lb.v_sc[row]);
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_cur * kF16Vec; idx += kThreads) {
            const int j = idx / kF16Vec, v4 = idx % kF16Vec;
            const int cs = sm_cslot[j];
            if (cs >= 0 && (!IS_ULTRA || cs < kBnkvCacheBase)) {
                const int64_t kv_row = (int64_t) cs * Hkv + hk;
                ((uint4 *) (sm_ek + j * D))[v4] = ((const uint4 *) (lb.cache_k + kv_row * D))[v4];
                ((uint4 *) (sm_ev + j * D))[v4] = ((const uint4 *) (lb.cache_v + kv_row * D))[v4];
            } else if constexpr (IS_ZH) {
                const int64_t row = (int64_t) (k0 + j) * Hkv + hk;
                ((uint4 *) (sm_ek + j * D))[v4] = bnkv_e8_deq8_mode<kKMode>(lb.k_q4, lb.k_qh, row, D, v4, lb.k_sc[row]);
                ((uint4 *) (sm_ev + j * D))[v4] = bnkv_e8_deq8_mode<kVMode>(lb.v_q4, lb.v_qh, row, D, v4, lb.v_sc[row]);
            }
        }
        if constexpr (!IS_ZH) {
            for (int idx = threadIdx.x; idx < n_cur * kVecPerRow; idx += kThreads) {
                const int j = idx / kVecPerRow, v4 = idx % kVecPerRow;
                const int cs = sm_cslot[j];
                if (cs < 0 || (IS_ULTRA && cs >= kBnkvCacheBase)) {
                    const int64_t row = (int64_t) (k0 + j) * Hkv + hk;
                    ((uint4 *) (sm_k + j * kRowBytes))[v4] = ((const uint4 *) (lb.k_q4 + row * kRowBytes))[v4];
                }
            }
            for (int idx = threadIdx.x; idx < n_cur * kVVec; idx += kThreads) {
                const int j = idx / kVVec, v4 = idx % kVVec;
                const int cs = sm_cslot[j];
                if (cs < 0 || (IS_ULTRA && cs >= kBnkvCacheBase)) {
                    const int64_t row = (int64_t) (k0 + j) * Hkv + hk;
                    ((uint4 *) (sm_v + j * kVBytes))[v4] = ((const uint4 *) (lb.v_q4 + row * kVBytes))[v4];
                }
            }
        }
        __syncthreads();

        float tile_mq = -FLT_MAX;
        const int n_t = min(n_cur, max(0, qpos + 1 - k0));
        for (int j = 0; j < n_t; ++j) {
            const int cs = sm_cslot[j];
            const bool use_f16 = IS_ZH || (cs >= 0 && (!IS_ULTRA || cs < kBnkvCacheBase));
            float s;
            if (use_f16) {
                float ek[E];
                load_f16_lane<E>(sm_ek + j * D, ek);
                float dot = 0.f;
#pragma unroll
                for (int i = 0; i < E; ++i) dot += qv[i] * ek[i];
                s = bnkv_wsum(dot) * scale + qmu;
            } else if (IS_ULTRA && cs >= kBnkvCacheBase) {
                float ek[E], rk[E];
                load_q4_deq_lane<E>(sm_k + j * kRowBytes, sm_ksc[j], ek, my_lvl);
                const int64_t cold_row = (int64_t) (cs - kBnkvCacheBase) * Hkv + hk;
                bnkv_load_q8res_lane<E>(lb.cache_rk + cold_row * D, __half2float(lb.cache_rk_sc[cold_row]), rk);
                float dot = 0.f;
#pragma unroll
                for (int i = 0; i < E; ++i) dot += qv[i] * (ek[i] + rk[i]);
                s = bnkv_wsum(dot) * scale + qmu;
            } else {
                const float dot = bnkv_wsum(bnkv_dot_q4_lane<E>(sm_k + j * kRowBytes, qv, my_lvl));
                s = dot * sm_ksc[j] * scale + qmu;
            }
            if (bias.table) {
                const int d = min(qpos - (k0 + j), bias.extent);
                s += bias.table[th * (bias.extent + 1) + d] * kLn2;
            }
            if (cs < 0) tile_mq = fmaxf(tile_mq, s);
            const float mn = fmaxf(m, s);
            const float c = (m == -FLT_MAX) ? 0.f : __expf(m - mn);
            const float p = __expf(s - mn);
            l = l * c + p;
            if (c != 1.f) {
#pragma unroll
                for (int i = 0; i < E; ++i) acc[i] *= c;
            }
            if (use_f16) {
                float ev[E];
                load_f16_lane<E>(sm_ev + j * D, ev);
#pragma unroll
                for (int i = 0; i < E; ++i) acc[i] += p * ev[i];
            } else if (IS_ULTRA && cs >= kBnkvCacheBase) {
                float ev[E], rv[E];
                if constexpr (IS_V3) bnkv_load_q3_deq_lane<E>(sm_v + j * kVBytes, sm_vsc[j], ev, my_lvl3);
                else load_q4_deq_lane<E>(sm_v + j * kVBytes, sm_vsc[j], ev, my_lvl);
                const int64_t cold_row = (int64_t) (cs - kBnkvCacheBase) * Hkv + hk;
                bnkv_load_q8res_lane<E>(lb.cache_rv + cold_row * D, __half2float(lb.cache_rv_sc[cold_row]), rv);
#pragma unroll
                for (int i = 0; i < E; ++i) acc[i] += p * (ev[i] + rv[i]);
            } else {
                if constexpr (IS_V3) bnkv_acc_q3_lane<E>(sm_v + j * kVBytes, p * sm_vsc[j], acc, my_lvl3);
                else bnkv_acc_q4_lane<E>(sm_v + j * kVBytes, p * sm_vsc[j], acc, my_lvl);
            }
            m = mn;
            if constexpr (IS_ZH) {
                if (lane == 0 && lb.cache_cold_sets > 0 && lb.cache_stamp && cs >= kBnkvSinks && cs < kBnkvCacheBase && l > 0.f) {
                    const float pl = p / l;
                    if (pl >= 0.002f)
                        atomicMax(&lb.cache_stamp[(int64_t) hk * lb.cache_cap + cs], __float_as_uint(pl));
                }
            }
        }
        if constexpr (!IS_ZH) {
            if (lane == 0)
                sc.tile_max[((int64_t) tile * T + t) * H + h] =
                    (tile_mq == -FLT_MAX) ? __float2half_rn(-65504.f) : bnkv_f2h(tile_mq + 0.05f);
        }
    }

    store_f32_lane<E>(sc.part_o + slot_th * D, acc);
    if (lane == 0) {
        sc.part_ml[slot_th * 2] = m;
        sc.part_ml[slot_th * 2 + 1] = l;
    }
}

__global__ void bnkv_filter_tiles_k(BnkvScratch sc, int T, int H, int Hkv, const int * __restrict__ pos0_dev,
                                    int pos0_val, float tau) {
    __shared__ float sm_thr[16 * 16];
    const int hk = blockIdx.y;
    const int G = H / Hkv;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos_max = pos0 + T - 1;
    const int n_tiles = (qpos_max + 1 + kBnkvTile - 1) / kBnkvTile;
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
        const int k0 = tile * kBnkvTile;
        const half * tbase = sc.tile_max + (int64_t) tile * T * H + hk * G;
        uint32_t gmask = 0u;
        for (int idx = lane; idx < TG; idx += 32) {
            const int t = idx / G, g = idx % G;
            if (k0 <= pos0 + t) {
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

// Volta Tensor-Core Dense Cold-Miss Collector (D=128, T <= 8): 10x faster than scalar on Inkling!
template <int G_BLK>
__global__ void __launch_bounds__(32 * G_BLK)
bnkv_dense_collect_tc128_k(BnkvLayerBuf lb, BnkvScratch sc, int T, int H, int Hkv,
                           const int * __restrict__ pos0_dev, int pos0_val, float scale, float tau, BnkvBias bias) {
    constexpr int kD = 128, kRows = 8, kKeys = 32, kKS = kD + 8;
    constexpr int kThreads = 32 * G_BLK;

    const int hk = blockIdx.y;
    const int n_act = min(sc.active_cnt[hk], sc.max_tiles);
    if (n_act <= 0) return;

    __shared__ __align__(16) half ks[kKeys * kKS];
    __shared__ uint32_t sm_tmask[kKeys];
    __shared__ float sm_thr[kRows * 16];
    __shared__ half2 sm_lut[256];

    for (int b = threadIdx.x; b < 256; b += kThreads)
        sm_lut[b] = __floats2half2_rn(kBnkvLm4Levels[b & 0xfu], kBnkvLm4Levels[(b >> 4) & 0xfu]);

    const int G = H / Hkv;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos_all = pos0 + T - 1;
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
    const int qend0 = pos0 + min(crow0, T - 1), qend1 = pos0 + min(crow1, T - 1);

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
    const uint32_t * tile_mm = sc.tile_miss_mask + (int64_t) hk * sc.max_tiles;

    for (int ai = blockIdx.x; ai < n_act; ai += gridDim.x) {
        const int tile = act_tiles[ai];
        const uint32_t gmask = act_mask[ai];
        const uint32_t mm = tile_mm[tile];
        if (mm == 0u) continue;
        const int k0 = tile * kKeys;
        const int n_cur = min(kKeys, qpos_all + 1 - k0);
        __syncthreads();
        for (int idx = threadIdx.x; idx < kKeys * 16; idx += kThreads) {
            const int key = idx >> 4, c8 = idx & 15;
            const int kk = min(k0 + key, qpos_all);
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
        if (threadIdx.x < kKeys) sm_tmask[threadIdx.x] = 0u;
        __syncthreads();

        auto score_head = [&](int h_local, const uint32_t (&qa)[16], float qmu0, float qmu1, float thr0, float thr1) {
            const int h_abs = hk * G + h_local;
            const uint32_t hbit = 1u << (16 + h_local);
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                if (((mm >> (st * 8)) & 0xffu) == 0u) continue;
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
                        const int kl = st * 8 + (i & 4) + (lane & 2) + (i & 1);
                        const int key = k0 + kl;
                        const int qend = r1 ? qend1 : qend0;
                        if (rr < T && key <= qend && ((mm >> kl) & 1u)) {
                            float sc_val = s[i] + (r1 ? qmu1 : qmu0);
                            if (bias.table) {
                                const int d = min((pos0 + rr) - key, bias.extent);
                                sc_val += bias.table[((int64_t) rr * H + h_abs) * (bias.extent + 1) + d] * kLn2;
                            }
                            if (sc_val + 0.05f > (r1 ? thr1 : thr0))
                                atomicOr(&sm_tmask[kl], (1u << rr) | hbit);
                        }
                    }
                }
            }
        };

        if (gmask & (1u << warp)) score_head(warp, qa0, qmu0_a, qmu1_a, thr0_a, thr1_a);
        if (has_h1 && (gmask & (1u << (warp + G_BLK)))) score_head(warp + G_BLK, qa1, qmu0_b, qmu1_b, thr0_b, thr1_b);
        __syncthreads();
        if (threadIdx.x < n_cur && sm_tmask[threadIdx.x]) {
            const int slot = atomicAdd(&sc.miss_cnt[hk], 1);
            if (slot < kBnkvMaxRef) {
                const int64_t off = (int64_t) hk * kBnkvMaxRef + slot;
                sc.miss_tok[off] = k0 + threadIdx.x;
                sc.miss_tmask[off] = sm_tmask[threadIdx.x];
            }
        }
    }
}

// 80-SM Parallel Dense Cold-Miss Collector (Fallback for D=256 or T > 8)
template <int E, int G_BLK>
__global__ void __launch_bounds__(32 * G_BLK)
bnkv_dense_collect_misses_k(BnkvLayerBuf lb, BnkvScratch sc, int T, int H, int Hkv,
                            const int * __restrict__ pos0_dev, int pos0_val, float scale, float tau, BnkvBias bias) {
    constexpr int D = 32 * E;
    constexpr int kRowBytes = D / 2;
    constexpr int kThreads = 32 * G_BLK;
    constexpr int kVecPerRow = kRowBytes / 16;

    const int hk = blockIdx.y;
    const int n_act = min(sc.active_cnt[hk], sc.max_tiles);
    if (n_act <= 0) return;

    __shared__ __align__(16) uint8_t sm_k[kBnkvTile * kRowBytes];
    __shared__ float sm_ksc[kBnkvTile];
    __shared__ uint32_t sm_tmask[kBnkvTile];
    __shared__ float sm_thr[16 * 16];

    const int G = H / Hkv;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int qpos_all = pos0 + T - 1;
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
    const uint32_t * tile_mm = sc.tile_miss_mask + (int64_t) hk * sc.max_tiles;

    for (int ai = blockIdx.x; ai < n_act; ai += gridDim.x) {
        const int tile = act_tiles[ai];
        const uint32_t gmask = act_mask[ai];
        const uint32_t mm = tile_mm[tile];
        if (mm == 0u) continue;
        const int k0 = tile * kBnkvTile;
        const int n_cur = min(kBnkvTile, qpos_all + 1 - k0);
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_cur * kVecPerRow; idx += kThreads) {
            const int j = idx / kVecPerRow, v4 = idx % kVecPerRow;
            if ((mm >> j) & 1u) {
                const int64_t row = (int64_t) (k0 + j) * Hkv + hk;
                ((uint4 *) (sm_k + j * kRowBytes))[v4] = ((const uint4 *) (lb.k_q4 + row * kRowBytes))[v4];
            }
        }
        if (threadIdx.x < n_cur) {
            sm_tmask[threadIdx.x] = 0u;
            if ((mm >> threadIdx.x) & 1u) {
                const int64_t row = (int64_t) (k0 + threadIdx.x) * Hkv + hk;
                sm_ksc[threadIdx.x] = __half2float(lb.k_sc[row]);
            }
        }
        __syncthreads();

        for (int t = 0; t < T; ++t) {
            const int qpos = pos0 + t;
            const int n_t = min(n_cur, max(0, qpos + 1 - k0));
            if (n_t <= 0) continue;
            auto check_head = [&](int g_loc) {
                const int64_t th = (int64_t) t * H + hk * G + g_loc;
                float qv[E];
                load_f32_lane<E>(sc.q_rot + th * D, qv);
                const float qmu = sc.q_dot_mu[th];
                const float thr = sm_thr[t * 16 + g_loc];
                uint32_t rem = mm;
                while (rem) {
                    const int j = __ffs(rem) - 1;
                    rem &= (rem - 1u);
                    if (j >= n_t) break;
                    float s = bnkv_wsum(bnkv_dot_q4_lane<E>(sm_k + j * kRowBytes, qv, my_lvl)) * sm_ksc[j] * scale + qmu;
                    if (bias.table) {
                        const int d = min(qpos - (k0 + j), bias.extent);
                        s += bias.table[th * (bias.extent + 1) + d] * kLn2;
                    }
                    if (lane == 0 && s + 0.05f > thr) atomicOr(&sm_tmask[j], (1u << t) | (1u << (16 + g_loc)));
                }
            };
            if (gmask & (1u << warp)) check_head(warp);
            if (has_h1 && (gmask & (1u << (warp + G_BLK)))) check_head(warp + G_BLK);
        }
        __syncthreads();
        if (threadIdx.x < n_cur && sm_tmask[threadIdx.x]) {
            const int slot = atomicAdd(&sc.miss_cnt[hk], 1);
            if (slot < kBnkvMaxRef) {
                const int64_t off = (int64_t) hk * kBnkvMaxRef + slot;
                sc.miss_tok[off] = k0 + threadIdx.x;
                sc.miss_tmask[off] = sm_tmask[threadIdx.x];
            }
        }
    }
}

// ================================================================================================
// DISPATCHERS
// ================================================================================================

template <int E>
void launch_bnkv_decode(const float * q, const BnkvLayerBuf & lb, const float * gate, float * out, int T, int H,
                        int Hkv, const int * pos0_dev, int pos0_val, float scale, const BnkvScratch & sc,
                        cudaStream_t s, ActQ8 * q_out, int q_row0, BnkvBias bias) {
    const float tau = bnkv_tau(lb.format);
    static const int nsplit_env = [] {
        const char * e = std::getenv("BNK_BNKV_SPLITS");
        if (e && e[0]) {
            int v = std::atoi(e);
            if (v >= 1 && v <= kBnkvSplitsMax) return v;
        }
        return 0;
    }();
    const int G = H / Hkv;

    const int fmt = lb.format;
    const bool is_zh = lb.zero_host();

    auto run_g = [&](auto g_blk_c, auto h_split_c) {
        constexpr int GB = decltype(g_blk_c)::value;
        constexpr int HS = decltype(h_split_c)::value;
        constexpr int kTargetCtas = (GB >= 16) ? 80 : ((GB <= 4) ? 192 : 144);
        const int nsplit = nsplit_env > 0 ? nsplit_env : std::max(1, std::min(kBnkvSplitsMax, kTargetCtas / (Hkv * HS)));

        static const bool prof_env = std::getenv("BNK_BNKV_PROFILE") && std::atoi(std::getenv("BNK_BNKV_PROFILE")) != 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool capturing = !(cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone);
        const bool prof = prof_env && !capturing;
        cudaEvent_t ev[7];
        if (prof) { for (int i = 0; i < 7; ++i) cudaEventCreate(&ev[i]); cudaEventRecord(ev[0], s); }

        if constexpr (E == 4) {
            if (T > 1) {
                static bool carve_set[8] = {};
                int dev = 0;
                cudaGetDevice(&dev);
                if (dev >= 0 && dev < 8 && !carve_set[dev]) {
                    const int carve = (GB <= 4) ? 100 : 50;
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, false, BNKV_FMT_Q4_HOST>, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, true, BNKV_FMT_Q4_HOST>, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, false, BNKV_FMT_E8_64>, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, true, BNKV_FMT_E8_64>, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, false, BNKV_FMT_E8_4532>, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, true, BNKV_FMT_E8_4532>, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, false, BNKV_FMT_ULTRA_44>, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, true, BNKV_FMT_ULTRA_44>, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, false, BNKV_FMT_ULTRA_43>, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
                    cudaFuncSetAttribute(bnkv_pass1_tc128_k<GB, HS, true, BNKV_FMT_ULTRA_43>, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
                    carve_set[dev] = true;
                }
                auto launch_tc128 = [&](auto fmt_c) {
                    constexpr int F = decltype(fmt_c)::value;
                    if (bias.table)
                        bnkv_pass1_tc128_k<GB, HS, true, F><<<dim3((T + 7) / 8, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                            q, lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, nsplit, bias);
                    else
                        bnkv_pass1_tc128_k<GB, HS, false, F><<<dim3((T + 7) / 8, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                            q, lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, nsplit, bias);
                };
                if (fmt == BNKV_FMT_ULTRA_43) launch_tc128(std::integral_constant<int, BNKV_FMT_ULTRA_43>{});
                else if (fmt == BNKV_FMT_ULTRA_44) launch_tc128(std::integral_constant<int, BNKV_FMT_ULTRA_44>{});
                else if (fmt == BNKV_FMT_E8_4532) launch_tc128(std::integral_constant<int, BNKV_FMT_E8_4532>{});
                else if (fmt == BNKV_FMT_E8_64) launch_tc128(std::integral_constant<int, BNKV_FMT_E8_64>{});
                else launch_tc128(std::integral_constant<int, BNKV_FMT_Q4_HOST>{});
            } else {
                auto launch_sc = [&](auto fmt_c) {
                    constexpr int F = decltype(fmt_c)::value;
                    bnkv_pass1_scalar_k<E, GB, HS, F><<<dim3(T, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                        q, lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, nsplit, bias);
                };
                if (fmt == BNKV_FMT_ULTRA_43) launch_sc(std::integral_constant<int, BNKV_FMT_ULTRA_43>{});
                else if (fmt == BNKV_FMT_ULTRA_44) launch_sc(std::integral_constant<int, BNKV_FMT_ULTRA_44>{});
                else if (fmt == BNKV_FMT_E8_4532) launch_sc(std::integral_constant<int, BNKV_FMT_E8_4532>{});
                else if (fmt == BNKV_FMT_E8_64) launch_sc(std::integral_constant<int, BNKV_FMT_E8_64>{});
                else launch_sc(std::integral_constant<int, BNKV_FMT_Q4_HOST>{});
            }
        } else {
            auto launch_sc = [&](auto fmt_c) {
                constexpr int F = decltype(fmt_c)::value;
                bnkv_pass1_scalar_k<E, GB, HS, F><<<dim3(T, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                    q, lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, nsplit, bias);
            };
            if (fmt == BNKV_FMT_ULTRA_43) launch_sc(std::integral_constant<int, BNKV_FMT_ULTRA_43>{});
            else if (fmt == BNKV_FMT_ULTRA_44) launch_sc(std::integral_constant<int, BNKV_FMT_ULTRA_44>{});
            else if (fmt == BNKV_FMT_E8_4532) launch_sc(std::integral_constant<int, BNKV_FMT_E8_4532>{});
            else if (fmt == BNKV_FMT_E8_64) launch_sc(std::integral_constant<int, BNKV_FMT_E8_64>{});
            else launch_sc(std::integral_constant<int, BNKV_FMT_Q4_HOST>{});
        }
        if (prof) cudaEventRecord(ev[1], s);

        bnkv_combine_wht_k<E><<<dim3(H, T), 128, 0, s>>>(sc, T, H, nsplit, bias.sink_zero);
        if (prof) cudaEventRecord(ev[2], s);

        if (is_zh) {
            if (prof) { cudaEventRecord(ev[3], s); cudaEventRecord(ev[4], s); cudaEventRecord(ev[5], s); }
        } else {
            bnkv_filter_tiles_k<<<dim3(80, Hkv), 256, 0, s>>>(sc, T, H, Hkv, pos0_dev, pos0_val, tau);
            if (prof) cudaEventRecord(ev[3], s);

            if constexpr (E == 4) {
                if (T <= 8)
                    bnkv_dense_collect_tc128_k<GB><<<dim3(std::max(1, 320 / Hkv), Hkv), 32 * GB, 0, s>>>(
                        lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, tau, bias);
                else
                    bnkv_dense_collect_misses_k<E, GB><<<dim3(std::max(1, 160 / Hkv), Hkv), 32 * GB, 0, s>>>(
                        lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, tau, bias);
            } else {
                bnkv_dense_collect_misses_k<E, GB><<<dim3(std::max(1, 160 / Hkv), Hkv), 32 * GB, 0, s>>>(
                    lb, sc, T, H, Hkv, pos0_dev, pos0_val, scale, tau, bias);
            }
            if (prof) cudaEventRecord(ev[4], s);

            bnkv_fetch_misses_rotate_k<E><<<dim3(80, Hkv), 256, 0, s>>>(lb, sc, Hkv);
            if (prof) cudaEventRecord(ev[5], s);
        }

        const bool used_tc = (E == 4 && T > 1);
        if (used_tc) {
            if (q_out)
                bnkv_miss_delta_final_k<E, true, true><<<dim3(H, T), 128, 0, s>>>(
                    lb, sc, gate, out, T, H, Hkv, pos0_dev, pos0_val, scale, bias, *q_out, q_row0);
            else
                bnkv_miss_delta_final_k<E, false, true><<<dim3(H, T), 128, 0, s>>>(
                    lb, sc, gate, out, T, H, Hkv, pos0_dev, pos0_val, scale, bias, ActQ8{}, 0);
        } else {
            if (q_out)
                bnkv_miss_delta_final_k<E, true, false><<<dim3(H, T), 128, 0, s>>>(
                    lb, sc, gate, out, T, H, Hkv, pos0_dev, pos0_val, scale, bias, *q_out, q_row0);
            else
                bnkv_miss_delta_final_k<E, false, false><<<dim3(H, T), 128, 0, s>>>(
                    lb, sc, gate, out, T, H, Hkv, pos0_dev, pos0_val, scale, bias, ActQ8{}, 0);
        }
        if (prof) {
            cudaEventRecord(ev[6], s);
            cudaEventSynchronize(ev[6]);
            float tm[6];
            for (int i = 0; i < 6; ++i) cudaEventElapsedTime(&tm[i], ev[i], ev[i + 1]);
            int32_t h_act = 0, h_miss = 0;
            cudaMemcpy(&h_act, sc.active_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&h_miss, sc.miss_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
            printf("  [bnkv_dense_v31 T=%d us] p1=%.1f comb=%.1f filt=%.1f coll=%.1f fetch=%.1f fin=%.1f | tot=%.1f (act=%d miss=%d)\n",
                   T, tm[0]*1e3f, tm[1]*1e3f, tm[2]*1e3f, tm[3]*1e3f, tm[4]*1e3f, tm[5]*1e3f,
                   (tm[0]+tm[1]+tm[2]+tm[3]+tm[4]+tm[5])*1e3f, h_act, h_miss);
            for (int i = 0; i < 7; ++i) cudaEventDestroy(ev[i]);
        }
    };

    // G=12 (H=24, Hkv=2, Qwen3.8-Flash-Next): scalar pass1 with GB=6 x HS=2. GB*HS == G keeps
    // the pass1 head map h = (hk*H_SPLIT + hsub)*G_BLK + warp bijective over all 24 heads, and
    // the cold-miss collector bnkv_dense_collect_misses_k covers only heads [0, 2*G_BLK) per
    // KV head (warp g plus g+G_BLK under has_h1, grid.y = Hkv with no H_SPLIT dimension), so
    // the sparse chain's GB=4 x HS=3 would leave dense heads 8..11 without cold refinement.
    if (G == 16) run_g(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
    else if (G == 12) run_g(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{});
    else if (G == 8) run_g(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
    else if (G == 4) run_g(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    else if (G == 3) run_g(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});
    else if (G == 2) run_g(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    else run_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
}

template <int E>
void launch_bnkv_sparse(const float * q, const BnkvLayerBuf & lb, const float * gate, const int32_t * sel,
                        const int32_t * n_sel, float * out, int T, int H, int Hkv, int ratio, int top_blocks,
                        bool has_tail, const int * pos0_dev, int pos0_val, float scale, const BnkvScratch & sc,
                        cudaStream_t s, BnkvBias bias, ActQ8 * q_out, int q_row0) {
    const float tau = bnkv_tau(lb.format);
    const int G = H / Hkv;
    const int max_sel_keys = std::min(kBnkvSparseScoreCap, top_blocks * ratio + (has_tail ? ratio : 0));
    const int fmt = lb.format;
    const bool is_zh = lb.zero_host();

    auto run_g = [&](auto g_blk_c, auto h_split_c) {
        constexpr int GB = decltype(g_blk_c)::value;
        constexpr int HS = decltype(h_split_c)::value;
        constexpr int kG = GB * HS;
        static const int sp_ns_env = [] {
            const char * e = std::getenv("BNK_BNKV_SP_SPLITS");
            return (e && e[0]) ? std::atoi(e) : 0;
        }();
        const int nsplit = sp_ns_env > 0 ? std::min(kBnkvSplitsMax, sp_ns_env)
                                         : ((E == 8 && (kG == 8 || kG == 16)) ? 24 : kBnkvSparseSplits);
        static const bool prof_env = std::getenv("BNK_BNKV_SPARSE_PROFILE") && std::atoi(std::getenv("BNK_BNKV_SPARSE_PROFILE")) != 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool capturing = !(cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone);
        const bool prof = prof_env && !capturing;
        cudaEvent_t ev[6];
        if (prof) { for (int i = 0; i < 6; ++i) cudaEventCreate(&ev[i]); cudaEventRecord(ev[0], s); }

        if constexpr (E == 8 && (kG == 16 || kG == 8)) {
            static bool carved[8] = {};
            int dev = 0;
            cudaGetDevice(&dev);
            if (dev >= 0 && dev < 8 && !carved[dev]) {
                cudaFuncSetAttribute(bnkv_sparse_pass1_tc256_k<kG, BNKV_FMT_Q4_HOST>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(bnkv_sparse_pass1_tc256_k<kG, BNKV_FMT_E8_64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(bnkv_sparse_pass1_tc256_k<kG, BNKV_FMT_E8_4532>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(bnkv_sparse_pass1_tc256_k<kG, BNKV_FMT_ULTRA_44>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(bnkv_sparse_pass1_tc256_k<kG, BNKV_FMT_ULTRA_43>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                carved[dev] = true;
            }
            if (fmt == BNKV_FMT_ULTRA_43)
                bnkv_sparse_pass1_tc256_k<kG, BNKV_FMT_ULTRA_43><<<dim3(T, Hkv, nsplit), 256, 0, s>>>(
                    q, lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, nsplit, bias);
            else if (fmt == BNKV_FMT_ULTRA_44)
                bnkv_sparse_pass1_tc256_k<kG, BNKV_FMT_ULTRA_44><<<dim3(T, Hkv, nsplit), 256, 0, s>>>(
                    q, lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, nsplit, bias);
            else if (fmt == BNKV_FMT_E8_4532)
                bnkv_sparse_pass1_tc256_k<kG, BNKV_FMT_E8_4532><<<dim3(T, Hkv, nsplit), 256, 0, s>>>(
                    q, lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, nsplit, bias);
            else if (fmt == BNKV_FMT_E8_64)
                bnkv_sparse_pass1_tc256_k<kG, BNKV_FMT_E8_64><<<dim3(T, Hkv, nsplit), 256, 0, s>>>(
                    q, lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, nsplit, bias);
            else
                bnkv_sparse_pass1_tc256_k<kG, BNKV_FMT_Q4_HOST><<<dim3(T, Hkv, nsplit), 256, 0, s>>>(
                    q, lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, nsplit, bias);
        } else {
            if (fmt == BNKV_FMT_ULTRA_43)
                bnkv_sparse_pass1_scalar_k<E, GB, HS, BNKV_FMT_ULTRA_43><<<dim3(T, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                    q, lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, nsplit, bias);
            else if (fmt == BNKV_FMT_ULTRA_44)
                bnkv_sparse_pass1_scalar_k<E, GB, HS, BNKV_FMT_ULTRA_44><<<dim3(T, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                    q, lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, nsplit, bias);
            else if (fmt == BNKV_FMT_E8_4532)
                bnkv_sparse_pass1_scalar_k<E, GB, HS, BNKV_FMT_E8_4532><<<dim3(T, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                    q, lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, nsplit, bias);
            else if (fmt == BNKV_FMT_E8_64)
                bnkv_sparse_pass1_scalar_k<E, GB, HS, BNKV_FMT_E8_64><<<dim3(T, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                    q, lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, nsplit, bias);
            else
                bnkv_sparse_pass1_scalar_k<E, GB, HS, BNKV_FMT_Q4_HOST><<<dim3(T, Hkv * HS, nsplit), 32 * GB, 0, s>>>(
                    q, lb, sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, scale, nsplit, bias);
        }
        if (prof) cudaEventRecord(ev[1], s);

        bnkv_combine_wht_k<E><<<dim3(H, T), 128, 0, s>>>(sc, T, H, nsplit, bias.sink_zero);
        if (prof) cudaEventRecord(ev[2], s);

        if (is_zh) {
            if (prof) { cudaEventRecord(ev[3], s); cudaEventRecord(ev[4], s); }
        } else {
            const int gx_c = std::max(1, (max_sel_keys + 255) / 256);
            bnkv_sparse_collect_misses_k<kG><<<dim3(gx_c, Hkv, T), 256, 0, s>>>(
                sc, sel, n_sel, T, H, Hkv, ratio, top_blocks, has_tail, pos0_dev, pos0_val, tau);
            if (prof) cudaEventRecord(ev[3], s);

            bnkv_fetch_misses_rotate_k<E><<<dim3(80, Hkv), 256, 0, s>>>(lb, sc, Hkv);
            if (prof) cudaEventRecord(ev[4], s);
        }

        constexpr bool kUsedTc = (E == 8 && (kG == 16 || kG == 8));
        if (q_out)
            bnkv_miss_delta_final_k<E, true, kUsedTc><<<dim3(H, T), 128, 0, s>>>(
                lb, sc, gate, out, T, H, Hkv, pos0_dev, pos0_val, scale, bias, *q_out, q_row0);
        else
            bnkv_miss_delta_final_k<E, false, kUsedTc><<<dim3(H, T), 128, 0, s>>>(
                lb, sc, gate, out, T, H, Hkv, pos0_dev, pos0_val, scale, bias, ActQ8{}, 0);
        if (prof) {
            cudaEventRecord(ev[5], s);
            cudaEventSynchronize(ev[5]);
            float tm[5];
            for (int i = 0; i < 5; ++i) cudaEventElapsedTime(&tm[i], ev[i], ev[i + 1]);
            int32_t h_miss = 0;
            cudaMemcpy(&h_miss, sc.miss_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
            printf("  [bnkv_sp_v31 T=%d G=%d us] p1=%.1f comb=%.1f coll=%.1f fetch=%.1f fin=%.1f | tot=%.1f (miss=%d)\n",
                   T, kG, tm[0]*1e3f, tm[1]*1e3f, tm[2]*1e3f, tm[3]*1e3f, tm[4]*1e3f,
                   (tm[0]+tm[1]+tm[2]+tm[3]+tm[4])*1e3f, h_miss);
            for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
        }
    };
    // G=12 (Qwen3.8-Flash-Next: H=24, Hkv=2) has no TC256 tiler: bnkv_sparse_pass1_tc256_k
    // hardcodes the 16-head fragment load (hg = warp & 1, qa0/qa1[16]) or the 8-head D-split
    // (b_part = warp & 1), so 12 head rows per KV head would need a third tiler branch. The
    // scalar pass1 head map h = (hk*H_SPLIT + hsub)*G_BLK + warp covers every head exactly
    // once when GB*HS == G, so G=12 runs scalar with GB=4 x HS=3 (12 warps' heads over
    // grid.y = Hkv*3 sub-blocks). The pre-2026-12-28 (GB=1,HS=1) fallback computed only head
    // hk of the 12 groups and left the other 22 heads' partials stale (corrupt decode).
    if (G == 16) run_g(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
    else if (G == 12) run_g(std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{});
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
    if (lb.bw_k && lb.bw_v) {
        const int n = Hkv * D;
        bnkv_fill_ones_k<<<(n + 255) / 256, 256, 0, s>>>(lb.bw_k, n);
        bnkv_fill_ones_k<<<(n + 255) / 256, 256, 0, s>>>(lb.bw_v, n);
    }
    lb.mu_frozen = false;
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

static bool bnkv_prewarm_cold(int D) {
    static const int env = [] {
        const char * e = std::getenv("BNK_BNKV_PREWARM");
        return (e && e[0]) ? std::atoi(e) : -1;
    }();
    if (env >= 0) return env != 0;
    return (D == 256);
}

void bnkv_freeze_from_f32(const float * q, const float * k, const float * v, const BnkvLayerBuf & lb,
                          int H, int Hkv, int D, int beg, int end, cudaStream_t s,
                          int64_t ldq, int64_t ldk, int64_t ldv, int n_rot) {
    if (end <= beg) return;
    if (ldq <= 0) ldq = (int64_t) H * D;
    if (ldk <= 0) ldk = (int64_t) Hkv * D;
    if (ldv <= 0) ldv = (int64_t) Hkv * D;
    static const int bw_mode = [] {
        const char * e = std::getenv("BNK_BNKV_BW_MODE");
        return (e && e[0]) ? std::atoi(e) : 3;  // 0=none, 1=K-only, 2=V-only, 3=both (RoPE-safe on K)
    }();
    BnkvLayerBuf lb_use = lb;
    if ((bw_mode & 1) == 0) lb_use.bw_k = nullptr;
    if ((bw_mode & 2) == 0) lb_use.bw_v = nullptr;
    if (D == 128)
        bnkv_freeze_from_f32_k<4><<<Hkv, 32, 0, s>>>(q, k, v, lb_use, H, Hkv, beg, end, ldq, ldk, ldv, n_rot);
    else if (D == 256)
        bnkv_freeze_from_f32_k<8><<<Hkv, 32, 0, s>>>(q, k, v, lb_use, H, Hkv, beg, end, ldq, ldk, ldv, n_rot);
    else
        throw std::runtime_error("bnkv_freeze_from_f32: unsupported head dim " + std::to_string(D));
}

void bnkv_prefill_pin_salient(const float * q, const float * k, const float * v, const BnkvLayerBuf & lb,
                              int N, int H, int Hkv, int D, int pos0, float scale, bool sink_zero,
                              float * sal_scratch, cudaStream_t s,
                              int64_t ldq, int64_t ldk, int64_t ldv) {
    if (N <= 0 || !lb.zero_host() || lb.cache_cold_sets <= 0 || !sal_scratch) return;
    if (N > 8192) return;
    if (ldq <= 0) ldq = (int64_t) H * D;
    if (ldk <= 0) ldk = (int64_t) Hkv * D;
    if (ldv <= 0) ldv = (int64_t) Hkv * D;
    const int M = std::min(64, std::max(1, N - kBnkvLocal));
    const int G = H / Hkv;
    if (N <= kBnkvLocal) return;
    CUDA_CHECK(cudaMemsetAsync(sal_scratch, 0, (size_t) Hkv * N * sizeof(float), s));
    if (D == 128) {
        bnkv_prefill_salience_score_k<4><<<dim3(M, H), 128, 0, s>>>(
            q, k, lb, N, H, Hkv, pos0, M, scale, sink_zero, sal_scratch, ldq, ldk);
        bnkv_prefill_salience_insert_k<4><<<dim3(lb.cache_cold_sets, Hkv), 32, 0, s>>>(
            k, v, lb, N, Hkv, pos0, M, G, sal_scratch, ldk, ldv);
    } else if (D == 256) {
        bnkv_prefill_salience_score_k<8><<<dim3(M, H), 128, 0, s>>>(
            q, k, lb, N, H, Hkv, pos0, M, scale, sink_zero, sal_scratch, ldq, ldk);
        bnkv_prefill_salience_insert_k<8><<<dim3(lb.cache_cold_sets, Hkv), 32, 0, s>>>(
            k, v, lb, N, Hkv, pos0, M, G, sal_scratch, ldk, ldv);
    } else {
        throw std::runtime_error("bnkv_prefill_pin_salient: unsupported head dim " + std::to_string(D));
    }
}

void bnkv_copy_f32_to_f16(const float * src_k, const float * src_v, half * dst_k, half * dst_v,
                          int n_tok, int Hkv, int D, cudaStream_t s, int64_t ldk, int64_t ldv) {
    if (n_tok <= 0) return;
    if (ldk <= 0) ldk = (int64_t) Hkv * D;
    if (ldv <= 0) ldv = (int64_t) Hkv * D;
    if (D == 128)
        bnkv_copy_f32_to_f16_k<4><<<dim3(n_tok, Hkv * 2), 32, 0, s>>>(src_k, src_v, dst_k, dst_v, n_tok, Hkv, ldk, ldv);
    else if (D == 256)
        bnkv_copy_f32_to_f16_k<8><<<dim3(n_tok, Hkv * 2), 32, 0, s>>>(src_k, src_v, dst_k, dst_v, n_tok, Hkv, ldk, ldv);
    else
        throw std::runtime_error("bnkv_copy_f32_to_f16: unsupported head dim " + std::to_string(D));
}

void bnkv_freeze_mean_and_repack(const BnkvLayerBuf & lb, int Hkv, int D, int mean_beg, int mean_end,
                                 int repack_end, cudaStream_t s) {
    if (lb.is_e8_4532()) {
        if (D == 128) {
            bnkv_freeze_mean_e8_k<4, BNKV_FMT_E8_4532><<<Hkv * 2, 32, 0, s>>>(lb, Hkv, mean_beg, mean_end);
            bnkv_repack_e8_k<4, BNKV_FMT_E8_4532><<<dim3(repack_end, Hkv * 2), 32, 0, s>>>(lb, Hkv, repack_end);
        } else if (D == 256) {
            bnkv_freeze_mean_e8_k<8, BNKV_FMT_E8_4532><<<Hkv * 2, 32, 0, s>>>(lb, Hkv, mean_beg, mean_end);
            bnkv_repack_e8_k<8, BNKV_FMT_E8_4532><<<dim3(repack_end, Hkv * 2), 32, 0, s>>>(lb, Hkv, repack_end);
        } else {
            throw std::runtime_error("bnkv: unsupported head dim " + std::to_string(D));
        }
        return;
    }
    if (lb.is_e8_64()) {
        if (D == 128) {
            bnkv_freeze_mean_e8_k<4, BNKV_FMT_E8_64><<<Hkv * 2, 32, 0, s>>>(lb, Hkv, mean_beg, mean_end);
            bnkv_repack_e8_k<4, BNKV_FMT_E8_64><<<dim3(repack_end, Hkv * 2), 32, 0, s>>>(lb, Hkv, repack_end);
        } else if (D == 256) {
            bnkv_freeze_mean_e8_k<8, BNKV_FMT_E8_64><<<Hkv * 2, 32, 0, s>>>(lb, Hkv, mean_beg, mean_end);
            bnkv_repack_e8_k<8, BNKV_FMT_E8_64><<<dim3(repack_end, Hkv * 2), 32, 0, s>>>(lb, Hkv, repack_end);
        } else {
            throw std::runtime_error("bnkv: unsupported head dim " + std::to_string(D));
        }
        return;
    }
    const bool pw = bnkv_prewarm_cold(D);
    bnkv_cache_reset(lb, Hkv, s);
    if (D == 128) {
        bnkv_freeze_mean_k<4><<<Hkv * 2, 32, 0, s>>>(lb, Hkv, mean_beg, mean_end);
        bnkv_repack_k<4><<<dim3(repack_end, Hkv * 2), 32, 0, s>>>(lb, Hkv, repack_end, pw);
    } else if (D == 256) {
        bnkv_freeze_mean_k<8><<<Hkv * 2, 32, 0, s>>>(lb, Hkv, mean_beg, mean_end);
        bnkv_repack_k<8><<<dim3(repack_end, Hkv * 2), 32, 0, s>>>(lb, Hkv, repack_end, pw);
    } else {
        throw std::runtime_error("bnkv: unsupported head dim " + std::to_string(D));
    }
}

void bnkv_store_kv(const float * k, const float * v, const BnkvLayerBuf & lb, int T, int Hkv, int D,
                   const int * pos0_dev, int pos0_val, cudaStream_t s, int64_t ldk, int64_t ldv) {
    if (T <= 0) return;
    if (ldk <= 0) ldk = (int64_t) Hkv * D;
    if (ldv <= 0) ldv = (int64_t) Hkv * D;
    if (lb.zero_host()) {
        if (T <= kBnkvLocal && lb.cache_cold_sets > 0) {
            if (D == 128)
                bnkv_promote_local_s7_k<4><<<Hkv, 32, 0, s>>>(lb, T, Hkv, pos0_dev, pos0_val);
            else if (D == 256)
                bnkv_promote_local_s7_k<8><<<Hkv, 32, 0, s>>>(lb, T, Hkv, pos0_dev, pos0_val);
        }
        if (lb.is_e8_4532()) {
            if (D == 128)
                bnkv_store_kv_k<4, BNKV_FMT_E8_4532><<<dim3(T, Hkv * 2), 32, 0, s>>>(k, v, lb, T, Hkv, pos0_dev, pos0_val, ldk, ldv, false);
            else if (D == 256)
                bnkv_store_kv_k<8, BNKV_FMT_E8_4532><<<dim3(T, Hkv * 2), 32, 0, s>>>(k, v, lb, T, Hkv, pos0_dev, pos0_val, ldk, ldv, false);
            else
                throw std::runtime_error("bnkv_store_kv: unsupported head dim " + std::to_string(D));
        } else {
            if (D == 128)
                bnkv_store_kv_k<4, BNKV_FMT_E8_64><<<dim3(T, Hkv * 2), 32, 0, s>>>(k, v, lb, T, Hkv, pos0_dev, pos0_val, ldk, ldv, false);
            else if (D == 256)
                bnkv_store_kv_k<8, BNKV_FMT_E8_64><<<dim3(T, Hkv * 2), 32, 0, s>>>(k, v, lb, T, Hkv, pos0_dev, pos0_val, ldk, ldv, false);
            else
                throw std::runtime_error("bnkv_store_kv: unsupported head dim " + std::to_string(D));
        }
        return;
    }
    const bool pw = bnkv_prewarm_cold(D);
    if (lb.format == BNKV_FMT_ULTRA_43) {
        if (D == 128) bnkv_store_kv_k<4, BNKV_FMT_ULTRA_43><<<dim3(T, Hkv * 2), 32, 0, s>>>(k, v, lb, T, Hkv, pos0_dev, pos0_val, ldk, ldv, pw);
        else if (D == 256) bnkv_store_kv_k<8, BNKV_FMT_ULTRA_43><<<dim3(T, Hkv * 2), 32, 0, s>>>(k, v, lb, T, Hkv, pos0_dev, pos0_val, ldk, ldv, pw);
        else throw std::runtime_error("bnkv_store_kv: unsupported head dim " + std::to_string(D));
    } else if (lb.format == BNKV_FMT_ULTRA_44) {
        if (D == 128) bnkv_store_kv_k<4, BNKV_FMT_ULTRA_44><<<dim3(T, Hkv * 2), 32, 0, s>>>(k, v, lb, T, Hkv, pos0_dev, pos0_val, ldk, ldv, pw);
        else if (D == 256) bnkv_store_kv_k<8, BNKV_FMT_ULTRA_44><<<dim3(T, Hkv * 2), 32, 0, s>>>(k, v, lb, T, Hkv, pos0_dev, pos0_val, ldk, ldv, pw);
        else throw std::runtime_error("bnkv_store_kv: unsupported head dim " + std::to_string(D));
    } else if (D == 128)
        bnkv_store_kv_k<4, BNKV_FMT_Q4_HOST><<<dim3(T, Hkv * 2), 32, 0, s>>>(k, v, lb, T, Hkv, pos0_dev, pos0_val, ldk, ldv, pw);
    else if (D == 256)
        bnkv_store_kv_k<8, BNKV_FMT_Q4_HOST><<<dim3(T, Hkv * 2), 32, 0, s>>>(k, v, lb, T, Hkv, pos0_dev, pos0_val, ldk, ldv, pw);
    else
        throw std::runtime_error("bnkv_store_kv: unsupported head dim " + std::to_string(D));
}

void bnkv_dequant_to_f16(const BnkvLayerBuf & lb, int Hkv, int D, int pos0, int n_tok,
                         half * dst_k, half * dst_v, cudaStream_t s,
                         const uint32_t * blk_mask, int mask_ratio, int tail_from) {
    if (n_tok <= 0) return;
    // Fast exact-copy split when current prefill chunk overlaps [pos0 .. pos0 + n_tok) in S7 zero-host mode:
    if (lb.pf_k && lb.pf_v && lb.pf_n > 0) {
        const int ov_beg = std::max(pos0, lb.pf_pos0);
        const int ov_end = std::min(pos0 + n_tok, lb.pf_pos0 + lb.pf_n);
        if (ov_beg < ov_end) {
            if (ov_beg > pos0) {
                const int pre_n = ov_beg - pos0;
                if (D == 128) bnkv_dequant_to_f16_k<4><<<dim3(pre_n, Hkv * 2), 32, 0, s>>>(lb, Hkv, pos0, pre_n, dst_k, dst_v, blk_mask, pos0, mask_ratio, tail_from);
                else if (D == 256) bnkv_dequant_to_f16_k<8><<<dim3(pre_n, Hkv * 2), 32, 0, s>>>(lb, Hkv, pos0, pre_n, dst_k, dst_v, blk_mask, pos0, mask_ratio, tail_from);
            }
            const int ov_n = ov_end - ov_beg;
            const int64_t ldk = lb.pf_ldk > 0 ? lb.pf_ldk : (int64_t) Hkv * D;
            const int64_t ldv = lb.pf_ldv > 0 ? lb.pf_ldv : (int64_t) Hkv * D;
            const size_t dst_off = (size_t) (ov_beg - pos0) * Hkv * D;
            bnkv_copy_f32_to_f16(lb.pf_k + (int64_t) (ov_beg - lb.pf_pos0) * ldk,
                                 lb.pf_v + (int64_t) (ov_beg - lb.pf_pos0) * ldv,
                                 dst_k + dst_off, dst_v + dst_off, ov_n, Hkv, D, s, ldk, ldv);
            if (ov_end < pos0 + n_tok) {
                const int post_n = (pos0 + n_tok) - ov_end;
                const size_t post_off = (size_t) (ov_end - pos0) * Hkv * D;
                if (D == 128) bnkv_dequant_to_f16_k<4><<<dim3(post_n, Hkv * 2), 32, 0, s>>>(lb, Hkv, ov_end, post_n, dst_k + post_off, dst_v + post_off, blk_mask, pos0, mask_ratio, tail_from);
                else if (D == 256) bnkv_dequant_to_f16_k<8><<<dim3(post_n, Hkv * 2), 32, 0, s>>>(lb, Hkv, ov_end, post_n, dst_k + post_off, dst_v + post_off, blk_mask, pos0, mask_ratio, tail_from);
            }
            return;
        }
    }
    if (D == 128)
        bnkv_dequant_to_f16_k<4><<<dim3(n_tok, Hkv * 2), 32, 0, s>>>(lb, Hkv, pos0, n_tok, dst_k, dst_v, blk_mask, pos0, mask_ratio, tail_from);
    else if (D == 256)
        bnkv_dequant_to_f16_k<8><<<dim3(n_tok, Hkv * 2), 32, 0, s>>>(lb, Hkv, pos0, n_tok, dst_k, dst_v, blk_mask, pos0, mask_ratio, tail_from);
    else
        throw std::runtime_error("bnkv_dequant_to_f16: unsupported head dim " + std::to_string(D));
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
