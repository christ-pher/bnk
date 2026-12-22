#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/gemv.h"

namespace bnk {

// Universal DREA (Dual-Regime Exact Attention) configuration & device buffers for one attention layer.
// Architecture-agnostic: supports D = 128 or D = 256, any GQA ratio G = H / Hkv, causal decode T = 1..16.
//
// VRAM storage per (pos, hk):
//   - k_q4, v_q4: D / 2 bytes (4-bit centered WHT Lloyd-Max nibbles, 16-byte aligned for 128-bit LDG)
//   - k_sc, v_sc: 2 bytes (1 FP16 unbiased scale per vector)
//   Total VRAM per (token, kv_head) = D + 4 bytes vs 4*D bytes FP16 (3.88x at D=128, 3.94x at D=256).
//
// Host RAM storage (cudaHostAllocMapped, zero-copy UVA):
//   - host_k, host_v: exact FP16 [ctx][Hkv][D] (used for exact prefill tiles and Pass-2 O(1/tau) refinement).
//
// VRAM Exact-Token Cache (per layer, ~2 MB at D=128 Hkv=1):
//   - Direct-mapped cache of kBnkvCacheCap exact FP16 (K, V) rows per KV head (71-88% steady-state hit rate).
//   - Eliminates >80% of PCIe reads in Pass 2; misses fall back seamlessly to UVA mapped host_k/host_v.

constexpr int kBnkvSinks = 16;          // First 16 tokens always evaluated in exact FP16 (Pass 0)
constexpr int kBnkvLocal = 64;          // Last 64 tokens always evaluated in exact FP16 (Pass 0)
constexpr int kBnkvTile = 32;           // Tile size for Pass 1 & exact tile_max summary
constexpr int kBnkvMeanWarmup = 512;    // Freeze online running mean mu_K, mu_V at pos == 512 from [16..512)
constexpr int kBnkvMaxRef = 4096;       // Max refined tokens per (t, hk) per decode step
constexpr int kBnkvSplitsMax = 80;      // Max split-KV partitions in Pass 1 (80 * 2 = 160 CTAs = 2 CTAs/SM on V100)
constexpr int kBnkvPass0Splits = 3;     // Pass 0 exact sink+local tile splits (3 * 32 = 96 >= 16 + 64 + 8)
constexpr int kBnkvSparseScoreCap = 2560; // Max sparse keys saved per (t, h) for zero-rescan collection (>= 2048 + tail)
constexpr int kBnkvDedupCap = 8192;       // Power-of-2 lock-free dedup hash table slots per KV head
constexpr int kBnkvCacheColdSets = 2048;  // Default 2048 x 4-way = 8192 cold exact-token slots per KV head
constexpr int kBnkvCacheWays = 4;
constexpr int kBnkvCacheBase = kBnkvSinks + kBnkvLocal;  // 80 dedicated sink + local slots
constexpr int kBnkvCacheCap = kBnkvCacheBase + kBnkvCacheColdSets * kBnkvCacheWays;  // Default 8272 slots

// Hardware-adaptive VRAM cache & dual-mode spillover plan (computed once at engine init).
struct BnkvCachePlan {
    int cache_cold_sets = kBnkvCacheColdSets;  // power-of-2 4-way sets
    int cache_cap = kBnkvCacheCap;             // kBnkvCacheBase + 4 * cache_cold_sets
    int direct_cap = 0;                        // <= 4 * cache_cold_sets (0 = pure bnkv, >0 = native FP16 up to direct_cap)
    size_t vram_per_layer = 0;                 // bytes for cache_k + cache_v + cache_tag + cache_stamp (all Hkv heads)
};

// Automatically chooses the largest power-of-2 4-way exact cache (and matching native FP16 direct_cap)
// that fits inside avail_cache_bytes across (n_layers * n_slots), honoring BNK_BNKV_CACHE_K / BNK_BNKV_DIRECT.
BnkvCachePlan bnkv_plan_cache(int max_ctx, int n_layers, int n_slots, int Hkv, int D, size_t avail_cache_bytes);

// Runtime refinement threshold tau (p_coarse > tau triggers exact FP16 refinement).
// Default 1e-3 (3-4x tighter than Q8, cos ~ 0.999998). Override with BNK_BNKV_TAU.
float bnkv_tau();

// Per-layer persistent DREA state (pointers owned by engine Seq / ElasticBuf).
struct BnkvLayerBuf {
    uint8_t * k_q4 = nullptr;     // [max_ctx][Hkv][D/2] in VRAM
    uint8_t * v_q4 = nullptr;     // [max_ctx][Hkv][D/2] in VRAM
    half * k_sc = nullptr;        // [max_ctx][Hkv] in VRAM
    half * v_sc = nullptr;        // [max_ctx][Hkv] in VRAM
    half * host_k = nullptr;      // [max_ctx][Hkv][D] in pinned mapped host RAM (exact FP16)
    half * host_v = nullptr;      // [max_ctx][Hkv][D] in pinned mapped host RAM (exact FP16)
    float * mu_k = nullptr;       // [Hkv][D] in VRAM (exact FP32 mean, 0 before warmup)
    float * mu_v = nullptr;       // [Hkv][D] in VRAM (exact FP32 mean, 0 before warmup)
    // VRAM Exact-Token Cache in token-major [cache_cap][Hkv][D] layout!
    // In Adaptive Dual-Mode (Regime A: pos <= direct_cap), slots [kBnkvCacheBase .. kBnkvCacheBase + direct_cap)
    // act directly as a contiguous [direct_cap][Hkv][D] native FP16 KV cache (0.0% overhead, 0.00000 KL).
    // On spillover (pos > direct_cap), the exact same VRAM buffer becomes a pre-warmed 4-way exact cache with 0 data copies!
    half * cache_k = nullptr;     // [cache_cap][Hkv][D] in VRAM
    half * cache_v = nullptr;     // [cache_cap][Hkv][D] in VRAM
    int32_t * cache_tag = nullptr;    // [Hkv][cache_cap] in VRAM (-1 = empty)
    uint32_t * cache_stamp = nullptr; // [Hkv][cache_cap] in VRAM (conflict-free writeback lock)
    int cache_cold_sets = kBnkvCacheColdSets;  // power-of-2 4-way sets
    int cache_cap = kBnkvCacheCap;             // kBnkvCacheBase + 4 * cache_cold_sets
    int direct_cap = 0;                        // max linear native FP16 tokens before seamless spillover
    bool direct_active = false;                // true while layer is in Regime A (native FP16)
    bool mu_frozen = false;

    __host__ __device__ __forceinline__ half * direct_k(int Hkv, int D) const {
        return cache_k ? (cache_k + (int64_t) kBnkvCacheBase * Hkv * D) : nullptr;
    }
    __host__ __device__ __forceinline__ half * direct_v(int Hkv, int D) const {
        return cache_v ? (cache_v + (int64_t) kBnkvCacheBase * Hkv * D) : nullptr;
    }
};

// Shared per-engine scratch buffers for DREA decode (allocated once per engine).
// Window-union layout: ref_tok/ref_k/ref_v are shared across all T rows of a verify window (T x less PCIe & work!).
struct BnkvScratch {
    int max_tiles = 0;            // max_ctx / kBnkvTile + 1
    int max_W = 0;                // max decode window T
    float * q_rot = nullptr;      // [W][H][D] rotated queries
    float * q_dot_mu = nullptr;   // [W][H] scalar (q . mu_k) * scale
    float * part_o = nullptr;     // [(kBnkvSplitsMax + 1)][W][H][D] (slot 0 = Pass 0 exact sinks+local!)
    float * part_ml = nullptr;    // [(kBnkvSplitsMax + 1)][W][H][2] (m, l)
    float * global_ml = nullptr;  // [W][H][2] (M_global, L_global)
    float * out_coarse = nullptr; // [W][H][D] unnormalized coarse O_global (in real space)
    half * tile_max = nullptr;    // [max_tiles][W][H] block-coalesced per-tile max logit (160B/tile at W=5,H=16)
    int32_t * active_tiles = nullptr; // [Hkv][max_tiles] compact list of tiles passing global threshold
    uint32_t * active_mask = nullptr; // [Hkv][max_tiles] bit g set if head g passed threshold on active tile
    int32_t * active_cnt = nullptr;   // [Hkv] count of active tiles
    int32_t * ref_tok = nullptr;  // [Hkv][kBnkvMaxRef] window-union deduplicated refined token IDs
    uint32_t * ref_tmask = nullptr; // [Hkv][kBnkvMaxRef] dense: head mask; sparse: row mask (lo16) | head mask (hi16)
    int32_t * ref_cidx = nullptr; // [Hkv][kBnkvMaxRef] >=0: zero-copy VRAM cache slot in [0..cache_cap); -1: read from ref_k/ref_v
    int32_t * ref_cnt = nullptr;  // [Hkv] window-union refined count
    half * ref_k = nullptr;       // [Hkv][kBnkvMaxRef][D] fetched exact FP16 K (populated on cache miss only)
    half * ref_v = nullptr;       // [Hkv][kBnkvMaxRef][D] fetched exact FP16 V (populated on cache miss only)
    uint8_t * ref_miss = nullptr; // [Hkv][kBnkvMaxRef] 1 if token was a VRAM cache miss
    int32_t * miss_idx = nullptr; // [Hkv][kBnkvMaxRef] compact list of missed indices u in [0..ref_cnt)
    int32_t * miss_cnt = nullptr; // [Hkv] count of VRAM cache misses for fast cache writeback skip
    uint64_t * dedup_key = nullptr;  // [Hkv][kBnkvDedupCap] (stamp<<32 | tok) lock-free window-union dedup
    uint64_t * dedup_slot = nullptr; // [Hkv][kBnkvDedupCap] (stamp<<32 | slot)
    uint32_t * step_ctr = nullptr;// [1] monotonic step counter for cache_stamp & dedup_key
};

size_t bnkv_scratch_bytes(int max_W, int H, int Hkv, int D, int max_ctx);
void bnkv_scratch_bind(BnkvScratch & sc, void * base, int max_W, int H, int Hkv, int D, int max_ctx);

void bnkv_layer_reset(BnkvLayerBuf & lb, int Hkv, int D, cudaStream_t s);
void bnkv_cache_reset(const BnkvLayerBuf & lb, int Hkv, cudaStream_t s);
void bnkv_cache_invalidate_from(const BnkvLayerBuf & lb, int Hkv, int from_pos, cudaStream_t s);

// One-shot seamless spillover from Regime A (native exact FP16 in direct_k/v) to Regime B (WHT-4b + 4-way exact cache).
// Mirrors [0..n_existing) to host_k/v, freezes mean & packs k_q4/v_q4 at HBM2 speed, and tags all [0..n_existing)
// in-place as warm 4-way cache hits with zero cold-cache data movement!
void bnkv_spill_direct_to_compressed(BnkvLayerBuf & lb, int n_existing, int Hkv, int D, cudaStream_t s);

void bnkv_freeze_mean_and_repack(const BnkvLayerBuf & lb, int Hkv, int D, int mean_beg, int mean_end,
                                 int repack_end, cudaStream_t s);

void bnkv_store_kv(const float * k, const float * v, const BnkvLayerBuf & lb, int T, int Hkv, int D,
                   const int * pos0_dev, int pos0_val, cudaStream_t s, int64_t ldk = 0, int64_t ldv = 0);

// Optional architecture-specific attention modifiers (e.g. Inkling relative bias + virtual zero sink + strided Q,
// or Qwen interleaved q|gate layout [T][H][2*D]).
struct BnkvBias {
    const float * table = nullptr; // [T][H][extent + 1] additive logit bias in log2(e) units (d >= extent uses [extent])
    int extent = 0;                // distance threshold for table lookup
    bool sink_zero = false;        // include virtual 0.0 logit in softmax denominator
    int64_t ldq = 0;               // optional row stride of q in floats (0 = packed H * D)
    bool interleaved_gate = false; // gate is qfull [T][H][2*D] where gate sits in [D..2*D) of each head
    int64_t ldg = 0;               // optional row stride of gate in floats (0 = packed H * D, ignored if interleaved_gate)
};

void bnkv_attn_decode(const float * q, const BnkvLayerBuf & lb, const float * gate, float * out, int T, int H,
                      int Hkv, int D, const int * pos0_dev, int pos0_val, float scale, const BnkvScratch & sc,
                      cudaStream_t s, ActQ8 * q_out = nullptr, int q_row0 = 0, BnkvBias bias = {});

// Sparse-selection bnkv decode (for Qwen4 QSA with ratio=4 & tail, or NemoChonk DSA with ratio=1 & no tail).
// Scans ONLY the selected cells from VRAM WHT-4b (3.94x smaller VRAM!) and refines p > tau to exact FP16!
void bnkv_sparse_decode(const float * q, const BnkvLayerBuf & lb, const float * gate, const int32_t * sel,
                        const int32_t * n_sel, float * out, int T, int H, int Hkv, int D, int ratio, int top_blocks,
                        bool has_tail, const int * pos0_dev, int pos0_val, float scale, const BnkvScratch & sc,
                        cudaStream_t s, BnkvBias bias = {}, ActQ8 * q_out = nullptr, int q_row0 = 0);

}  // namespace bnk
