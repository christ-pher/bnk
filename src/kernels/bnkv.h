#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/gemv.h"

namespace bnk {

// Universal bnkv KV-cache compression & attention configuration for one attention layer.
// Architecture-agnostic: supports D = 128 or D = 256, any GQA ratio G = H / Hkv, causal decode T = 1..16.
//
// Production modes:
//   1. BNKV_FMT_ULTRA_44 (--kv-type bnkv):
//      Progressive Residual DREA (PR-DREA): WHT-4/4 + 16K Q8ResC LRU cache + Rotated E8-32(4) Host Residual.
//      VRAM: 3.88-3.94x base + 4x smaller cache; Host RAM: 3.0x smaller than FP16; higher precision than bnko.
//   2. BNKV_FMT_ULTRA_43 (--kv-type bnkv3):
//      PR-DREA Compact K4/V3: 4.41-4.49x VRAM base + 4x smaller cache + 3.0x smaller Host RAM.
//   3. BNKV_FMT_Q4_HOST (--kv-type bnko):
//      Original DREA: WHT-4/4 + 32K FP16 LRU cache + 1x FP16 pinned host archive.
//   4. BNKV_FMT_E8_64 (--kv-type bnkv6):
//      High-Precision Zero-Host E8-DSO 6+4 (symmetric K64(4)/V64(4), 35.03 dB SNR on K & V, 0 B host RAM, 0 Pass 2).
//   5. BNKV_FMT_E8_4532 (--kv-type bnkv5):
//      High-Compression Zero-Host E8-DSO 45/32 (K45(4) 31.95 dB / V32(4) 28.98 dB, 0 B host RAM, 0 Pass 2).

constexpr int kBnkvSinks = 16;          // First 16 tokens pinned in exact rotated FP16
constexpr int kBnkvLocal = 64;          // Last 64 tokens pinned in exact rotated FP16 local ring
constexpr int kBnkvTile = 32;           // Tile size for Pass 1 & exact tile_max summary
constexpr int kBnkvMeanWarmup = 512;    // Freeze online running mean mu_K, mu_V at pos == 512 from [16..512)
constexpr int kBnkvMaxRef = 4096;       // Max unique cold misses refined per KV head per decode step
constexpr int kBnkvSplitsMax = 80;      // Max split-KV partitions in Pass 1 (80 * 2 = 160 CTAs = 2 CTAs/SM on V100)
constexpr int kBnkvSparseScoreCap = 2560; // Max sparse keys saved per (t, h) for fused single-pass miss check
constexpr int kBnkvDedupCap = 8192;       // Power-of-2 lock-free window-union miss dedup table per KV head
constexpr int kBnkvCacheColdSets = 8192;  // 8192 x 4-way = 32,768 cold exact-token slots per KV head (Q4_HOST)
constexpr int kBnkvUltraColdSets = 4096;  // 4096 x 4-way = 16,384 compact Q8ResC cold slots per KV head (ULTRA: 4x less cache VRAM than Q4_HOST)
constexpr int kBnkvCacheWays = 4;
constexpr int kBnkvCacheBase = kBnkvSinks + kBnkvLocal;  // 80 dedicated sink + local slots
constexpr int kBnkvCacheZeroHostCap = kBnkvCacheBase;    // Zero-host modes default to 80 exact sink+local slots
constexpr int kBnkvCacheCap = kBnkvCacheBase + kBnkvCacheColdSets * kBnkvCacheWays;  // 32,848 slots (host-backed)

enum BnkvFormat : int {
    BNKV_FMT_Q4_HOST = 0,   // Dual-Regime Exact Attention: WHT-4/4 + 4-way LRU cache + pinned FP16 host archive (3.88-3.94x)
    BNKV_FMT_E8_64 = 1,     // High-Precision Zero-Host: E8-DSO K64(4)/V64(4) + RoPE-safe DiagBW + 80 sink/local slots (2.51-2.55x, 0 RAM)
    BNKV_FMT_E8_4532 = 2,   // High-Compression Zero-Host: E8-DSO K45(4)/V32(4) + RoPE-safe DiagBW + 80 sink/local slots (2.84-2.89x, 0 RAM)
    BNKV_FMT_ULTRA_44 = 3,  // PR-DREA Ultra: WHT-4/4 + Compact Q8ResC LRU cache + Rotated E8-32(4) Host Residual (3.9x VRAM, 3.0x less RAM!)
    BNKV_FMT_ULTRA_43 = 4,  // PR-DREA Ultra-3: K4/V3 + Compact Q8ResC LRU cache + Rotated E8-32(4) Host Residual (4.45x VRAM, 3.0x less RAM!)
};

// Runtime refinement threshold tau (p_coarse > tau on a cache miss triggers refinement).
// Default 1e-3 for Q4_HOST, 3e-4 for ULTRA_*. Override with BNK_BNKV_TAU.
float bnkv_tau(int format = BNKV_FMT_Q4_HOST);

// Optional pure-VRAM 4-way salience pool sets for zero-host modes (default 0; override with BNK_BNKV_ZH_SETS or BNK_BNKV_S7_SETS).
int bnkv_zh_cold_sets();

// Compact Q8ResC cold cache sets for ULTRA modes (default 2048 = 8K slots; override with BNK_BNKV_ULTRA_SETS).
int bnkv_ultra_cold_sets();

// Per-layer persistent bnkv state (pointers owned by engine Seq / ElasticBuf).
struct BnkvLayerBuf {
    uint8_t * k_q4 = nullptr;     // [max_ctx][Hkv][D/2] in VRAM (4-bit WHT nibbles or low E8-DSO bits)
    uint8_t * v_q4 = nullptr;     // [max_ctx][Hkv][D/2] in VRAM
    uint8_t * k_qh = nullptr;     // [max_ctx][Hkv][9*D/32] (E8_64) or [7*D/32] (E8_4532); nullptr for Q4_HOST
    uint8_t * v_qh = nullptr;     // [max_ctx][Hkv][9*D/32] (E8_64) or [5*D/32] (E8_4532); nullptr for Q4_HOST
    half * k_sc = nullptr;        // [max_ctx][Hkv] in VRAM
    half * v_sc = nullptr;        // [max_ctx][Hkv] in VRAM
    half * host_k = nullptr;      // [max_ctx][Hkv][D] in pinned mapped host RAM (Q4_HOST) or packed residual slab (ULTRA)
    half * host_v = nullptr;      // [max_ctx][Hkv][D] in pinned mapped host RAM (Q4_HOST) or packed residual slab (ULTRA)
    // ULTRA_* Rotated E8-32(4) Residual pointers (sub-sliced inside host_k / host_v slab -> 3.0x LESS Host RAM!):
    uint8_t * host_rk_q4 = nullptr;
    uint8_t * host_rv_q4 = nullptr;
    uint8_t * host_rk_qh = nullptr;
    uint8_t * host_rv_qh = nullptr;
    half * host_rk_sc = nullptr;
    half * host_rv_sc = nullptr;
    float * mu_k = nullptr;       // [Hkv][D] in VRAM (exact FP32 mean, 0 before warmup)
    float * mu_v = nullptr;       // [Hkv][D] in VRAM (exact FP32 mean, 0 before warmup)
    float * bw_k = nullptr;       // [Hkv][D] in VRAM (RoPE-safe DiagBW scaling for zero-host; nullptr => 1.0)
    float * bw_v = nullptr;       // [Hkv][D] in VRAM (DiagBW scaling for zero-host; nullptr => 1.0)
    // VRAM Rotated Exact-Token Cache in token-major layout:
    //   Q4_HOST / E8_*: cache_k, cache_v hold all [cache_cap][Hkv][D] FP16 slots.
    //   ULTRA_*       : cache_k, cache_v hold [kBnkvCacheBase=80][Hkv][D] exact FP16 sink+local slots;
    //                   cold 4-way LRU slots [0..cold_cap) live in compact Q8ResC (sub-sliced in cache_k/cache_v slab!).
    half * cache_k = nullptr;     // [cache_cap][Hkv][D] (or [80][Hkv][D] for ULTRA) in VRAM
    half * cache_v = nullptr;     // [cache_cap][Hkv][D] (or [80][Hkv][D] for ULTRA) in VRAM
    int8_t * cache_rk = nullptr;  // [cold_cap][Hkv][D] int8 residual in VRAM (ULTRA only)
    int8_t * cache_rv = nullptr;  // [cold_cap][Hkv][D] int8 residual in VRAM (ULTRA only)
    half * cache_rk_sc = nullptr; // [cold_cap][Hkv] half residual scale in VRAM (ULTRA only)
    half * cache_rv_sc = nullptr; // [cold_cap][Hkv] half residual scale in VRAM (ULTRA only)
    int32_t * cache_tag = nullptr;    // [Hkv][cache_cap] in VRAM (-1 = empty)
    uint32_t * cache_stamp = nullptr; // [Hkv][cache_cap] in VRAM (LRU stamp in Q4_HOST/ULTRA, salience in zero-host)
    int cache_cold_sets = kBnkvCacheColdSets;
    int cache_cap = kBnkvCacheCap;
    int format = BNKV_FMT_Q4_HOST;
    bool mu_frozen = false;

    // Transient exact FP32 current-chunk pointers (set during zero-host / ultra prefill staging, cleared after):
    const float * pf_k = nullptr;
    const float * pf_v = nullptr;
    int pf_pos0 = 0;
    int pf_n = 0;
    int64_t pf_ldk = 0;
    int64_t pf_ldv = 0;

    __host__ __device__ bool zero_host() const { return format == BNKV_FMT_E8_64 || format == BNKV_FMT_E8_4532; }
    __host__ __device__ bool is_e8_64() const { return format == BNKV_FMT_E8_64; }
    __host__ __device__ bool is_e8_4532() const { return format == BNKV_FMT_E8_4532; }
    __host__ __device__ bool is_ultra() const { return format == BNKV_FMT_ULTRA_44 || format == BNKV_FMT_ULTRA_43; }
    __host__ __device__ bool is_v3() const { return format == BNKV_FMT_ULTRA_43; }
    __host__ __device__ bool needs_dequant_prefill() const { return zero_host() || is_ultra(); }
};

inline size_t bnkv_align256_h(size_t n) { return (n + 255) & ~size_t(255); }

inline int bnkv_mode_format(int kv_m) {
    return kv_m == 4 ? BNKV_FMT_ULTRA_44
         : kv_m == 7 ? BNKV_FMT_ULTRA_43
         : kv_m == 6 ? BNKV_FMT_E8_4532
         : kv_m == 5 ? BNKV_FMT_E8_64
                     : BNKV_FMT_Q4_HOST;   // kv_m == 8 (bnko)
}
inline int bnkv_mode_cold_sets(int kv_m) {
    return (kv_m == 5 || kv_m == 6) ? bnkv_zh_cold_sets()
         : (kv_m == 4 || kv_m == 7) ? bnkv_ultra_cold_sets()
                                    : kBnkvCacheColdSets;
}
inline int bnkv_mode_cache_cap(int kv_m) {
    return kBnkvCacheBase + bnkv_mode_cold_sets(kv_m) * kBnkvCacheWays;
}

__host__ __device__ inline int bnkv_e8_mode_qh_bytes(int mode, int D) {
    return (mode == 64) ? (9 * D / 32) : (mode == 45) ? (7 * D / 32) : (5 * D / 32);
}

inline size_t bnkv_mode_k_row_bytes(int kv_m, int Hkv, int D) {
    (void) kv_m;
    return (size_t) Hkv * (D / 2);
}
inline size_t bnkv_mode_v_row_bytes(int kv_m, int Hkv, int D) {
    return (kv_m == 7) ? ((size_t) Hkv * ((3 * D) / 8)) : ((size_t) Hkv * (D / 2));
}

inline size_t bnkv_mode_kqh_row_bytes(int kv_m, int Hkv, int D) {
    return kv_m == 5 ? ((size_t) Hkv * bnkv_e8_mode_qh_bytes(64, D))
         : kv_m == 6 ? ((size_t) Hkv * bnkv_e8_mode_qh_bytes(45, D))
                     : 0;
}
inline size_t bnkv_mode_vqh_row_bytes(int kv_m, int Hkv, int D) {
    return kv_m == 5 ? ((size_t) Hkv * bnkv_e8_mode_qh_bytes(64, D))
         : kv_m == 6 ? ((size_t) Hkv * bnkv_e8_mode_qh_bytes(324, D))
                     : 0;
}

// Per-plane (K or V) pinned host RAM bytes for one layer (0 for zero-host, 3.0x smaller for bnkv/bnkv3!).
inline size_t bnkv_mode_host_bytes(int kv_m, int max_ctx, int Hkv, int D) {
    if (kv_m == 5 || kv_m == 6) return 0;
    if (kv_m == 4 || kv_m == 7) {
        const size_t rows = (size_t) max_ctx * Hkv;
        return bnkv_align256_h(rows * (D / 2)) + bnkv_align256_h(rows * bnkv_e8_mode_qh_bytes(324, D))
             + bnkv_align256_h(rows * sizeof(half));
    }
    return (size_t) max_ctx * Hkv * D * sizeof(half);
}

// Per-plane (K or V) VRAM cache buffer size in `half` elements (half the size per cold slot for bnkv/bnkv3!).
inline size_t bnkv_mode_cache_halves(int kv_m, int Hkv, int D) {
    if (kv_m == 4 || kv_m == 7) {
        const size_t cold_cap = (size_t) bnkv_mode_cold_sets(kv_m) * kBnkvCacheWays;
        const size_t bytes = bnkv_align256_h((size_t) kBnkvCacheBase * Hkv * D * sizeof(half))
                           + bnkv_align256_h(cold_cap * Hkv * D * sizeof(int8_t))
                           + bnkv_align256_h(cold_cap * Hkv * sizeof(half));
        return (bytes + sizeof(half) - 1) / sizeof(half);
    }
    return (size_t) Hkv * bnkv_mode_cache_cap(kv_m) * D;
}

// Bind packed host residual slab & compact Q8ResC cache pointers onto `lb` (no-op for bnko / zero-host).
inline void bnkv_bind_ultra_ptrs(BnkvLayerBuf & lb, int kv_m, int max_ctx, int Hkv, int D,
                                 half * cache_k_slab, half * cache_v_slab,
                                 half * host_k_slab, half * host_v_slab) {
    lb.cache_k = cache_k_slab;
    lb.cache_v = cache_v_slab;
    lb.host_k = host_k_slab;
    lb.host_v = host_v_slab;
    lb.cache_rk = lb.cache_rv = nullptr;
    lb.cache_rk_sc = lb.cache_rv_sc = nullptr;
    lb.host_rk_q4 = lb.host_rv_q4 = nullptr;
    lb.host_rk_qh = lb.host_rv_qh = nullptr;
    lb.host_rk_sc = lb.host_rv_sc = nullptr;
    if (kv_m != 4 && kv_m != 7) return;

    const size_t cold_cap = (size_t) lb.cache_cold_sets * kBnkvCacheWays;
    const size_t sl_bytes = bnkv_align256_h((size_t) kBnkvCacheBase * Hkv * D * sizeof(half));
    const size_t i8_bytes = bnkv_align256_h(cold_cap * Hkv * D * sizeof(int8_t));
    if (cache_k_slab) {
        uint8_t * ck = (uint8_t *) cache_k_slab;
        lb.cache_rk = (int8_t *) (ck + sl_bytes);
        lb.cache_rk_sc = (half *) (ck + sl_bytes + i8_bytes);
    }
    if (cache_v_slab) {
        uint8_t * cv = (uint8_t *) cache_v_slab;
        lb.cache_rv = (int8_t *) (cv + sl_bytes);
        lb.cache_rv_sc = (half *) (cv + sl_bytes + i8_bytes);
    }
    const size_t rows = (size_t) max_ctx * Hkv;
    const size_t q4_b = bnkv_align256_h(rows * (D / 2));
    const size_t qh_b = bnkv_align256_h(rows * bnkv_e8_mode_qh_bytes(324, D));
    if (host_k_slab) {
        uint8_t * hk = (uint8_t *) host_k_slab;
        lb.host_rk_q4 = hk;
        lb.host_rk_qh = hk + q4_b;
        lb.host_rk_sc = (half *) (hk + q4_b + qh_b);
    }
    if (host_v_slab) {
        uint8_t * hv = (uint8_t *) host_v_slab;
        lb.host_rv_q4 = hv;
        lb.host_rv_qh = hv + q4_b;
        lb.host_rv_sc = (half *) (hv + q4_b + qh_b);
    }
}

// Shared per-engine scratch buffers for bnkv decode (allocated once per engine).
struct BnkvScratch {
    int max_tiles = 0;            // max_ctx / kBnkvTile + 1
    int max_W = 0;                // max decode window T
    float * q_rot = nullptr;      // [W][H][D] rotated queries
    float * q_dot_mu = nullptr;   // [W][H] scalar (q . mu_k) * scale
    float * part_o = nullptr;     // [kBnkvSplitsMax][W][H][D] split partial outputs (in WHT space)
    float * part_ml = nullptr;    // [kBnkvSplitsMax][W][H][2] split partial (m, l)
    float * global_ml = nullptr;  // [W][H][2] (M_global, L_global)
    float * out_coarse = nullptr; // [W][H][D] unnormalized O_global (in WHT space)
    half * tile_max = nullptr;    // [max_tiles][W][H] per-tile max coarse logit over MISS keys only
    float * sp_scores = nullptr;  // [W][H][kBnkvSparseScoreCap] exact FP32 coarse logit over MISS keys (-FLT_MAX on hit)
    uint32_t * tile_miss_mask = nullptr; // [Hkv][max_tiles] bit j=1 iff key k0+j was a cache miss in Pass 1
    int32_t * active_tiles = nullptr;    // [Hkv][max_tiles] compact list of tiles with a cold miss > tau
    uint32_t * active_mask = nullptr;    // [Hkv][max_tiles] bit g set if head g passed threshold on active tile
    int32_t * active_cnt = nullptr;      // [Hkv] count of active cold-miss tiles
    int32_t * miss_tok = nullptr;        // [Hkv][kBnkvMaxRef] window-union deduplicated cold-miss token IDs
    uint32_t * miss_tmask = nullptr;     // [Hkv][kBnkvMaxRef] lo16 = row mask t, hi16 = head mask g
    int32_t * miss_cnt = nullptr;        // [Hkv] count of unique cold misses this step
    half * ref_ek = nullptr;             // [Hkv][kBnkvMaxRef][D] rotated exact FP16 K for cold misses
    half * ref_ev = nullptr;             // [Hkv][kBnkvMaxRef][D] rotated exact FP16 V for cold misses
    half * ref_qk = nullptr;             // [Hkv][kBnkvMaxRef][D] dequantized WHT-4b K for cold misses
    half * ref_qv = nullptr;             // [Hkv][kBnkvMaxRef][D] dequantized WHT-4b V for cold misses
    uint64_t * dedup_key = nullptr;      // [Hkv][kBnkvDedupCap] (stamp<<32 | tok) lock-free miss dedup
    uint64_t * dedup_slot = nullptr;     // [Hkv][kBnkvDedupCap] (stamp<<32 | slot)
    uint32_t * step_ctr = nullptr;       // [1] monotonic step counter for cache_stamp & dedup_key
    float * sal_scratch = nullptr;       // [Hkv][8192] optional prefill chunk salience scratch (only when cold sets > 0)
};

size_t bnkv_scratch_bytes(int max_W, int H, int Hkv, int D, int max_ctx, bool zero_host = false);
void bnkv_scratch_bind(BnkvScratch & sc, void * base, int max_W, int H, int Hkv, int D, int max_ctx,
                       bool zero_host = false);

void bnkv_layer_reset(BnkvLayerBuf & lb, int Hkv, int D, cudaStream_t s);
void bnkv_cache_reset(const BnkvLayerBuf & lb, int Hkv, cudaStream_t s);
void bnkv_cache_invalidate_from(const BnkvLayerBuf & lb, int Hkv, int from_pos, cudaStream_t s);

void bnkv_freeze_mean_and_repack(const BnkvLayerBuf & lb, int Hkv, int D, int mean_beg, int mean_end,
                                 int repack_end, cudaStream_t s);

// Exact FP32 chunk-0 online calibration (mean + RoPE-safe Cauchy-Schwarz DiagBW) BEFORE bnkv_store_kv.
// Eliminates double-quantization on chunk 0. Dims [0..n_rot) keep bw_k = 1.0 to avoid RoPE phase overfitting.
void bnkv_freeze_from_f32(const float * q, const float * k, const float * v, const BnkvLayerBuf & lb,
                          int H, int Hkv, int D, int beg, int end, cudaStream_t s,
                          int64_t ldq = 0, int64_t ldk = 0, int64_t ldv = 0, int n_rot = 0);

// Optional causal prefill salience scoring & 4-way exact-pool insertion (no-op when lb.cache_cold_sets == 0).
void bnkv_prefill_pin_salient(const float * q, const float * k, const float * v, const BnkvLayerBuf & lb,
                              int N, int H, int Hkv, int D, int pos0, float scale, bool sink_zero,
                              float * sal_scratch, cudaStream_t s,
                              int64_t ldq = 0, int64_t ldk = 0, int64_t ldv = 0);

// Copy strided FP32 K/V [0..n_tok) directly into packed FP16 staging buffer (for exact current-chunk prefill).
void bnkv_copy_f32_to_f16(const float * src_k, const float * src_v, half * dst_k, half * dst_v,
                          int n_tok, int Hkv, int D, cudaStream_t s, int64_t ldk = 0, int64_t ldv = 0);

void bnkv_store_kv(const float * k, const float * v, const BnkvLayerBuf & lb, int T, int Hkv, int D,
                   const int * pos0_dev, int pos0_val, cudaStream_t s, int64_t ldk = 0, int64_t ldv = 0);

// Reconstruct n_tok FP16 K/V rows [pos0 .. pos0 + n_tok) directly in VRAM (for zero-host & ULTRA prefill staging).
// Reads exact rotated FP16 from cache_k/v on sink/local hits and E8-DSO / ULTRA on cold tokens, then applies rht_inv / bw + mu.
// When blk_mask is non-null, skips tokens with pos < tail_from whose block ((pos - pos0) / mask_ratio) is unmarked.
void bnkv_dequant_to_f16(const BnkvLayerBuf & lb, int Hkv, int D, int pos0, int n_tok,
                         half * dst_k, half * dst_v, cudaStream_t s,
                         const uint32_t * blk_mask = nullptr, int mask_ratio = 1, int tail_from = 0);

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
// Scans selected cells in a single exact-cache/quantized pass and refines only uncached misses inline (Q4_HOST).
void bnkv_sparse_decode(const float * q, const BnkvLayerBuf & lb, const float * gate, const int32_t * sel,
                        const int32_t * n_sel, float * out, int T, int H, int Hkv, int D, int ratio, int top_blocks,
                        bool has_tail, const int * pos0_dev, int pos0_val, float scale, const BnkvScratch & sc,
                        cudaStream_t s, BnkvBias bias = {}, ActQ8 * q_out = nullptr, int q_row0 = 0);

}  // namespace bnk
