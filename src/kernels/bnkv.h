#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/gemv.h"

namespace bnk {

// Universal bnkv (Single-Pass Exact-Cache WHT-4b Attention) configuration & device buffers for one attention layer.
// Architecture-agnostic: supports D = 128 or D = 256, any GQA ratio G = H / Hkv, causal decode T = 1..16.
//
// VRAM storage per (pos, hk):
//   - k_q4, v_q4: D / 2 bytes (4-bit centered WHT Lloyd-Max nibbles, 16-byte aligned for 128-bit LDG)
//   - k_sc, v_sc: 2 bytes (1 FP16 unbiased scale per vector)
//   Total VRAM per (token, kv_head) = D + 4 bytes vs 4*D bytes FP16 (3.88x at D=128, 3.94x at D=256).
//
// Host RAM storage (cudaHostAllocMapped, zero-copy UVA):
//   - host_k, host_v: exact FP16 [ctx][Hkv][D] (used for exact prefill tiles and rare cold-miss refinement).
//
// VRAM Rotated Exact-Token Cache (per layer, ~4 MB at D=128 Hkv=1):
//   - Stores H(k - mu_K) and H(v - mu_V) in exact FP16 for sinks [0..16), local window [pos-64..pos],
//     and a 4-way XOR-folded hot cache of 8,192 slots per KV head.
//   - Pass 1 reads exact rotated FP16 directly on cache hits and 4-bit WHT-4b on cache misses in a single
//     unified Tensor-Core pass; only uncached misses with p_coarse > tau trigger inline host refinement.

constexpr int kBnkvSinks = 16;          // First 16 tokens pinned in exact rotated FP16
constexpr int kBnkvLocal = 64;          // Last 64 tokens pinned in exact rotated FP16 local ring
constexpr int kBnkvTile = 32;           // Tile size for Pass 1 & exact tile_max summary
constexpr int kBnkvMeanWarmup = 512;    // Freeze online running mean mu_K, mu_V at pos == 512 from [16..512)
constexpr int kBnkvMaxRef = 4096;       // Max unique cold misses refined per KV head per decode step
constexpr int kBnkvSplitsMax = 80;      // Max split-KV partitions in Pass 1 (80 * 2 = 160 CTAs = 2 CTAs/SM on V100)
constexpr int kBnkvSparseScoreCap = 2560; // Max sparse keys saved per (t, h) for fused single-pass miss check
constexpr int kBnkvDedupCap = 8192;       // Power-of-2 lock-free window-union miss dedup table per KV head
constexpr int kBnkvCacheColdSets = 8192;  // 8192 x 4-way = 32,768 cold exact-token slots per KV head
constexpr int kBnkvCacheWays = 4;
constexpr int kBnkvCacheBase = kBnkvSinks + kBnkvLocal;  // 80 dedicated sink + local slots
constexpr int kBnkvCacheZeroHostCap = kBnkvCacheBase;    // Zero-host WHT-6/6 needs only 80 exact sink+local slots
constexpr int kBnkvCacheCap = kBnkvCacheBase + kBnkvCacheColdSets * kBnkvCacheWays;  // 32,848 slots (host-backed)

enum BnkvFormat : int {
    BNKV_FMT_Q4_HOST = 0,       // Dual-Regime Exact Attention: WHT-4/4 + 4-way LRU cache + pinned FP16 host archive (3.88-3.94x)
    BNKV_FMT_Q6_ZERO_HOST = 1,  // Pure-VRAM Zero-Host: WHT-6/6 + 80 exact rotated FP16 sink/local slots, 0 host RAM, 0 Pass 2 (2.61-2.64x)
};

// Runtime refinement threshold tau (p_coarse > tau on a cache miss triggers exact FP16 refinement in Q4_HOST mode).
// Default 1e-3 (much tighter KL than Q8). Override with BNK_BNKV_TAU.
float bnkv_tau();

// Per-layer persistent bnkv state (pointers owned by engine Seq / ElasticBuf).
struct BnkvLayerBuf {
    uint8_t * k_q4 = nullptr;     // [max_ctx][Hkv][D/2] in VRAM (4-bit nibbles, or low 4 bits in Q6_ZERO_HOST)
    uint8_t * v_q4 = nullptr;     // [max_ctx][Hkv][D/2] in VRAM
    uint8_t * k_qh = nullptr;     // [max_ctx][Hkv][D/4] in VRAM (high 2 bits for Q6_ZERO_HOST; nullptr for Q4_HOST)
    uint8_t * v_qh = nullptr;     // [max_ctx][Hkv][D/4] in VRAM
    half * k_sc = nullptr;        // [max_ctx][Hkv] in VRAM
    half * v_sc = nullptr;        // [max_ctx][Hkv] in VRAM
    half * host_k = nullptr;      // [max_ctx][Hkv][D] in pinned mapped host RAM (nullptr in Q6_ZERO_HOST)
    half * host_v = nullptr;      // [max_ctx][Hkv][D] in pinned mapped host RAM (nullptr in Q6_ZERO_HOST)
    float * mu_k = nullptr;       // [Hkv][D] in VRAM (exact FP32 mean, 0 before warmup)
    float * mu_v = nullptr;       // [Hkv][D] in VRAM (exact FP32 mean, 0 before warmup)
    // VRAM Rotated Exact-Token Cache in token-major [cache_cap][Hkv][D] layout:
    // holds H(k - mu_K) and H(v - mu_V) in FP16 so Pass 1 executes cache hits and quantized misses in one space!
    half * cache_k = nullptr;     // [cache_cap][Hkv][D] in VRAM
    half * cache_v = nullptr;     // [cache_cap][Hkv][D] in VRAM
    int32_t * cache_tag = nullptr;    // [Hkv][cache_cap] in VRAM (-1 = empty)
    uint32_t * cache_stamp = nullptr; // [Hkv][cache_cap] in VRAM (LRU-like stamp & conflict-free insert lock)
    int cache_cold_sets = kBnkvCacheColdSets;
    int cache_cap = kBnkvCacheCap;
    int format = BNKV_FMT_Q4_HOST;
    bool mu_frozen = false;

    __host__ __device__ bool zero_host() const { return format == BNKV_FMT_Q6_ZERO_HOST; }
};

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
};

size_t bnkv_scratch_bytes(int max_W, int H, int Hkv, int D, int max_ctx, bool zero_host = false);
void bnkv_scratch_bind(BnkvScratch & sc, void * base, int max_W, int H, int Hkv, int D, int max_ctx,
                       bool zero_host = false);

void bnkv_layer_reset(BnkvLayerBuf & lb, int Hkv, int D, cudaStream_t s);
void bnkv_cache_reset(const BnkvLayerBuf & lb, int Hkv, cudaStream_t s);
void bnkv_cache_invalidate_from(const BnkvLayerBuf & lb, int Hkv, int from_pos, cudaStream_t s);

void bnkv_freeze_mean_and_repack(const BnkvLayerBuf & lb, int Hkv, int D, int mean_beg, int mean_end,
                                 int repack_end, cudaStream_t s);

void bnkv_store_kv(const float * k, const float * v, const BnkvLayerBuf & lb, int T, int Hkv, int D,
                   const int * pos0_dev, int pos0_val, cudaStream_t s, int64_t ldk = 0, int64_t ldv = 0);

// Reconstruct n_tok FP16 K/V rows [pos0 .. pos0 + n_tok) directly in VRAM (for zero-host prefill staging).
// Reads exact rotated FP16 from cache_k/v on sink/local hits and WHT-6/6 on cold tokens, then applies rht_inv + mu.
void bnkv_dequant_to_f16(const BnkvLayerBuf & lb, int Hkv, int D, int pos0, int n_tok,
                         half * dst_k, half * dst_v, cudaStream_t s);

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
// Scans selected cells in a single exact-cache/WHT-4b pass and refines only uncached misses inline.
void bnkv_sparse_decode(const float * q, const BnkvLayerBuf & lb, const float * gate, const int32_t * sel,
                        const int32_t * n_sel, float * out, int T, int H, int Hkv, int D, int ratio, int top_blocks,
                        bool has_tail, const int * pos0_dev, int pos0_val, float scale, const BnkvScratch & sc,
                        cudaStream_t s, BnkvBias bias = {}, ActQ8 * q_out = nullptr, int q_row0 = 0);

}  // namespace bnk
