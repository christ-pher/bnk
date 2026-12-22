#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace bnkv {

// bnkv: Dual-Regime Exact Attention for ~3.9x KV-cache compression with near-zero accuracy loss.
// Supports GQA, MQA, NoPE, partial-RoPE, looped MoE, sparse (QSA/DSA), and MLA models.
//
// No training, calibration datasets, or model-weight changes required.
// Supports D = 128 and D = 256, GQA ratios G = H / Hkv in {1, 2, 3, 4, 8, 16}, causal decode T = 1..16.
//
// VRAM layout per (token, kv_head):
//   - k_q4, v_q4 : D / 2 bytes (4-bit centered RHT Lloyd-Max nibbles, 16-byte aligned for 128-bit LDG)
//   - k_sc, v_sc : 2 bytes (1 FP16 optimal linear scale per vector)
//   Total VRAM   : D + 4 bytes/tok/KVh vs 4*D bytes FP16 (3.88x at D=128, 3.94x at D=256)
//
// Exact Host RAM backing (cudaHostAllocMapped | cudaHostAllocPortable, zero-copy UVA):
//   - host_k, host_v : exact FP16 [max_ctx][Hkv][D]
//
// VRAM Exact-Token Cache (per layer, adaptive 8K to 64K+ slots per KV head):
//   - Token-major layout [cache_cap][Hkv][D] for cache_k, cache_v; head-major [Hkv][cache_cap] for tags/stamps.
//   - Slots [0 .. kSinks)           : exact attention sinks (pinned forever)
//   - Slots [kSinks .. kCacheBase)  : exact 64-token local ring (never evicted by Pass-2)
//   - Slots [kCacheBase .. cache_cap): cache_cold_sets x 4-way set-associative exact cache using high-word
//     Fibonacci XOR-folded hashing.
//
// Adaptive Dual-Mode (optional, enabled when direct_cap > 0):
//   - Regime A (pos <= direct_cap): slots [kCacheBase .. kCacheBase + direct_cap) serve directly as a contiguous
//     [direct_cap][Hkv][D] native FP16 KV cache (0.0% overhead, 0.00000 KL, native VRAM prefill).
//   - Regime B (pos > direct_cap): one-shot spill_direct_to_compressed() mirrors [0..pos) to host_k/v, packs
//     k_q4/v_q4 at HBM speed, and tags all [0..pos) in-place as warm 4-way exact cache hits with zero cold-cache
//     data movement (enabled by the bijective hi==0 property of high-word XOR-folded hashing).

constexpr int kSinks = 16;
constexpr int kLocal = 64;
constexpr int kTile = 32;
constexpr int kMeanWarmup = 512;
constexpr int kMaxRef = 4096;
constexpr int kSplitsMax = 80;
constexpr int kPass0Splits = 3;
constexpr int kSparseScoreCap = 2560;
constexpr int kDedupCap = 8192;
constexpr int kCacheColdSets = 2048;
constexpr int kCacheWays = 4;
constexpr int kCacheBase = kSinks + kLocal;
constexpr int kCacheCap = kCacheBase + kCacheColdSets * kCacheWays;

// Hardware-adaptive VRAM cache and dual-mode spillover plan (computed once at engine init).
struct CachePlan {
    int cache_cold_sets = kCacheColdSets;  // power-of-2 4-way sets
    int cache_cap = kCacheCap;             // kCacheBase + 4 * cache_cold_sets
    int direct_cap = 0;                    // <= 4 * cache_cold_sets (0 = pure compressed mode)
    size_t vram_per_layer = 0;             // bytes for cache_k + cache_v + cache_tag + cache_stamp (all Hkv heads)
};

// Automatically picks the largest power-of-2 4-way exact cache (and matching native FP16 direct_cap)
// that fits inside avail_cache_bytes across (n_layers * n_slots), honoring BNKV_CACHE_K / BNKV_DIRECT.
CachePlan plan_cache(int max_ctx, int n_layers, int n_slots, int Hkv, int D, size_t avail_cache_bytes);

// Runtime refinement probability threshold tau (default 1e-3; override with BNKV_TAU).
// By Markov's inequality, |{i : p_i > tau}| <= 1 / tau independent of context length N.
float default_tau();

struct LayerBuf {
    uint8_t * k_q4 = nullptr;         // [max_ctx][Hkv][D/2] in VRAM
    uint8_t * v_q4 = nullptr;         // [max_ctx][Hkv][D/2] in VRAM
    half * k_sc = nullptr;            // [max_ctx][Hkv] in VRAM
    half * v_sc = nullptr;            // [max_ctx][Hkv] in VRAM
    half * host_k = nullptr;          // [max_ctx][Hkv][D] in mapped pinned host RAM
    half * host_v = nullptr;          // [max_ctx][Hkv][D] in mapped pinned host RAM
    float * mu_k = nullptr;           // [Hkv][D] in VRAM
    float * mu_v = nullptr;           // [Hkv][D] in VRAM
    half * cache_k = nullptr;         // [cache_cap][Hkv][D] in VRAM (token-major)
    half * cache_v = nullptr;         // [cache_cap][Hkv][D] in VRAM (token-major)
    int32_t * cache_tag = nullptr;    // [Hkv][cache_cap] in VRAM (-1 = empty)
    uint32_t * cache_stamp = nullptr; // [Hkv][cache_cap] in VRAM
    int cache_cold_sets = kCacheColdSets;
    int cache_cap = kCacheCap;
    int direct_cap = 0;
    bool direct_active = false;
    bool mu_frozen = false;

    __host__ __device__ __forceinline__ half * direct_k(int Hkv, int D) const {
        return cache_k ? (cache_k + (int64_t) kCacheBase * Hkv * D) : nullptr;
    }
    __host__ __device__ __forceinline__ half * direct_v(int Hkv, int D) const {
        return cache_v ? (cache_v + (int64_t) kCacheBase * Hkv * D) : nullptr;
    }
};

struct Scratch {
    int max_tiles = 0;
    int max_W = 0;
    float * q_rot = nullptr;          // [W][H][D]
    float * q_dot_mu = nullptr;       // [W][H]
    float * part_o = nullptr;         // [(kSplitsMax + kPass0Splits)][W][H][D]
    float * part_ml = nullptr;        // [(kSplitsMax + kPass0Splits)][W][H][2]
    float * global_ml = nullptr;      // [W][H][2]
    float * out_coarse = nullptr;     // [W][H][D]
    half * tile_max = nullptr;        // [max_tiles][W][H] block-coalesced per-tile max logit
    int32_t * active_tiles = nullptr; // [Hkv][max_tiles] compact list of active tiles
    uint32_t * active_mask = nullptr; // [Hkv][max_tiles] per-head active bitmask
    int32_t * active_cnt = nullptr;   // [Hkv] count of active tiles
    int32_t * ref_tok = nullptr;      // [Hkv][kMaxRef]
    uint32_t * ref_tmask = nullptr;   // [Hkv][kMaxRef] dense: head mask; sparse: row mask (lo16) | head mask (hi16)
    int32_t * ref_cidx = nullptr;     // [Hkv][kMaxRef] >=0: zero-copy VRAM cache slot; -1: read from ref_k/ref_v
    int32_t * ref_cnt = nullptr;      // [Hkv]
    half * ref_k = nullptr;           // [Hkv][kMaxRef][D] fallback exact FP16 K (all-pinned miss only)
    half * ref_v = nullptr;           // [Hkv][kMaxRef][D] fallback exact FP16 V (all-pinned miss only)
    uint8_t * ref_miss = nullptr;     // [Hkv][kMaxRef]
    int32_t * miss_idx = nullptr;     // [Hkv][kMaxRef] compact list of cache-miss indices
    int32_t * miss_cnt = nullptr;     // [Hkv]
    uint64_t * dedup_key = nullptr;   // [Hkv][kDedupCap] lock-free window-union deduplication keys
    uint64_t * dedup_slot = nullptr;  // [Hkv][kDedupCap] lock-free window-union deduplication slots
    uint32_t * step_ctr = nullptr;    // [1]
};

// Optional architecture-specific attention modifiers (relative logit bias, virtual zero sink, strided Q/gate,
// or interleaved q|gate layout [T][H][2*D]).
struct Bias {
    const float * table = nullptr; // [T][H][extent + 1] additive logit bias in log2(e) units (d >= extent -> [extent])
    int extent = 0;                // distance threshold for table lookup
    bool sink_zero = false;        // include virtual 0.0 logit in softmax denominator
    int64_t ldq = 0;               // optional row stride of q in floats (0 = packed H * D)
    bool interleaved_gate = false; // gate is qfull [T][H][2*D] where gate sits in [D..2*D) of each head
    int64_t ldg = 0;               // optional row stride of gate in floats (0 = packed H * D, ignored if interleaved_gate)
};

size_t scratch_bytes(int max_W, int H, int Hkv, int D, int max_ctx);
void scratch_bind(Scratch & sc, void * base, int max_W, int H, int Hkv, int D, int max_ctx);

void layer_reset(LayerBuf & lb, int Hkv, int D, cudaStream_t s = nullptr);
void cache_reset(const LayerBuf & lb, int Hkv, cudaStream_t s = nullptr);
void cache_invalidate_from(const LayerBuf & lb, int Hkv, int from_pos, cudaStream_t s = nullptr);

// One-shot seamless spillover from Regime A (native FP16 in direct_k/v) to Regime B (WHT-4b + 4-way exact cache).
// Mirrors [0..n_existing) to host_k/v, freezes mean and packs k_q4/v_q4 at HBM speed, and tags all [0..n_existing)
// in-place as warm 4-way exact cache hits with zero cold-cache data movement.
void spill_direct_to_compressed(LayerBuf & lb, int n_existing, int Hkv, int D, cudaStream_t s = nullptr);

// Freeze causal online mean mu_k, mu_v from host_k/v[mean_beg..mean_end) (typically [16..512))
// and repack [0..repack_end) into VRAM 4-bit WHT buffers. Called once per conversation at pos >= 512.
void freeze_mean_and_repack(const LayerBuf & lb, int Hkv, int D, int mean_beg, int mean_end, int repack_end,
                            cudaStream_t s = nullptr);

// Store T post-norm/post-RoPE K [T, Hkv, D] and V [T, Hkv, D] (FP32) into host FP16 + VRAM cache + VRAM WHT-4b.
// Optional row strides ldk / ldv (in floats; 0 = packed Hkv * D) support fused QKV/MQA projection buffers directly.
void store_kv(const float * k, const float * v, const LayerBuf & lb, int T, int Hkv, int D,
              const int * pos0_dev, int pos0_val, cudaStream_t s = nullptr, int64_t ldk = 0, int64_t ldv = 0);

// Full CUDA-Graph-capturable dense bnkv decode attention:
//   Pass 0 (TC / smem exact sinks+local) -> Pass 1 (WHT-4b split-KV scan) -> Combine (1 inverse WHT)
//   -> Warp-coalesced tile filter -> Window-Union Exact Collector -> VRAM Cache / UVA Fetch
//   -> Split-K Exact Delta Refinement + optional sigmoid(gate) -> Race-free Cache Writeback.
void attn_decode(const float * q, const LayerBuf & lb, const float * gate, float * out, int T, int H, int Hkv, int D,
                 const int * pos0_dev, int pos0_val, float scale, const Scratch & sc, float tau = 0.f,
                 cudaStream_t s = nullptr, Bias bias = {});

// Sparse-selection bnkv decode (block-sparse with ratio > 1 & tail, or token-sparse with ratio = 1 & no tail).
// Scans selected cells from VRAM WHT-4b and refines tokens with p > tau to exact FP16.
void sparse_decode(const float * q, const LayerBuf & lb, const float * gate, const int32_t * sel,
                   const int32_t * n_sel, float * out, int T, int H, int Hkv, int D, int ratio, int top_blocks,
                   bool has_tail, const int * pos0_dev, int pos0_val, float scale, const Scratch & sc, float tau = 0.f,
                   cudaStream_t s = nullptr, Bias bias = {});

}  // namespace bnkv
