#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace bnkv {

// bnkv: Dual-Regime Exact Attention (DREA) via Rotated Exact-Cache WHT-4b for ~3.9x KV-cache compression
// with near-zero accuracy loss. Supports GQA, MQA, NoPE, partial-RoPE, looped MoE, sparse (QSA/DSA), and MLA models.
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
// VRAM Rotated Exact-Token Cache (per layer, default 32K slots per KV head; configurable via cache_cold_sets):
//   - Stores H(k - mu_K) and H(v - mu_V) in exact FP16 in token-major [cache_cap][Hkv][D] layout so Pass 1
//     executes cache hits (exact FP16) and cache misses (4-bit WHT-4b) in one unified Tensor-Core pass.
//   - Slots [0 .. kSinks)           : exact attention sinks (pinned forever)
//   - Slots [kSinks .. kCacheBase)  : exact 64-token local ring (never evicted by miss inserts)
//   - Slots [kCacheBase .. cache_cap): cache_cold_sets x 4-way LRU exact cache using high-word
//     Fibonacci XOR-folded hashing.
//   - Only uncached cold misses with p_coarse > tau trigger Pass-2 UVA fetch + exact delta refinement;
//     promoted misses enter the 4-way LRU cache and become exact Pass-1 hits on subsequent steps.

constexpr int kSinks = 16;
constexpr int kLocal = 64;
constexpr int kTile = 32;
constexpr int kMeanWarmup = 512;
constexpr int kMaxRef = 4096;
constexpr int kSplitsMax = 80;
constexpr int kSparseScoreCap = 2560;
constexpr int kDedupCap = 8192;
constexpr int kCacheColdSets = 8192;   // Default 8192 x 4-way = 32,768 exact-token slots per KV head
constexpr int kCacheWays = 4;
constexpr int kCacheBase = kSinks + kLocal;
constexpr int kCacheCap = kCacheBase + kCacheColdSets * kCacheWays;

// Runtime refinement probability threshold tau (default 1e-3; override with BNKV_TAU).
// By Markov's inequality, |{i : p_i > tau}| <= 1 / tau independent of context length N.
float default_tau();

struct LayerBuf {
    uint8_t * k_q4 = nullptr;         // [max_ctx][Hkv][D/2] in VRAM
    uint8_t * v_q4 = nullptr;         // [max_ctx][Hkv][D/2] in VRAM
    half * k_sc = nullptr;            // [max_ctx][Hkv] in VRAM
    half * v_sc = nullptr;            // [max_ctx][Hkv] in VRAM
    half * host_k = nullptr;          // [max_ctx][Hkv][D] in mapped pinned host RAM (raw exact FP16)
    half * host_v = nullptr;          // [max_ctx][Hkv][D] in mapped pinned host RAM (raw exact FP16)
    float * mu_k = nullptr;           // [Hkv][D] in VRAM
    float * mu_v = nullptr;           // [Hkv][D] in VRAM
    half * cache_k = nullptr;         // [cache_cap][Hkv][D] in VRAM (rotated centered FP16)
    half * cache_v = nullptr;         // [cache_cap][Hkv][D] in VRAM (rotated centered FP16)
    int32_t * cache_tag = nullptr;    // [Hkv][cache_cap] in VRAM (-1 = empty)
    uint32_t * cache_stamp = nullptr; // [Hkv][cache_cap] in VRAM (4-way LRU timestamp & insert lock)
    int cache_cold_sets = kCacheColdSets;
    int cache_cap = kCacheCap;
    bool mu_frozen = false;
};

struct Scratch {
    int max_tiles = 0;
    int max_W = 0;
    float * q_rot = nullptr;             // [W][H][D]
    float * q_dot_mu = nullptr;          // [W][H]
    float * part_o = nullptr;            // [kSplitsMax][W][H][D] (in WHT space)
    float * part_ml = nullptr;           // [kSplitsMax][W][H][2]
    float * global_ml = nullptr;         // [W][H][2]
    float * out_coarse = nullptr;        // [W][H][D] (in WHT space)
    half * tile_max = nullptr;           // [max_tiles][W][H] per-tile max coarse logit over miss keys only
    float * sp_scores = nullptr;         // [W][H][kSparseScoreCap] FP32 coarse logit over miss keys (-FLT_MAX on hit)
    uint32_t * tile_miss_mask = nullptr; // [Hkv][max_tiles] bit j=1 iff key k0+j was a cache miss in Pass 1
    int32_t * active_tiles = nullptr;    // [Hkv][max_tiles] compact list of tiles with a cold miss > tau
    uint32_t * active_mask = nullptr;    // [Hkv][max_tiles] per-head active bitmask
    int32_t * active_cnt = nullptr;      // [Hkv] count of active cold-miss tiles
    int32_t * miss_tok = nullptr;        // [Hkv][kMaxRef] window-union deduplicated cold-miss token IDs
    uint32_t * miss_tmask = nullptr;     // [Hkv][kMaxRef] lo16 = row mask t, hi16 = head mask g
    int32_t * miss_cnt = nullptr;        // [Hkv] count of unique cold misses this step
    half * ref_ek = nullptr;             // [Hkv][kMaxRef][D] rotated exact FP16 K for cold misses
    half * ref_ev = nullptr;             // [Hkv][kMaxRef][D] rotated exact FP16 V for cold misses
    half * ref_qk = nullptr;             // [Hkv][kMaxRef][D] dequantized WHT-4b K for cold misses
    half * ref_qv = nullptr;             // [Hkv][kMaxRef][D] dequantized WHT-4b V for cold misses
    uint64_t * dedup_key = nullptr;      // [Hkv][kDedupCap] lock-free window-union miss dedup keys
    uint64_t * dedup_slot = nullptr;     // [Hkv][kDedupCap] lock-free window-union miss dedup slots
    uint32_t * step_ctr = nullptr;       // [1]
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

// Freeze causal online mean mu_k, mu_v from host_k/v[mean_beg..mean_end) (typically [16..512)),
// repack [0..repack_end) into VRAM 4-bit WHT buffers, and refresh the rotated exact cache.
void freeze_mean_and_repack(const LayerBuf & lb, int Hkv, int D, int mean_beg, int mean_end, int repack_end,
                            cudaStream_t s = nullptr);

// Store T post-norm/post-RoPE K [T, Hkv, D] and V [T, Hkv, D] (FP32) into host FP16 + rotated VRAM cache + WHT-4b.
// Optional row strides ldk / ldv (in floats; 0 = packed Hkv * D) support fused QKV/MQA projection buffers directly.
void store_kv(const float * k, const float * v, const LayerBuf & lb, int T, int Hkv, int D,
              const int * pos0_dev, int pos0_val, cudaStream_t s = nullptr, int64_t ldk = 0, int64_t ldv = 0);

// Full CUDA-Graph-capturable dense bnkv decode attention:
//   Pass 1 (unified exact rotated cache hit + WHT-4b miss scan) -> Combine (WHT space)
//   -> Cold-miss tile filter -> Tensor-Core miss collector -> UVA fetch + 4-way LRU cache insert
//   -> 80-SM parallel cold-miss delta + single inverse WHT + optional sigmoid(gate).
void attn_decode(const float * q, const LayerBuf & lb, const float * gate, float * out, int T, int H, int Hkv, int D,
                 const int * pos0_dev, int pos0_val, float scale, const Scratch & sc, float tau = 0.f,
                 cudaStream_t s = nullptr, Bias bias = {});

// Sparse-selection bnkv decode (block-sparse with ratio > 1 & tail, or token-sparse with ratio = 1 & no tail).
// Scans selected cells in a single exact-cache/WHT-4b pass and refines only uncached cold misses with p > tau.
void sparse_decode(const float * q, const LayerBuf & lb, const float * gate, const int32_t * sel,
                   const int32_t * n_sel, float * out, int T, int H, int Hkv, int D, int ratio, int top_blocks,
                   bool has_tail, const int * pos0_dev, int pos0_val, float scale, const Scratch & sc, float tau = 0.f,
                   cudaStream_t s = nullptr, Bias bias = {});

}  // namespace bnkv
