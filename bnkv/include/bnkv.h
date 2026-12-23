#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace bnkv {

// bnkv: Universal training-free KV-cache compression library.
// Supports GQA, MQA, NoPE, partial-RoPE, looped MoE, sparse (QSA/DSA), and MLA models.
// No training, calibration datasets, or model-weight changes required.
// Supports D = 128 and D = 256, GQA ratios G = H / Hkv in {1, 2, 3, 4, 8, 16}, causal decode T = 1..16.
//
// Three production modes (LayerBuf::format):
//   1. FMT_Q4_HOST (default, --kv-type bnkv):
//      Dual-Regime Exact Attention (WHT-4/4 + 4-way rotated FP16 LRU cache + pinned FP16 host archive).
//      VRAM: D + 4 B/tok/KVh (3.88x at D=128, 3.94x at D=256) + 1x pinned host RAM.
//   2. FMT_E8_64 (--kv-type bnkv6):
//      High-Precision Zero-Host E8-DSO 6+4 (symmetric K64(4)/V64(4), 35.03 dB SNR on K & V, 0 B host RAM, 0 Pass 2).
//      VRAM: D + 9*D/16 + 4 B/tok/KVh (2.51x at D=128, 2.53x at D=256) + 80 exact sink/local slots.
//   3. FMT_E8_4532 (--kv-type bnkv5):
//      High-Compression Zero-Host E8-DSO 45/32 (K45(4) 31.95 dB / V32(4) 28.98 dB, 0 B host RAM, 0 Pass 2).
//      VRAM: D + 3*D/8 + 4 B/tok/KVh (2.84x at D=128, 2.88x at D=256) + 80 exact sink/local slots.

constexpr int kSinks = 16;
constexpr int kLocal = 64;
constexpr int kTile = 32;
constexpr int kMeanWarmup = 512;
constexpr int kMaxRef = 4096;
constexpr int kSplitsMax = 80;
constexpr int kSparseScoreCap = 2560;
constexpr int kDedupCap = 8192;
constexpr int kCacheColdSets = 8192;   // Default 8192 x 4-way = 32,768 exact-token slots per KV head (FMT_Q4_HOST)
constexpr int kCacheWays = 4;
constexpr int kCacheBase = kSinks + kLocal;
constexpr int kCacheCap = kCacheBase + kCacheColdSets * kCacheWays;
constexpr int kCacheZeroHostCap = kCacheBase;   // 80 exact rotated FP16 slots (16 sinks + 64 local ring)

enum Format {
    FMT_Q4_HOST = 0,          // WHT-4/4 + 4-way exact VRAM cache + pinned host FP16 Pass-2 refinement (3.88-3.94x)
    FMT_E8_64 = 1,            // Zero-Host E8-DSO K64(4)/V64(4) + RoPE-safe DiagBW + 80 sink/local slots (2.51-2.53x, 0 RAM)
    FMT_E8_4532 = 2,          // Zero-Host E8-DSO K45(4)/V32(4) + RoPE-safe DiagBW + 80 sink/local slots (2.84-2.88x, 0 RAM)
    FMT_Q6_ZERO_HOST = 1,     // Backward-compatible alias for FMT_E8_64
};

// High-plane byte count per vector for an E8-DSO mode (64 -> 9*D/32, 45 -> 7*D/32, 324 -> 5*D/32).
__host__ __device__ inline int e8_mode_qh_bytes(int mode, int D) {
    return (mode == 64) ? (9 * D / 32) : (mode == 45) ? (7 * D / 32) : (5 * D / 32);
}

// Runtime refinement probability threshold tau (default 1e-3; override with BNKV_TAU; unused in zero-host modes).
// By Markov's inequality, |{i : p_i > tau}| <= 1 / tau independent of context length N.
float default_tau();

struct LayerBuf {
    uint8_t * k_q4 = nullptr;         // [max_ctx][Hkv][D/2] in VRAM (4-bit codes or low E8-DSO bits)
    uint8_t * v_q4 = nullptr;         // [max_ctx][Hkv][D/2] in VRAM
    uint8_t * k_qh = nullptr;         // [max_ctx][Hkv][9*D/32] (FMT_E8_64) or [7*D/32] (FMT_E8_4532); nullptr for Q4_HOST
    uint8_t * v_qh = nullptr;         // [max_ctx][Hkv][9*D/32] (FMT_E8_64) or [5*D/32] (FMT_E8_4532); nullptr for Q4_HOST
    half * k_sc = nullptr;            // [max_ctx][Hkv] in VRAM
    half * v_sc = nullptr;            // [max_ctx][Hkv] in VRAM
    half * host_k = nullptr;          // [max_ctx][Hkv][D] in mapped pinned host RAM (nullptr in zero-host modes)
    half * host_v = nullptr;          // [max_ctx][Hkv][D] in mapped pinned host RAM (nullptr in zero-host modes)
    float * mu_k = nullptr;           // [Hkv][D] in VRAM
    float * mu_v = nullptr;           // [Hkv][D] in VRAM
    float * bw_k = nullptr;           // Optional [Hkv][D] in VRAM (RoPE-safe DiagBW scaling for zero-host; nullptr => 1.0)
    float * bw_v = nullptr;           // Optional [Hkv][D] in VRAM (DiagBW scaling for zero-host; nullptr => 1.0)
    half * cache_k = nullptr;         // [cache_cap][Hkv][D] in VRAM (rotated centered FP16)
    half * cache_v = nullptr;         // [cache_cap][Hkv][D] in VRAM (rotated centered FP16)
    int32_t * cache_tag = nullptr;    // [Hkv][cache_cap] in VRAM (-1 = empty)
    uint32_t * cache_stamp = nullptr; // [Hkv][cache_cap] in VRAM (4-way LRU timestamp & insert lock)
    int cache_cold_sets = kCacheColdSets;
    int cache_cap = kCacheCap;
    int format = FMT_Q4_HOST;
    bool mu_frozen = false;

    // Optional transient exact FP32 current-chunk pointers (zero-host exact current-chunk prefill staging):
    const float * pf_k = nullptr;
    const float * pf_v = nullptr;
    int pf_pos0 = 0;
    int pf_n = 0;
    int64_t pf_ldk = 0;
    int64_t pf_ldv = 0;

    __host__ __device__ __forceinline__ bool zero_host() const { return format != FMT_Q4_HOST; }
    __host__ __device__ __forceinline__ bool is_e8_64() const { return format == FMT_E8_64; }
    __host__ __device__ __forceinline__ bool is_e8_4532() const { return format == FMT_E8_4532; }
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

size_t scratch_bytes(int max_W, int H, int Hkv, int D, int max_ctx, bool zero_host = false);
void scratch_bind(Scratch & sc, void * base, int max_W, int H, int Hkv, int D, int max_ctx, bool zero_host = false);

void layer_reset(LayerBuf & lb, int Hkv, int D, cudaStream_t s = nullptr);
void cache_reset(const LayerBuf & lb, int Hkv, cudaStream_t s = nullptr);
void cache_invalidate_from(const LayerBuf & lb, int Hkv, int from_pos, cudaStream_t s = nullptr);

// Exact FP32 chunk-0 online calibration (mean + RoPE-safe Cauchy-Schwarz DiagBW) BEFORE store_kv.
// Eliminates double-quantization on chunk 0. Dims [0..n_rot) keep bw_k = 1.0 to avoid RoPE phase overfitting.
void freeze_from_f32(const float * q, const float * k, const float * v, const LayerBuf & lb,
                     int H, int Hkv, int D, int beg, int end, cudaStream_t s = nullptr,
                     int64_t ldq = 0, int64_t ldk = 0, int64_t ldv = 0, int n_rot = 0);

// Freeze causal online mean mu_k, mu_v from [mean_beg..mean_end) (typically [16..512)),
// repack [0..repack_end) into VRAM buffers, and refresh the rotated exact cache.
// In zero-host modes, runs purely in VRAM with zero host RAM reads.
void freeze_mean_and_repack(const LayerBuf & lb, int Hkv, int D, int mean_beg, int mean_end, int repack_end,
                            cudaStream_t s = nullptr);

// Copy strided FP32 K/V [0..n_tok) directly into packed FP16 staging buffer (for exact current-chunk prefill).
void copy_f32_to_f16(const float * src_k, const float * src_v, half * dst_k, half * dst_v,
                     int n_tok, int Hkv, int D, cudaStream_t s = nullptr, int64_t ldk = 0, int64_t ldv = 0);

// Store T post-norm/post-RoPE K [T, Hkv, D] and V [T, Hkv, D] (FP32) into rotated VRAM cache + WHT-4b / E8-DSO
// (and host_k/host_v when in FMT_Q4_HOST mode).
// Optional row strides ldk / ldv (in floats; 0 = packed Hkv * D) support fused QKV/MQA projection buffers directly.
void store_kv(const float * k, const float * v, const LayerBuf & lb, int T, int Hkv, int D,
              const int * pos0_dev, int pos0_val, cudaStream_t s = nullptr, int64_t ldk = 0, int64_t ldv = 0);

// Reconstruct [pos0 .. pos0 + n_tok) into packed FP16 dst_k / dst_v [n_tok][Hkv][D] directly in VRAM
// (uses exact rotated FP16 cache for sinks/local/cached hits and unrotates E8-DSO for cold tokens).
void dequant_to_f16(const LayerBuf & lb, int Hkv, int D, int pos0, int n_tok,
                    half * dst_k, half * dst_v, cudaStream_t s = nullptr);

// Full CUDA-Graph-capturable dense bnkv decode attention.
void attn_decode(const float * q, const LayerBuf & lb, const float * gate, float * out, int T, int H, int Hkv, int D,
                 const int * pos0_dev, int pos0_val, float scale, const Scratch & sc, float tau = 0.f,
                 cudaStream_t s = nullptr, Bias bias = {});

// Sparse-selection bnkv decode (block-sparse with ratio > 1 & tail, or token-sparse with ratio = 1 & no tail).
void sparse_decode(const float * q, const LayerBuf & lb, const float * gate, const int32_t * sel,
                   const int32_t * n_sel, float * out, int T, int H, int Hkv, int D, int ratio, int top_blocks,
                   bool has_tail, const int * pos0_dev, int pos0_val, float scale, const Scratch & sc, float tau = 0.f,
                   cudaStream_t s = nullptr, Bias bias = {});

}  // namespace bnkv
