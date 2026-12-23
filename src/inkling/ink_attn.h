// Inkling 2's attention on the tensor cores (ink_attn.cu): prompt chunks and decode windows, split over the keys.
#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace bnk {

// scratch floats for T rows, H heads, a bias extent and up to max_splits key splits
size_t ink_attn_scratch_floats(int T, int H, int extent, int max_splits);
// out [T][H][128] = attention of q [T][H][128] over the ring caches (pos0_dev: device memory, else pos0), with the
// relative bias R [T][H][n_rel] . rel_bias [extent][n_rel] by distance minus sink [T][H], the window (0: none) and
// the sink's zero logit; nsplit key splits (combined in a second pass when > 1)
void ink_attention_tc(const float * q, const float * R, const float * sink, const half * K, const half * V, int ring,
                      const float * rel_bias, int extent, int n_rel, int window, const int * pos0_dev, int pos0,
                      int T, int H, int KVH, int D, float scale, int nsplit, float * out, float * scratch,
                      cudaStream_t s, int64_t ldq = 0, int64_t ldr = 0, int64_t lds = 0);   // the rows' strides (0: packed)

// Build the relative-position bias table [T][H][extent + 1] in log2(e) units (shared by ink_attention_tc and bnkv).
void ink_rel_table(const float * R, const float * sink, const float * rel_bias, int extent, int n_rel, int T, int H,
                   float * table, cudaStream_t s, int64_t ldr = 0, int64_t lds = 0);

// Bit-exact FP16 prefill reading pinned host_k/host_v (or pure-VRAM WHT-6/6 dequant when zh_lb is set).
struct BnkvLayerBuf;
constexpr int kInkStageTokens = 16384;
void ink_attention_prefill_staged(const float * q, const float * R, const float * sink, const half * host_k,
                                  const half * host_v, const float * rel_bias, int extent, int n_rel, int pos0, int T,
                                  int H, int KVH, int D, float scale, float * out, float * scratch, half * stage_k,
                                  half * stage_v, cudaStream_t s, int64_t ldq = 0, int64_t ldr = 0, int64_t lds = 0,
                                  const BnkvLayerBuf * zh_lb = nullptr);

// Plain attention (no bias table, no sink) over ring caches: the drafter's. uniform: every row sees what the last
// row sees (non-causal within the block). scratch: nsplit * T * H * 130 floats.
void ink_attention_plain(const float * q, int64_t ldq, const half * K, const half * V, int ring, int window,
                         const int * pos0_dev, int pos0, int T, int H, int KVH, float scale, bool uniform, int nsplit,
                         float * out, float * scratch, cudaStream_t s);

}  // namespace bnk
