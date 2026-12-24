// CUDA kernels for Meta Muse-Glimmer (muse-glimmer):
//   - Scaleless & weighted RMSNorm (+ fused ActQ8 quantization for decode GEMVs)
//   - Fused TP all-reduce + post-norm (eps = 1e-8) + residual add + next pre-norm (eps = 1e-5) + ActQ8 / FP16
//   - Per-head QK RMSNorm + interleaved NORM RoPE (SWA layers) / NoPE (global layers) + KV store (FP16 / Q8)
//   - D=128 Tensor-Core (mma.m8n8k4) FlashAttention & split-KV decode with SWA ring buffer + fused sigmoid gate + ActQ8
//   - 2D strided logit scale + tanh softcapping, strided SwiGLU->FP16 for prefill
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/gemv.h"

namespace bnk {

// RMSNorm: y[r, i] = x[r, i] * rsqrt(mean(x[r]^2) + eps) * (w ? w[i] : 1.0f).
// In-place (y == x) is supported.
void muse_rmsnorm(const float * x, const float * w, float * y, int rows, int E, float eps, cudaStream_t s);

// RMSNorm + fused ActQ8 quantization for decode GEMVs (w may be nullptr).
void muse_rmsnorm_q(const float * x, const float * w, float * y, int rows, int E, float eps, ActQ8 & q, cudaStream_t s);

// RMSNorm directly into FP16 output (for prefill cuBLAS input).
void muse_rmsnorm_f16(const float * x, const float * w, half * y16, int rows, int E, float eps, cudaStream_t s);

// Fused initial embedding scaleless RMSNorm (in-place on res) + layer-0 attn_norm + ActQ8 (decode) or FP16 (prefill).
void muse_embd_norm_pre_q(float * res, const float * next_w, float * next_y, int rows, int E, float eps, ActQ8 & q,
                          cudaStream_t s);
void muse_embd_norm_pre_f16(float * res, const float * next_w, half * next_y16, int rows, int E, float eps,
                            cudaStream_t s);

// Fused post-norm + residual add: res[r, i] += (x[r, i] * rsqrt(mean(x[r]^2) + eps)) * w[i].
void muse_post_norm_add(float * res, const float * x, const float * w, int rows, int E, float eps, cudaStream_t s);

// Fused TP reduce + post-norm (eps1) + residual add + optional next pre-norm (eps2) + ActQ8 (decode).
// peer_f32 / peer_f16: at most one non-null (null both = single-GPU).
// next_w / next_y: if next_y != nullptr, also computes next pre-norm into next_y and quantizes into q (when q_out).
void muse_tp_post_pre_norm_q(float * res, const float * x, const float * peer_f32, const half * peer_f16,
                             const float * post_w, const float * next_w, float * next_y, int rows, int E, float eps1,
                             float eps2, ActQ8 * q_out, cudaStream_t s);

// Fused prefill TP reduce (a16 + b16 when b16 != nullptr, else x_f32) + post-norm (eps1) + residual add
// + optional next pre-norm (eps2) directly into FP16 next_y16 (when next_y16 != nullptr).
void muse_pf_post_pre_norm_f16(float * res, const float * x_f32, const half * a16, const half * b16,
                               const float * post_w, const float * next_w, half * next_y16, int rows, int E, float eps1,
                               float eps2, cudaStream_t s);

// QK RMSNorm (eps = rms_eps), optional interleaved NORM RoPE (use_rope = true on SWA layers, false on global NoPE
// layers), and KV cache store (ring > 0: cell = (pos0 + t) % ring; ring == 0: linear cell = pos0 + t).
// Modifies q [T, H, D] in place (row stride ldq, 0 => H*D); reads k, v [T, Hkv, D] (row strides ldk, ldv, 0 => Hkv*D).
void muse_qk_norm_rope_kv(float * q, const float * k, const float * v, const float * qn, const float * kn,
                          half * kcache, half * vcache, int T, int H, int Hkv, int D, int n_rot, float base,
                          const int * pos0_dev, int ring, bool use_rope, float eps, cudaStream_t s,
                          int64_t ldq = 0, int64_t ldk = 0, int64_t ldv = 0);

// In-place QK RMSNorm for NoPE global layers (used with bnkv, which stores K/V separately via bnkv_store_kv).
void muse_qk_norm_only(float * q, float * k, const float * qn, const float * kn, int T, int H, int Hkv, int D,
                       float eps, cudaStream_t s, int64_t ldq = 0, int64_t ldk = 0);

// Causal attention with fused output gate: out[t, h, d] = (softmax(q k^T * scale) v)[t, h, d] * sigmoid(gate[t, h, d]).
// window > 0: sliding window of `window` keys [max(0, qpos - window + 1), qpos] stored in a ring of `ring` cells.
// window == 0: full causal attention [0, qpos] in a linear cache (ring ignored).
// gate [T, H, D] (contiguous, separate buffer from q; nullptr disables gating).
constexpr int kMuseDecSplitsMax = 256;
int muse_decode_splits();
size_t muse_attn_scratch_floats(int T, int H, int D);

// If q_out != nullptr, fuses ActQ8 quantization directly into the combine step at row offset q_row0
// (and caller should have set q_out->T = total_T, q_out->cols = q_out->cols_pad = H * D).
void muse_attn_decode(const float * q, const half * kcache, const half * vcache, const float * gate, float * out,
                      int T, int H, int Hkv, int D, const int * pos0_dev, int window, int ring, float scale,
                      float * scratch, cudaStream_t s, ActQ8 * q_out = nullptr, int q_row0 = 0);

// If out16 != nullptr, writes FP16 output directly to out16 instead of FP32 out (eliminating f32_to_f16 before wo GEMM).
// scratch (optional): temporary float buffer enabling dynamic split-K prefill when grid CTAs under-fill SMs.
// ldq / ldgate: row strides for q / gate (0 => H*D), enabling zero-copy stacked wq_gate prefill GEMMs.
void muse_attn_prefill(const float * q, const half * kcache, const half * vcache, const float * gate, float * out,
                       int N, int H, int Hkv, int D, int pos0, int window, int ring, float scale, cudaStream_t s,
                       half * out16 = nullptr, float * scratch = nullptr, size_t scratch_floats = 0,
                       int64_t ldq = 0, int64_t ldgate = 0);

// Bit-exact FP16 prefill reading pinned host_k/host_v (or pure-VRAM WHT-6/6 dequant when zh_lb is set).
struct BnkvLayerBuf;
constexpr int kMusePfStageToks = 16384;
void muse_attn_prefill_staged(const float * q, const half * host_k, const half * host_v, half * stage_k, half * stage_v,
                              float * acc_o, float * acc_ml, float * tile_o, float * tile_ml, const float * gate,
                              int N, int H, int Hkv, int D, int pos0, float scale, cudaStream_t s, half * out16,
                              const BnkvLayerBuf * zh_lb = nullptr, int64_t ldq = 0, int64_t ldgate = 0);

// Prefill fused SwiGLU from stacked [N, 2*FF] FP32 or FP16 buffer -> [N, FF] FP16 buffer:
// out16[r, j] = (half)(silu(gu[r, j]) * gu[r, FF + j]).
void muse_swiglu_strided_f16(const float * gu, half * out16, int N, int FF, cudaStream_t s);
void muse_swiglu_strided_h16(const half * gu16, half * out16, int N, int FF, cudaStream_t s);

// 2D strided logits post-processing: for r in [0, rows), c in [0, cols):
// logits[r * ld + c] = softcap > 0 ? softcap * tanhf((v * scale) / softcap) : v * scale.
void muse_logit_scale_softcap_2d(float * logits, int rows, int64_t cols, int64_t ld, float scale, float softcap,
                                 cudaStream_t s);
void muse_logit_scale_softcap(float * logits, int64_t n, float scale, float softcap, cudaStream_t s);

// TP reduction helpers (sum partials into dst before post-norm, and vectorized f32->f16 for direct P2P push).
void muse_add_f16_pair(float * dst, const half * a, const half * b, int64_t n, cudaStream_t s);
void muse_f32_to_f16_v(const float * src, half * dst, int64_t n, cudaStream_t s);
void muse_add_f16_inplace(float * dst, const half * src16, int64_t n, cudaStream_t s);
void muse_quantize_f16_act(const half * x16, int rows, int cols, ActQ8 & q, cudaStream_t s);

// Volta Tensor-Core (mma.m8n8k4) non-causal sliding-window attention for DFlash2 (D=128, G=4, R=16, power-of-2 ring).
// Fuses ActQ8 quantization into the combine step (writing directly into q_out for wo GEMV, skipping o_ HBM write).
struct DFlashParams;
size_t muse_dflash_attn_scratch_floats(int R, int H, int D);
void muse_dflash_attn_tc(const float * q, const half * kring, const half * vring, float * scratch, float * out,
                         ActQ8 * q_out, const DFlashParams * par_dev, int R, int H, int HKV, int D, int ring, int win,
                         cudaStream_t s);
void muse_dflash_select(const int32_t * cand, const float * unary, const float * hp, const half * pre, const half * succ,
                        const DFlashParams * par_dev, int n, int K, int rank, int32_t * out, float * prob, float * qout,
                        cudaStream_t s);
// Batched DFlash2 prefill context feed: reads stacked [rows, 2*HKV*D] (K|V), applies per-head RMSNorm + NeoX RoPE
// to K, and writes FP16 K and V directly into the power-of-2 ring starting at pos0.
void muse_dflash_pf_kv_store(const float * kv_strided, const float * k_norm, half * kring, half * vring, int rows,
                             int HKV, int D, int ring, int pos0, float theta, float eps, cudaStream_t s);

}  // namespace bnk
