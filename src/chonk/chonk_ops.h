// Mistral 5 Nano's (NemoChonk) kernels besides the matrix products (those are bnk's gemv / Gemm) and the attention
// (dense/dense_attn: 16 query heads over one KV head of 256). Activations are fp32 rows; docs/NEMOCHONK.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/gemv.h"
#include "kernels/moe.h"

namespace bnk {

class Gemm;

constexpr int kChonkStreams = 3;   // wide residual streams
constexpr int kChonkTcTile = 32;   // minimum token tile for tensor-core MXFP4 MoE (used to size max_blocks)

// ---- wide residual: the streams of a row are [3][E] fp32 (row stride 3 E)
struct WideRd {
    float f[kChonkStreams] = {0, 0, 0};   // sigmoid(read_logit)
};
struct WideWr {
    float w[kChonkStreams] = {0, 0, 0};   // 2 sigmoid(write_logit)
    float r[kChonkStreams] = {1, 1, 1};   // 1 - max_forget sigmoid(-retention_logit)
};
// One pass over T rows: optionally the write S_s = S_s r_s + w_s (u + u2) (u, u2 [T][E]; u2 may be null; ww null:
// no write), then up to two reads out_i = rms_norm(sum_s f_s S_s) * norm_i.
// Optional fused outputs: q1 / q2 write quantized ActQ8 (decode) and h1 / h2 write fp16 (prefill) straight from
// registers; out1 / out2 may be null when only the fused output is needed (e.g. FFN read).
// Special case: when rd2 == nullptr && out2 != nullptr, out2 receives the raw un-normed mix sum_s rd1.f[s] * S_s
// (for MTP residual capture with zero extra pass; norm1/out1/q1/h1 may all be null if only the raw mix is needed).
void chonk_wide(float * S, int T, int E, const WideWr * ww, const float * u, const float * u2, const WideRd & rd1,
                const float * norm1, float * out1, const WideRd * rd2, const float * norm2, float * out2, float eps,
                cudaStream_t s, ActQ8 * q1 = nullptr, ActQ8 * q2 = nullptr, half * h1 = nullptr, half * h2 = nullptr);
// S[t][s][:] = x[t][:] for the three streams
void chonk_wide_init(const float * x, float * S, int T, int E, cudaStream_t s);

// ---- single-stream MTP fused kernels
// Fused [rms(emb)*norm_e | rms(h)*norm_h] (or swapped if swap_eh) -> ActQ8 (decode, 2*E cols) and/or half (prefill).
void chonk_mtp_input_norm(const float * emb, const float * norm_e, const float * h, const float * norm_h, int T, int E,
                          float eps, bool swap_eh, ActQ8 * aq, half * yh, cudaStream_t s);
// Fused single-stream RMSNorm of x [T][E] with attn_norm (w1 -> out1/aq1/h1) and optional sc_norm (w2 -> out2/aq2).
// When last_only is true, out1 (fp32) and w2/out2/aq2 are written only for row T-1 into output row 0.
void chonk_mtp_dual_rmsnorm(const float * x, const float * w1, float * out1, ActQ8 * aq1, half * h1,
                            const float * w2, float * out2, ActQ8 * aq2, int T, int E, float eps, bool last_only,
                            cudaStream_t s);
// Single-row fused residual add (x += u1 [+ u2]) + RMSNorm(x) * w -> optional fp32 out + ActQ8 aq.
void chonk_mtp_add_rmsnorm(float * x, const float * u1, const float * u2, const float * w, float * out, ActQ8 * aq,
                           int E, float eps, cudaStream_t s);

// ---- Gated DeltaProduct
// y[t][c] = silu(sum_i w[c][i] x[t - 3 + i][c]) over the C channels of x rows (stride ldx), with the 3 inputs
// before row 0 in state [3][C] (oldest first); the state then holds the last 3 inputs (all T rows).
void chonk_conv_silu(const float * x, int64_t ldx, float * state, const float * w, float * y, int T, int C,
                     cudaStream_t s);
// Fused conv + silu + optional win_in save + optional state advance + L2-norm of the first n_norm_vecs vectors of D.
void chonk_conv_silu_l2norm(const float * x, int64_t ldx, float * state, float * win_in, bool advance, const float * w,
                            float * y, int T, int C, int n_norm_vecs, int D, float eps, cudaStream_t s);
// Advance n_layers GDP conv states by cnt rows from their saved win_in buffers in one launch (commit).
void chonk_conv_advance_multi(const float * const * win_in, float * const * state, int n_layers, int cnt, int C,
                              cudaStream_t s);
// Restore n_layers GDP ssm states from snapshot index snap_idx in state_hist[snap_idx] in one launch (commit).
void chonk_ssm_restore_multi(const float * const * state_hist, float * const * state, int n_layers, int snap_idx,
                             size_t elems_per_layer, cudaStream_t s);
// L2-normalizes the first n_vec vectors of D values of every row (stride ld): x / sqrt(sum x^2 + eps)
void chonk_l2norm(float * x, int64_t ld, int T, int n_vec, int D, float eps, cudaStream_t s);
// g[t][h] = -exp(a_log[h]) softplus(db[t][h] + dt_bias[h]) (H heads), beta[t][j] = sigmoid(db[t][H + j]) (NB)
void chonk_gdp_gates(const float * db, int64_t ld, const float * a_log, const float * dt_bias, float * g, float * beta,
                     int T, int H, int NB, cudaStream_t s);
// The recurrence over T tokens: qkv rows (stride ld) hold q [H][K], k [H][NH][K], v [H][NH][V] (q and k normed).
void chonk_gdp_rec(const float * qkv, int64_t ld, const float * g, const float * beta, float * state, float * out,
                   int T, int H, int K, int V, int NH, cudaStream_t s);
// Fused gates + recurrence; when state_hist != nullptr (verify window), snapshots state[t] for zero-replay commit.
// When wy_scratch != nullptr (at least chonk_gdp_wy_scratch_floats floats) and T >= 64 without snapshots, uses exact
// FP32 chunked WY prefill.
size_t chonk_gdp_wy_scratch_floats(int T, int H, int K, int V);
void chonk_gdp_rec_fused(const float * qkv, int64_t ld, const float * db, int64_t ld_db, const float * a_log,
                         const float * dt_bias, float * state, float * state_hist, float * out, int T, int H, int K,
                         int V, int NH, cudaStream_t s, float * wy_scratch = nullptr);
// y[t][h] = rms_norm(o[t][h] * silu(z[t][h])) * w[h] per head of V values (z rows of stride ldz).
// Optional fused ActQ8 (decode) or fp16 (prefill) output; y may be null when only the fused output is needed.
void chonk_gated_norm(const float * o, const float * z, int64_t ldz, const float * w, float * y, int T, int H, int V,
                      float eps, cudaStream_t s, ActQ8 * aq = nullptr, half * yh = nullptr);

// ---- FFNs
// x = relu(c tanh(x / c))^2 in place over rows of n (stride ld)
void chonk_relu2c(float * x, int64_t ld, int T, int n, float c, cudaStream_t s);
// Fused relu2c -> ActQ8 (decode) or half (prefill) without writing back fp32
void chonk_relu2c_out(const float * x, int64_t ld, int T, int n, float c, ActQ8 * aq, half * yh, cudaStream_t s);

// ---- attention
// K/V cache rows (fp16, [cell][D]) for rows t < T at cells pos0 + t: k and v rows of stride ld
void chonk_kv_store(const float * k, const float * v, int64_t ld, half * K, half * V, const int * pos0_dev, int pos0,
                    int T, int D, cudaStream_t s);
// Fused K/V fp16 cache store + optional indexer key LayerNorm & fp16 store (from stacked [k | v | ik] rows of stride ld)
void chonk_mqa_kv_ik_store(const float * kv_ik, int64_t ld, half * K, half * V, half * IK, const float * ik_w,
                           const float * ik_b, float idx_eps, const int * pos0_dev, int pos0, int T, int D, int ID,
                           cudaStream_t s);

// ---- sparse attention (DSA, chonk_dsa.cu)
// y = layer_norm(x) * w + b over rows of n; optional fused ActQ8 / half output (y may be null)
void chonk_layernorm(const float * x, int64_t ldx, const float * w, const float * b, float * y, int64_t ldy, int rows, int n,
                     float eps, cudaStream_t s, ActQ8 * aq = nullptr, half * yh = nullptr);
// fp16 cache rows: dst[pos0 + t][:] = x[t][:] (D values)
void chonk_store_h(const float * x, int64_t ldx, half * dst, const int * pos0_dev, int pos0, int T, int D, cudaStream_t s);
// Scratch size (in int32 elements) for multi-block exact DSA top-k selection on decode windows up to max_T rows.
size_t chonk_dsa_topk_scratch_ints(int max_T);
// The indexer's selection for T queries at positions pos0.. (or *pos0_dev when pos0_dev != nullptr, graph-safe).
void chonk_dsa_select(const float * q, const float * w, float wscale, const half * IK, int T, int H, int D, int pos0, int topk,
                      float * score, int64_t ld, int32_t * idx, int * cnt, cudaStream_t s,
                      const int * pos0_dev = nullptr, int max_keys = 0, int32_t * topk_scratch = nullptr);
// Prefill tensor-core indexer selection via fused mma.m8n8k4 ReLU/weight scorer + 3-pass radix top-k.
void chonk_dsa_select_tc(Gemm & gemm, const float * q, const float * w, float wscale, const half * IK, int T, int H, int D,
                         int pos0, int topk, float * score, int64_t ld, half * qh_scratch, float * dots_scratch,
                         int dots_cap_floats, int32_t * idx, int * cnt, cudaStream_t s);
// MQA over each query's selected keys: q [T][ldq] (default H*256), K / V caches [cell][256] fp16, out [T][H][256];
// optional fused ActQ8 output (aq) for decode or fp16 output (out_h) for prefill; nsplit > 1 splits keys across blocks.
size_t chonk_sparse_attn_scratch_floats(int T, int H, int nsplit);
void chonk_sparse_attn(const float * q, const half * K, const half * V, const int32_t * idx, const int * cnt, int Ksel,
                       int T, int H, int D, float scale, float * out, float * scratch, int nsplit, cudaStream_t s,
                       int64_t ldq = 0, ActQ8 * aq = nullptr, half * out_h = nullptr, bool q8_rows = false);
// q8_rows: K/V rows use the packed layout (direct cache reads, the BNK_CHONK_Q8 env); false for exact FP16
// buffers (staged bnkv prefill tiles), whatever the env says.
// VRAM-staged exact FP16 sparse prefill reading pinned host_k/host_v (or pure-VRAM WHT-6/6 dequant when zh_lb is set).
struct BnkvLayerBuf;
constexpr int kChonkBnkvStageToks = 32768;
void chonk_sparse_attn_staged(const float * q, const half * host_k, const half * host_v, half * stage_k, half * stage_v,
                              const int32_t * idx, const int * cnt, int32_t * tile_idx, int * tile_cnt,
                              float * acc_part, int Ksel, int n_tot, int T, int H, int D, float scale, float * out,
                              cudaStream_t s, int64_t ldq = 0, half * out_h = nullptr,
                              const BnkvLayerBuf * zh_lb = nullptr);

// ---- the MoE: routed pairs grouped by expert on the device (any number of rows)
struct ChonkMoe {
    // routing: logits [T][n_exp], bias [n_exp]: the top k of sigmoid + bias, weights sigmoid / sum * scale
    const float * logits = nullptr, * bias = nullptr;
    float w_scale = 1;
    int T = 0, k = 0, n_exp = 0;
    int L = 0, F = 0;                // latent width (the experts' input and output), expert FFN width
    float clamp = 16;
    const float * x = nullptr;       // [T][L] the latent input
    // MXFP4 expert matrices: up [n_exp][F][L], down [n_exp][L][F] (rows of row_bytes)
    const uint8_t * up = nullptr, * down = nullptr;
    size_t up_rb = 0, down_rb = 0;
    int up_layout = 0, down_layout = 0;   // 0: ggml, 1: R layout
    uint32_t up_off[5] = {0, 0, 0, 0, 0};
    uint32_t down_off[5] = {0, 0, 0, 0, 0};
    // optional fused RMSNorm on the MoE output (replaces separate rmsnorm_rows + quantize_act / f32_to_f16)
    const float * lat_norm = nullptr;
    float eps = 1e-5f;
    ActQ8 * out_aq = nullptr;        // decode: quantized [T][L] straight into s.act for lat_up
    half * out_h = nullptr;          // prefill: fp16 [T][L] straight into gemm.xbuf() for lat_up
    // scratch for P = T k pairs
    int32_t * ids = nullptr;         // [P]
    float * w = nullptr;             // [P]
    int32_t * plan = nullptr;        // chonk_moe_plan_ints(P, n_exp)
    int8_t * q = nullptr;            // [P][max(L, F)] int8 activations (decode)
    float * qd = nullptr;            // [P][max(L, F) / 32]
    float * h = nullptr;             // [P][F] (fallback ggml path only)
    float * y = nullptr;             // [P][L] (decode)
    float * out = nullptr;           // [T][L]: sum_j w_j expert_j(x) (may be null when fused out_aq/out_h used)
    // prefill tensor-core scratch (used when T > kMaxGemvRows and R-layout MXFP4)
    half * xh = nullptr;             // [T][L]
    half * hh = nullptr;             // [P][F]
    half * dh = nullptr;             // [P][L]
    int32_t * perm = nullptr;        // [P]
    int32_t * inv = nullptr;         // [P]
    TcItem * items_up = nullptr;     // [n_exp]
    TcItem * items_dn = nullptr;     // [n_exp]
    TcBlock * blocks = nullptr;      // [max_blocks]
    int max_blocks = 0;
};
size_t chonk_moe_plan_ints(int P, int n_exp);
int chonk_moe_tc_max_blocks(int P, int n_exp);
void chonk_moe(const ChonkMoe & a, cudaStream_t s);
// tests: the routing of the last chonk_moe (ids [T][k], weights)
void chonk_moe_routing(const ChonkMoe & a, int32_t * ids_host, float * w_host, cudaStream_t s);

// ---- hybrid VRAM/RAM MXFP4 offload MoE helpers (only invoked when offload is enabled)
void chonk_moe_offload_start(const ChonkMoe & a, const uint8_t * vram_buf, size_t blob_bytes, size_t up_bytes,
                             const int32_t * d_slot_of, int32_t * h_ids, float * h_w, float * h_lat,
                             cudaEvent_t ev_route, cudaStream_t s);
void chonk_moe_offload_combine(const ChonkMoe & a, const int32_t * d_slot_of, const float * d_cpu_out, cudaStream_t s);
void chonk_moe_tc_route(const ChonkMoe & a, int32_t * h_ids, cudaStream_t s);
void chonk_moe_tc_wave(const ChonkMoe & a, int n_blocks, bool wide_tile, cudaStream_t s);
void chonk_moe_tc_finish(const ChonkMoe & a, cudaStream_t s);

}  // namespace bnk
