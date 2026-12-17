// Mistral 5 Nano's (NemoChonk) kernels besides the matrix products (those are bnk's gemv / Gemm) and the attention
// (dense/dense_attn: 16 query heads over one KV head of 256). Activations are fp32 rows; docs/NEMOCHONK.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace bnk {

constexpr int kChonkStreams = 3;   // wide residual streams

// ---- wide residual: the streams of a row are [3][E] fp32 (row stride 3 E)
struct WideRd {
    float f[kChonkStreams] = {0, 0, 0};   // sigmoid(read_logit)
};
struct WideWr {
    float w[kChonkStreams] = {0, 0, 0};   // 2 sigmoid(write_logit)
    float r[kChonkStreams] = {1, 1, 1};   // 1 - max_forget sigmoid(-retention_logit)
};
// One pass over T rows: optionally the write S_s = S_s r_s + w_s (u + u2) (u, u2 [T][E]; u2 may be null; ww null:
// no write), then up to two reads out_i = rms_norm(sum_s f_s S_s) * norm_i (out1 null: none; rd2 null: one read).
void chonk_wide(float * S, int T, int E, const WideWr * ww, const float * u, const float * u2, const WideRd & rd1,
                const float * norm1, float * out1, const WideRd * rd2, const float * norm2, float * out2, float eps,
                cudaStream_t s);
// S[t][s][:] = x[t][:] for the three streams
void chonk_wide_init(const float * x, float * S, int T, int E, cudaStream_t s);

// ---- Gated DeltaProduct
// y[t][c] = silu(sum_i w[c][i] x[t - 3 + i][c]) over the C channels of x rows (stride ldx), with the 3 inputs
// before row 0 in state [3][C] (oldest first); the state then holds the last 3 inputs (all T rows).
void chonk_conv_silu(const float * x, int64_t ldx, float * state, const float * w, float * y, int T, int C,
                     cudaStream_t s);
// L2-normalizes the first n_vec vectors of D values of every row (stride ld): x / sqrt(sum x^2 + eps)
void chonk_l2norm(float * x, int64_t ld, int T, int n_vec, int D, float eps, cudaStream_t s);
// g[t][h] = -exp(a_log[h]) softplus(db[t][h] + dt_bias[h]) (H heads), beta[t][j] = sigmoid(db[t][H + j]) (NB)
void chonk_gdp_gates(const float * db, int64_t ld, const float * a_log, const float * dt_bias, float * g, float * beta,
                     int T, int H, int NB, cudaStream_t s);
// The recurrence over T tokens: qkv rows (stride ld) hold q [H][K], k [H][NH][K], v [H][NH][V] (q and k normed);
// per token and head the state [K][V] (fp32, state [H][K][V]) decays by exp(g), takes NH delta-rule updates
// S += beta_j k_j (v_j - S^T k_j)^T, and the output is S^T q / sqrt(K): out [T][H][V].
void chonk_gdp_rec(const float * qkv, int64_t ld, const float * g, const float * beta, float * state, float * out,
                   int T, int H, int K, int V, int NH, cudaStream_t s);
// y[t][h] = rms_norm(o[t][h] * silu(z[t][h])) * w[h] per head of V values (z rows of stride ldz)
void chonk_gated_norm(const float * o, const float * z, int64_t ldz, const float * w, float * y, int T, int H, int V,
                      float eps, cudaStream_t s);

// ---- FFNs
// x = relu(c tanh(x / c))^2 in place over rows of n (stride ld)
void chonk_relu2c(float * x, int64_t ld, int T, int n, float c, cudaStream_t s);

// ---- attention
// K/V cache rows (fp16, [cell][D]) for rows t < T at cells pos0 + t: k and v rows of stride ld
void chonk_kv_store(const float * k, const float * v, int64_t ld, half * K, half * V, const int * pos0_dev, int pos0,
                    int T, int D, cudaStream_t s);

// ---- sparse attention (DSA, chonk_dsa.cu)
// y = layer_norm(x) * w + b over rows of n
void chonk_layernorm(const float * x, int64_t ldx, const float * w, const float * b, float * y, int64_t ldy, int rows, int n,
                     float eps, cudaStream_t s);
// fp16 cache rows: dst[pos0 + t][:] = x[t][:] (D values)
void chonk_store_h(const float * x, int64_t ldx, half * dst, const int * pos0_dev, int pos0, int T, int D, cudaStream_t s);
// The indexer's selection for T queries at positions pos0..: score[t][s] = sum_h wscale w[t][h] relu(q[t][h] . IK[s]) over
// keys s <= pos0 + t (score rows of stride ld >= pos0 + T), then each row's top `topk` (every key when there are
// fewer): idx [T][topk] (-1 past cnt[t])
void chonk_dsa_select(const float * q, const float * w, float wscale, const half * IK, int T, int H, int D, int pos0, int topk,
                      float * score, int64_t ld, int32_t * idx, int * cnt, cudaStream_t s);
// MQA over each query's selected keys: q [T][H][256], K / V caches [cell][256] fp16, out [T][H][256];
// nsplit > 1 splits each query's keys over blocks (decode) through scratch
size_t chonk_sparse_attn_scratch_floats(int T, int H, int nsplit);
void chonk_sparse_attn(const float * q, const half * K, const half * V, const int32_t * idx, const int * cnt, int Ksel,
                       int T, int H, int D, float scale, float * out, float * scratch, int nsplit, cudaStream_t s);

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
    // scratch for P = T k pairs
    int32_t * ids = nullptr;         // [P]
    float * w = nullptr;             // [P]
    int32_t * plan = nullptr;        // chonk_moe_plan_ints(P, n_exp)
    int8_t * q = nullptr;            // [P][max(L, F)] int8 activations
    float * qd = nullptr;            // [P][max(L, F) / 32]
    float * h = nullptr;             // [P][F]
    float * y = nullptr;             // [P][L]
    float * out = nullptr;           // [T][L]: sum_j w_j expert_j(x)
};
size_t chonk_moe_plan_ints(int P, int n_exp);
void chonk_moe(const ChonkMoe & a, cudaStream_t s);
// tests: the routing of the last chonk_moe (ids [T][k], weights)
void chonk_moe_routing(const ChonkMoe & a, int32_t * ids_host, float * w_host, cudaStream_t s);

}  // namespace bnk
