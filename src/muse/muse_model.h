// Meta Muse-Glimmer (GGUF architecture "muse-glimmer": Muse-Glimmer-1.5-30B and 1.0):
// hyper-parameters from GGUF metadata and every weight of a tensor-parallel rank in VRAM.
//
// Architecture (llama.cpp src/models/muse-glimmer.cpp):
//   - Dense causal transformer: 52 layers, E = 6656, FF = 19968, H = 32, Hkv = 2, D = 128, V = 202048
//   - Scaleless RMSNorm (eps = rms_eps) immediately after token embedding
//   - 3:1 hybrid attention: 3 local SWA layers (window = 2048, interleaved NORM RoPE theta = 500k)
//     followed by 1 global full-attention layer (NoPE, no positional embedding)
//   - QK-norm per head (qk_scale_factor folded into attn_q_norm.weight at GGUF conversion)
//   - Attention output gate: attn_out * sigmoid(attn_gate @ attn_inp) before attn_output
//   - Sandwich RMSNorms: pre-norm (eps = rms_eps) and post-norm (eps = post_norm_eps = 1e-8) on both
//     attention and SwiGLU FFN branches (weight + 1 folded at GGUF conversion)
//   - Output: RMSNorm -> lm_head -> * logit_scale -> softcap * tanh(x / softcap)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/gguf_model.h"
#include "core/model.h"
#include "kernels/gemv.h"

namespace bnk {

struct MuseConfig {
    int n_layer = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_vocab = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_rot = 0;
    float rms_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float rope_base = 500000.f;
    int n_swa = 2048;
    std::vector<bool> swa;          // [n_layer]: true = sliding window + NORM RoPE, false = global NoPE
    float logit_scale = 1.f;
    float softcap = 0.f;
    int eos_token = 0;
    int eot_token = 0;
    int pad_token = 0;
    int bos_token = 0;
    // Tensor-parallel slice of this rank
    int tp_n = 1, tp_rank = 0;
    int vocab0 = 0, vocab_n = 0;    // LM head rows owned by this rank

    int q_dim() const { return n_head * head_dim; }
    int kv_dim() const { return n_head_kv * head_dim; }
    int n_swa_layers() const {
        int c = 0;
        for (bool b : swa) c += b;
        return c;
    }
    int n_full_layers() const { return n_layer - n_swa_layers(); }
};

struct MuseLayer {
    bool swa = true;
    // Device FP32 norm vectors
    const float * attn_norm = nullptr;       // [E]
    const float * attn_post_norm = nullptr;  // [E]
    const float * ffn_norm = nullptr;        // [E]
    const float * ffn_post_norm = nullptr;   // [E]
    const float * q_norm = nullptr;          // [D]
    const float * k_norm = nullptr;          // [D]
    // Attention projections (row-split for q/k/v/gate, col-split for o under TP)
    QMat wq, wk, wv, wgate, wo;
    QMat wq_gate;   // wq | wgate stacked when compatible (one launch in decode)
    QMat wkv;       // wk | wv stacked when compatible (one launch in decode)
    // Dense SwiGLU FFN (row-split for gate/up, col-split for down under TP)
    QMat gate, up, gu, down;
};

struct MuseModel {
    MuseConfig cfg;     // full model dimensions
    MuseConfig lc;      // this TP rank's slice dimensions
    Config base;        // EngineApi::cfg() view
    GgufModel gguf;
    std::vector<MuseLayer> layers;
    QMat tok_embd;      // page-locked host RAM (shared across TP ranks) or VRAM
    QMat output;        // [lc.vocab_n][E]
    const float * output_norm = nullptr;  // [E]
    size_t vram_bytes = 0;

    // Load weights for this TP rank. If shared_embd != nullptr, reuses rank 0's portable mapped token table.
    void load(const std::string & path, bool verbose, int tp_n = 1, int tp_rank = 0, const QMat * shared_embd = nullptr);
    ~MuseModel();

    using Ranges = std::vector<std::pair<int64_t, int64_t>>;

private:
    std::vector<void *> device_allocs_;
    std::vector<void *> host_allocs_;
    float global_scale(const std::string & wname) const;
    QMat upload_tensor_raw(const TensorRef & t, bool repack);
    QMat upload_tensor(const TensorRef & t, bool repack);
    QMat upload(const std::string & name, bool required = true);
    QMat upload_rows(const std::string & name, const Ranges & rows);
    QMat upload_cols(const std::string & name, const Ranges & cols);
    QMat upload_rows2(const std::string & na, const std::string & nb, const Ranges & ra, const Ranges & rb,
                      QMat & a, QMat & b);
    const float * upload_f32(const std::string & name, int64_t expect);
};

MuseConfig load_muse_config(const GgufModel & g);

}  // namespace bnk
