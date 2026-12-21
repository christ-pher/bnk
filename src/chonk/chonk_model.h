// Mistral 5 Nano (GGUF architecture "nemochonk", tools/convert_nemochonk.py): hyper-parameters and the weights of a
// range of blocks on one GPU (a pipeline stage). docs/NEMOCHONK.md describes the model.
#pragma once

#include <string>
#include <vector>

#include "chonk/chonk_ops.h"
#include "core/gguf_model.h"
#include "core/model.h"
#include "kernels/gemv.h"

namespace bnk {

struct ChonkConfig {
    int E = 0, n_block = 0, n_vocab = 0;
    std::string pattern;              // the sublayers: M (GDP) / * (sparse MQA) mixers, - (dense) / E (MoE) FFNs
    std::vector<char> mixer, ffn;     // per block: 'M' / '*', and '-' / 'E' / 0 (none)
    int n_head = 0, head_dim = 0;     // MQA: query heads over one KV head
    float eps = 1e-5f;
    int gdp_h = 0, gdp_k = 0, gdp_v = 0, gdp_nh = 0, conv_k = 4;
    int n_exp = 0, n_used = 0, F_exp = 0, L = 0, F_dense = 0, F_shared = 0;
    float w_scale = 1, clamp = 16, max_forget = 0.1f;
    int idx_topk = 0, idx_heads = 0, idx_dim = 0;
    float idx_eps = 1e-6f;
    int mtp_depth = 0;
    int bos = 1, eos = 2, pad = 11;

    int gdp_qd() const { return gdp_h * gdp_k; }
    int gdp_kd() const { return gdp_h * gdp_nh * gdp_k; }
    int gdp_vd() const { return gdp_h * gdp_nh * gdp_v; }
    int gdp_od() const { return gdp_h * gdp_v; }                    // the output (and gate) width
    int gdp_conv_ch() const { return gdp_qd() + gdp_kd() + gdp_vd(); }
    int q_dim() const { return n_head * head_dim; }
};

struct ChonkBlock {
    char mixer = 'M', ffn = 0;
    WideRd attn_rd;
    WideWr attn_wr;
    const float * attn_norm = nullptr;
    // GDP: q | k | v | z (the output gate) stacked, decay | beta (F32), the q | k | v convolution [C][4]
    QMat qkvz, db, gdp_out;
    const float * conv_w = nullptr, * a_log = nullptr, * dt_bias = nullptr, * o_norm = nullptr;
    // sparse MQA: q | k | v stacked; the indexer (DSA)
    QMat qkv, attn_out;
    QMat idx_wq, idx_wk, idx_wts;
    const float * idx_q_norm = nullptr, * idx_q_norm_b = nullptr, * idx_k_norm = nullptr, * idx_k_norm_b = nullptr;
    // the FFN's read and write
    WideRd ffn_rd;
    WideWr ffn_wr;
    const float * ffn_norm = nullptr;
    // dense FFN
    QMat up, down;
    // MoE: the shortcut read (the routed experts' input, taken at the block's start), router (F32), latent
    // projections, the shared expert and the routed experts (MXFP4, [n_exp][F][L] and [n_exp][L][F])
    WideRd sc_rd;
    const float * sc_norm = nullptr;
    QMat router;
    const float * exp_bias = nullptr;
    QMat lat_down, lat_up;
    const float * lat_norm = nullptr;
    QMat sh_up, sh_down;
    QMat exp_up, exp_down;
};

class ChonkWeights {
public:
    ChonkConfig cfg;
    Config base;                   // what the generator and the server read
    int b0 = 0, b1 = 0;            // this stage's blocks [b0, b1)
    std::vector<ChonkBlock> blocks;   // [b1 - b0]
    QMat tok_embd;                 // stage 0
    QMat output;                   // last stage
    const float * output_norm = nullptr;
    WideRd out_rd;
    size_t vram_bytes = 0;

    static ChonkConfig read_config(const GgufModel & g);
    // the blocks [b0, b1) of the model in `g` onto the current GPU (plus the embedding / the head);
    // when skip_routed_experts is true (hybrid offload mode), ffn_up_exps / ffn_down_exps stay in host RAM
    void load(const GgufModel & g, int b0, int b1, bool embed, bool head, bool verbose,
              bool skip_routed_experts = false);
    // the bytes a block's weights take on the GPU (the stage split)
    static size_t block_bytes(const GgufModel & g, int b);
    static size_t block_expert_bytes(const GgufModel & g, int b);
    ~ChonkWeights();

private:
    std::vector<void *> allocs_;
    const GgufModel * g_ = nullptr;
    QMat upload(const std::string & name, bool repack = true);
    QMat upload_stack(const std::vector<std::string> & names, bool repack = true);
    const float * upload_f32(const std::string & name, size_t expect);
    WideRd read_of(const std::string & name);
    WideWr write_of(const std::string & write, const std::string & ret);
};

}  // namespace bnk
