#include "chonk/chonk_model.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <cuda_runtime.h>

#include "ggml.h"
#include "kernels/rfmt.h"

namespace bnk {

namespace {
std::string blk(int b, const char * name) { return "blk." + std::to_string(b) + "." + name; }
float sigmoidf_(float x) { return 1.f / (1.f + std::exp(-x)); }
}

ChonkConfig ChonkWeights::read_config(const GgufModel & g) {
    const std::string arch = g.get_str("general.architecture");
    if (arch != "nemochonk") throw std::runtime_error("nemochonk: unsupported architecture '" + arch + "'");
    const std::string A = "nemochonk.";
    ChonkConfig c;
    c.E = (int) g.get_u64(A + "embedding_length");
    c.n_block = (int) g.get_u64(A + "block_count");
    c.pattern = g.get_str(A + "layer_pattern");
    for (char ch : c.pattern) {
        if (ch == 'M' || ch == '*') {
            c.mixer.push_back(ch);
            c.ffn.push_back(0);
        } else if ((ch == '-' || ch == 'E') && !c.ffn.empty() && c.ffn.back() == 0) {
            c.ffn.back() = ch;
        } else {
            throw std::runtime_error("nemochonk: bad layer pattern " + c.pattern);
        }
    }
    if ((int) c.mixer.size() != c.n_block) throw std::runtime_error("nemochonk: the layer pattern's blocks differ from block_count");
    c.n_head = (int) g.get_u64(A + "attention.head_count");
    if (g.get_u64(A + "attention.head_count_kv") != 1) throw std::runtime_error("nemochonk: one KV head expected");
    c.head_dim = (int) g.get_u64(A + "attention.key_length");
    c.eps = (float) g.get_f64(A + "attention.layer_norm_rms_epsilon", 1e-5);
    c.gdp_h = (int) g.get_u64(A + "gdp.head_count");
    c.gdp_k = (int) g.get_u64(A + "gdp.key_length");
    c.gdp_v = (int) g.get_u64(A + "gdp.value_length");
    c.gdp_nh = (int) g.get_u64(A + "gdp.householder");
    c.conv_k = (int) g.get_u64(A + "gdp.conv_kernel");
    if (c.conv_k != 4) throw std::runtime_error("nemochonk: convolutions of 4 taps only");
    c.n_exp = (int) g.get_u64(A + "expert_count");
    c.n_used = (int) g.get_u64(A + "expert_used_count");
    c.F_exp = (int) g.get_u64(A + "expert_feed_forward_length");
    c.L = (int) g.get_u64(A + "expert_latent_length");
    c.F_dense = (int) g.get_u64(A + "feed_forward_length");
    c.F_shared = c.F_exp * (int) g.get_u64(A + "expert_shared_count", 1);
    c.w_scale = (float) g.get_f64(A + "expert_weights_scale", 1);
    c.clamp = (float) g.get_f64(A + "relu2_clamp", 16);
    c.max_forget = (float) g.get_f64(A + "wide.max_forget", 0.1);
    if (g.get_u64(A + "wide.streams") != kChonkStreams) throw std::runtime_error("nemochonk: 3 residual streams expected");
    c.idx_topk = (int) g.get_u64(A + "dsa.topk");
    c.idx_heads = (int) g.get_u64(A + "dsa.head_count");
    c.idx_dim = (int) g.get_u64(A + "dsa.key_length");
    c.idx_eps = (float) g.get_f64(A + "dsa.layer_norm_epsilon", 1e-6);
    c.mtp_depth = (int) g.get_u64(A + "mtp.depth", 0);
    c.n_vocab = (int) g.get_u64(A + "vocab_size");
    c.bos = (int) g.get_u64("tokenizer.ggml.bos_token_id", 1);
    c.eos = (int) g.get_u64("tokenizer.ggml.eos_token_id", 2);
    c.pad = (int) g.get_u64("tokenizer.ggml.padding_token_id", 11);
    return c;
}

size_t ChonkWeights::block_bytes(const GgufModel & g, int b) {
    size_t n = 0;
    const std::string pre = "blk." + std::to_string(b) + ".";
    for (const auto & t : g.tensors())
        if (t.name.compare(0, pre.size(), pre) == 0) n += t.nbytes;
    return n;
}

size_t ChonkWeights::block_expert_bytes(const GgufModel & g, int b) {
    size_t n = 0;
    const std::string up = blk(b, "ffn_up_exps");
    const std::string dn = blk(b, "ffn_down_exps");
    if (const TensorRef * t = g.find(up)) n += t->nbytes;
    if (const TensorRef * t = g.find(dn)) n += t->nbytes;
    return n;
}

QMat ChonkWeights::upload(const std::string & name, bool repack) {
    const TensorRef & t = g_->get(name);
    void * d = nullptr;
    QMat m = upload_matrix(t.data, (int) t.type, t.nrows(), t.ne[0], t.row_bytes(), repack && !is_float_format((int) t.type), &d);
    allocs_.push_back(d);
    vram_bytes += m.row_bytes * m.rows;
    return m;
}

QMat ChonkWeights::upload_stack(const std::vector<std::string> & names, bool repack) {
    std::vector<uint8_t> host;
    int64_t rows = 0, cols = -1;
    int type = -1;
    size_t rb = 0;
    for (const auto & n : names) {
        const TensorRef & t = g_->get(n);
        if (cols >= 0 && (t.ne[0] != cols || (int) t.type != type)) throw std::runtime_error("nemochonk: cannot stack " + n);
        cols = t.ne[0];
        type = (int) t.type;
        rb = t.row_bytes();
        host.insert(host.end(), t.data, t.data + t.nbytes);
        rows += t.nrows();
    }
    void * d = nullptr;
    QMat m = upload_matrix(host.data(), type, rows, cols, rb, repack && !is_float_format(type), &d);
    allocs_.push_back(d);
    vram_bytes += m.row_bytes * m.rows;
    return m;
}

const float * ChonkWeights::upload_f32(const std::string & name, size_t expect) {
    const TensorRef & t = g_->get(name);
    if (t.type != GGML_TYPE_F32) throw std::runtime_error("nemochonk: " + name + " is not F32");
    if (expect && t.nbytes / 4 != expect)
        throw std::runtime_error("nemochonk: " + name + " has " + std::to_string(t.nbytes / 4) + " values, expected " +
                                 std::to_string(expect));
    void * d = nullptr;
    if (cudaMalloc(&d, t.nbytes) != cudaSuccess || cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("nemochonk: upload failed for " + name);
    allocs_.push_back(d);
    vram_bytes += t.nbytes;
    return (const float *) d;
}

WideRd ChonkWeights::read_of(const std::string & name) {
    const TensorRef & t = g_->get(name);
    if (t.type != GGML_TYPE_F32 || t.nbytes != kChonkStreams * 4) throw std::runtime_error("nemochonk: " + name);
    WideRd r;
    for (int s = 0; s < kChonkStreams; ++s) r.f[s] = sigmoidf_(((const float *) t.data)[s]);
    return r;
}

WideWr ChonkWeights::write_of(const std::string & write, const std::string & ret) {
    const TensorRef & w = g_->get(write), & r = g_->get(ret);
    WideWr o;
    for (int s = 0; s < kChonkStreams; ++s) {
        o.w[s] = 2.f * sigmoidf_(((const float *) w.data)[s]);
        o.r[s] = 1.f - cfg.max_forget * sigmoidf_(-((const float *) r.data)[s]);
    }
    return o;
}

void ChonkWeights::load(const GgufModel & g, int b0_, int b1_, bool embed, bool head, bool verbose,
                        bool skip_routed_experts) {
    g_ = &g;
    cfg = read_config(g);
    b0 = b0_;
    b1 = b1_;
    const ChonkConfig & c = cfg;
    base.n_layer = c.n_block;
    base.n_embd = c.E;
    base.n_vocab = c.n_vocab;
    base.n_head = c.n_head;
    base.n_head_kv = 1;
    base.head_dim = c.head_dim;
    base.rms_eps = c.eps;
    base.n_expert = c.n_exp;
    base.n_expert_used = c.n_used;
    base.n_ff_exp = c.F_exp;
    base.expert_weights_scale = c.w_scale;
    base.eos_token = c.eos;
    base.pad_token = c.pad;
    blocks.resize(b1 - b0);
    for (int b = b0; b < b1; ++b) {
        ChonkBlock & B = blocks[b - b0];
        B.mixer = c.mixer[b];
        B.ffn = c.ffn[b];
        B.attn_rd = read_of(blk(b, "attn_read"));
        B.attn_wr = write_of(blk(b, "attn_write"), blk(b, "attn_ret"));
        B.attn_norm = upload_f32(blk(b, "attn_norm"), c.E);
        if (B.mixer == 'M') {
            B.qkvz = upload_stack({blk(b, "attn_q"), blk(b, "attn_k"), blk(b, "attn_v"), blk(b, "attn_z")});
            B.db = upload_stack({blk(b, "attn_decay"), blk(b, "attn_beta")}, false);
            {   // the convolution weights of q | k | v as one [C][4] array
                std::vector<float> w;
                for (const char * n : {"attn_conv_q", "attn_conv_k", "attn_conv_v"}) {
                    const TensorRef & t = g.get(blk(b, n));
                    if (t.type != GGML_TYPE_F32 || t.ne[0] != 4) throw std::runtime_error("nemochonk: " + blk(b, n));
                    w.insert(w.end(), (const float *) t.data, (const float *) t.data + t.nbytes / 4);
                }
                if ((int) w.size() != c.gdp_conv_ch() * 4) throw std::runtime_error("nemochonk: conv channels");
                void * d = nullptr;
                if (cudaMalloc(&d, w.size() * 4) != cudaSuccess) throw std::runtime_error("nemochonk: cudaMalloc");
                cudaMemcpy(d, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
                allocs_.push_back(d);
                vram_bytes += w.size() * 4;
                B.conv_w = (const float *) d;
            }
            B.a_log = upload_f32(blk(b, "attn_a_log"), c.gdp_h);
            B.dt_bias = upload_f32(blk(b, "attn_dt_bias"), c.gdp_h);
            B.o_norm = upload_f32(blk(b, "attn_o_norm"), c.gdp_od());
            B.gdp_out = upload(blk(b, "attn_out"));
        } else {
            if (g.find(blk(b, "idx_wq"))) {
                B.qkv = upload_stack({blk(b, "attn_q"), blk(b, "attn_k"), blk(b, "attn_v"), blk(b, "idx_wk")});
                B.idx_wq = upload(blk(b, "idx_wq"));
                B.idx_wts = upload(blk(b, "idx_wts"), false);
                B.idx_q_norm = upload_f32(blk(b, "idx_q_norm"), c.E);
                B.idx_q_norm_b = upload_f32(blk(b, "idx_q_norm_b"), c.E);
                B.idx_k_norm = upload_f32(blk(b, "idx_k_norm"), c.idx_dim);
                B.idx_k_norm_b = upload_f32(blk(b, "idx_k_norm_b"), c.idx_dim);
            } else {
                B.qkv = upload_stack({blk(b, "attn_q"), blk(b, "attn_k"), blk(b, "attn_v")});
            }
            B.attn_out = upload(blk(b, "attn_out"));
        }
        if (B.ffn) {
            B.ffn_rd = read_of(blk(b, "ffn_read"));
            B.ffn_wr = write_of(blk(b, "ffn_write"), blk(b, "ffn_ret"));
            B.ffn_norm = upload_f32(blk(b, "ffn_norm"), c.E);
        }
        if (B.ffn == '-') {
            B.up = upload(blk(b, "ffn_up"));
            B.down = upload(blk(b, "ffn_down"));
        } else if (B.ffn == 'E') {
            B.sc_rd = read_of(blk(b, "sc_read"));
            B.sc_norm = upload_f32(blk(b, "sc_norm"), c.E);
            B.router = upload(blk(b, "ffn_gate_inp"), false);
            B.exp_bias = upload_f32(blk(b, "exp_bias"), c.n_exp);
            B.lat_down = upload(blk(b, "lat_down"));
            B.lat_norm = upload_f32(blk(b, "lat_norm"), c.L);
            B.lat_up = upload(blk(b, "lat_up"));
            B.sh_up = upload(blk(b, "shexp_up"));
            B.sh_down = upload(blk(b, "shexp_down"));
            if (skip_routed_experts) {
                const TensorRef & tu = g.get(blk(b, "ffn_up_exps"));
                const TensorRef & td = g.get(blk(b, "ffn_down_exps"));
                if (tu.type != GGML_TYPE_MXFP4 || td.type != GGML_TYPE_MXFP4)
                    throw std::runtime_error("nemochonk: the routed experts must be MXFP4");
                if (tu.nrows() != (int64_t) c.n_exp * c.F_exp || tu.ne[0] != c.L ||
                    td.nrows() != (int64_t) c.n_exp * c.L || td.ne[0] != c.F_exp)
                    throw std::runtime_error("nemochonk: expert shapes");
                const RLayout up_L = r_layout(GGML_TYPE_MXFP4, c.L);
                const RLayout dn_L = r_layout(GGML_TYPE_MXFP4, c.F_exp);
                B.exp_up.type = GGML_TYPE_MXFP4;
                B.exp_up.rows = tu.nrows();
                B.exp_up.cols = tu.ne[0];
                B.exp_up.row_bytes = up_L.row_bytes;
                B.exp_up.layout = 1;
                B.exp_up.r_off[0] = up_L.off_a; B.exp_up.r_off[1] = up_L.off_b; B.exp_up.r_off[2] = up_L.off_c;
                B.exp_up.r_off[3] = up_L.off_d; B.exp_up.r_off[4] = up_L.off_e;
                B.exp_down.type = GGML_TYPE_MXFP4;
                B.exp_down.rows = td.nrows();
                B.exp_down.cols = td.ne[0];
                B.exp_down.row_bytes = dn_L.row_bytes;
                B.exp_down.layout = 1;
                B.exp_down.r_off[0] = dn_L.off_a; B.exp_down.r_off[1] = dn_L.off_b; B.exp_down.r_off[2] = dn_L.off_c;
                B.exp_down.r_off[3] = dn_L.off_d; B.exp_down.r_off[4] = dn_L.off_e;
            } else {
                B.exp_up = upload(blk(b, "ffn_up_exps"), true);
                B.exp_down = upload(blk(b, "ffn_down_exps"), true);
                if (B.exp_up.type != GGML_TYPE_MXFP4 || B.exp_down.type != GGML_TYPE_MXFP4)
                    throw std::runtime_error("nemochonk: the routed experts must be MXFP4");
                if (B.exp_up.rows != (int64_t) c.n_exp * c.F_exp || B.exp_up.cols != c.L ||
                    B.exp_down.rows != (int64_t) c.n_exp * c.L || B.exp_down.cols != c.F_exp)
                    throw std::runtime_error("nemochonk: expert shapes");
            }
        }
    }
    if (embed) tok_embd = upload("token_embd.weight", false);
    if (head) {
        output = upload("output.weight");
        output_norm = upload_f32("output_norm.weight", c.E);
        out_rd = read_of("out_read");
    }
    if (verbose)
        fprintf(stderr, "bnk: nemochonk: blocks %d-%d%s%s: %.2f GiB of weights\n", b0, b1 - 1, embed ? " + embedding" : "",
                head ? " + head" : "", vram_bytes / double(1 << 30));
}

ChonkWeights::~ChonkWeights() {
    for (void * p : allocs_) cudaFree(p);
}

}  // namespace bnk
