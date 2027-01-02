#include <cmath>
#include <map>
#include "core/model.h"

#include <cstdio>
#include <stdexcept>

#include <cuda_runtime.h>
#include <sys/mman.h>

#include "core/util.h"
#include "ggml.h"
#include <vector>
#include <cstdlib>

namespace bnk {

Config load_config(const GgufModel & g) {
    const std::string arch = g.get_str("general.architecture");
    if (arch != "qwen4exp") throw std::runtime_error("unsupported architecture '" + arch + "' (expected qwen4exp)");
    auto k = [&](const char * s) { return arch + "." + s; };
    Config c;
    // block_count includes the MTP ("nextn") prediction blocks some files carry after the trunk (e.g.
    // CYBER-FROST-3.8: 49 = 48 + 1); the trunk is what runs here, the draft layer comes from --mtp
    const int nextn = (int) g.get_u64(k("nextn_predict_layers"), 0);
    c.n_layer = (int) g.get_u64(k("block_count")) - nextn;
    if (c.n_layer <= 0) throw std::runtime_error("block_count does not exceed nextn_predict_layers");
    c.n_embd = (int) g.get_u64(k("embedding_length"));
    c.n_head = (int) g.get_u64(k("attention.head_count"));
    c.n_head_kv = (int) g.get_u64(k("attention.head_count_kv"));
    c.head_dim = (int) g.get_u64(k("attention.key_length"));
    c.n_rot = (int) g.get_u64(k("rope.dimension_count"), c.head_dim);
    c.rope_base = (float) g.get_f64(k("rope.freq_base"), 1e7);
    {
        const auto sec = g.get_int_arr(k("rope.dimension_sections"));
        for (int i = 0; i < 3 && i < (int) sec.size(); ++i) c.rope_sec[i] = (int) sec[i];
    }
    if (g.get_str(k("rope.scaling.type")) == "yarn") {
        c.rope_yarn_factor = (float) g.get_f64(k("rope.scaling.factor"), 1.0);
        c.rope_yarn_orig_ctx = (int) g.get_u64(k("rope.scaling.original_context_length"), 0);
        c.rope_yarn_beta_fast = (float) g.get_f64(k("rope.scaling.yarn_beta_fast"), 32.0);
        c.rope_yarn_beta_slow = (float) g.get_f64(k("rope.scaling.yarn_beta_slow"), 1.0);
        const double def_mscale = c.rope_yarn_factor > 1.f ? 0.1 * std::log((double) c.rope_yarn_factor) + 1.0 : 1.0;
        c.rope_yarn_mscale = (float) g.get_f64(k("rope.scaling.attention_factor"), def_mscale);
    }
    c.rms_eps = (float) g.get_f64(k("attention.layer_norm_rms_epsilon"), 1e-6);
    c.n_expert = (int) g.get_u64(k("expert_count"));
    c.n_expert_used = (int) g.get_u64(k("expert_used_count"));
    c.n_ff_exp = (int) g.get_u64(k("expert_feed_forward_length"));
    c.n_ff_shexp = (int) g.get_u64(k("expert_shared_feed_forward_length"));
    c.expert_weights_scale = (float) g.get_f64(k("expert_weights_scale"), 0.0);
    c.ssm_conv = (int) g.get_u64(k("ssm.conv_kernel"));
    c.ssm_state = (int) g.get_u64(k("ssm.state_size"));
    c.ssm_groups = (int) g.get_u64(k("ssm.group_count"));
    c.ssm_vheads = (int) g.get_u64(k("ssm.time_step_rank"));
    c.ssm_inner = (int) g.get_u64(k("ssm.inner_size"));
    c.full_attn_interval = (int) g.get_u64(k("full_attention_interval"), 4);
    c.hc = (int) g.get_u64(k("hyper_connection.count"));
    c.hc_rank = (int) g.get_u64(k("hyper_connection.low_rank"));
    c.idx_heads = (int) g.get_u64(k("attention.indexer.head_count"));
    c.idx_dim = (int) g.get_u64(k("attention.indexer.key_length"));
    c.idx_top_k = (int) g.get_u64(k("attention.indexer.top_k"));
    for (auto v : g.get_int_arr(k("attention.compress_ratios"))) c.compress_ratio.push_back((int) v);
    c.compress_ratio.resize(c.n_layer, 0);
    // Some conversions (CYBER-FROST-3.8 PS-GUFF) write compress_ratios as all zeros although the attention layers
    // carry their QSA indexers; the checkpoint's config says indexer_compress_ratio 4, like the base model. Zeros
    // would mean dense attention (llama.cpp's reading), which matches the trained model only within the indexer's
    // budget, so restore the architecture's ratio. BNK_NO_QSA=1 still runs dense attention.
    bool any_ratio = false, indexers = false;
    for (int il = 0; il < c.n_layer; ++il) {
        any_ratio |= c.compress_ratio[il] > 0;
        indexers |= c.is_attn(il) && g.find("blk." + std::to_string(il) + ".indexer.k_proj.weight") != nullptr;
    }
    if (!any_ratio && indexers) {
        constexpr int kQsaRatio = 4;
        for (int il = 0; il < c.n_layer; ++il) if (c.is_attn(il)) c.compress_ratio[il] = kQsaRatio;
        fprintf(stderr, "bnk: compress_ratios are all 0 but the attention layers have QSA indexers: using ratio %d\n",
                kQsaRatio);
    }

    auto ple_layers = g.get_int_arr(k("ple.layers"));
    if (!ple_layers.empty()) {
        if (ple_layers.size() != 1) throw std::runtime_error("only one PLE layer is supported");
        c.ple_layer = (int) ple_layers[0];
        c.ple_ngram = (int) g.get_u64(k("ple.ngram_size"));
        c.ple_heads_per_ngram = (int) g.get_u64(k("ple.heads_per_ngram"));
        c.ple_conv = (int) g.get_u64(k("ple.conv_kernel"));
        c.ple_eos = (int) g.get_u64(k("ple.eos_token_id"));
        c.ple_image = (int) g.get_u64(k("ple.image_token_id"), 0);
        c.ple_dim = (int) g.get_u64(k("embedding_length_per_layer_input"));
        for (auto v : g.get_int_arr(k("ple.layer_multipliers"))) c.ple_mult.push_back((uint64_t) v);
        for (auto v : g.get_int_arr(k("ple.head_offsets"))) c.ple_offset.push_back((uint64_t) v);
        for (auto v : g.get_int_arr(k("ple.head_vocab_sizes"))) c.ple_vocab.push_back((uint64_t) v);
        if ((int) c.ple_mult.size() < c.ple_ngram || (int) c.ple_offset.size() < c.ple_heads() ||
            (int) c.ple_vocab.size() < c.ple_heads())
            throw std::runtime_error("PLE metadata arrays are too short");
    }
    c.eos_token = (int) g.get_u64("tokenizer.ggml.eos_token_id");
    c.pad_token = (int) g.get_u64("tokenizer.ggml.padding_token_id", c.eos_token);
    const TensorRef & emb = g.get("token_embd.weight");
    c.n_vocab = (int) emb.ne[1];
    if (c.n_embd != emb.ne[0]) throw std::runtime_error("embedding width mismatch");
    return c;
}

QMat Model::upload(const std::string & name, bool required) {
    const TensorRef * t = gguf.find(name);
    if (!t) {
        if (required) throw std::runtime_error("missing tensor " + name);
        return QMat{};
    }
    return upload_data(name, t->data, (int) t->type, t->nrows(), t->ne[0], t->row_bytes());
}

QMat Model::upload_data(const std::string & name, const uint8_t * data, int type_, int64_t nrows, int64_t ne0,
                        size_t row_bytes) {
    struct { const uint8_t * data; int type; int64_t nrows_, ne0_; size_t rb; int64_t nrows() const { return nrows_; }
             int64_t ne[1]; size_t row_bytes() const { return rb; } } tt{data, type_, nrows, ne0, row_bytes, {ne0}};
    const auto * t = &tt;
    void * d = nullptr;
    // token embeddings stay in ggml layout (gathered by row); every other matrix is repacked when possible
    const bool repack = repack_ && name != "token_embd.weight";
    // The token table is gathered by row, a few KB per token: it reads as well from page-locked host memory over
    // PCIe, and that keeps its 0.3-1.2 GiB of VRAM for the expert cache (BNK_EMBD_HOST=0 keeps it on the GPU).
    static const bool embd_host = !getenv("BNK_EMBD_HOST") || atoi(getenv("BNK_EMBD_HOST")) != 0;
    if (embd_host && name == "token_embd.weight") {
        const size_t bytes = (size_t) t->nrows() * t->row_bytes();
        void * h = nullptr;
        if (cudaHostAlloc(&h, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess)
            throw std::runtime_error("cudaHostAlloc failed (token table)");
        memcpy(h, t->data, bytes);
        void * dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, h, 0) != cudaSuccess) throw std::runtime_error("no device pointer for the token table");
        host_allocs_.push_back(h);
        QMat m;
        m.type = (int) t->type;
        m.rows = t->nrows();
        m.cols = t->ne[0];
        m.row_bytes = t->row_bytes();
        m.data = dp;
        return m;
    }
    // BF16 hyper-connection / PLE projections become Q8_0: half the bytes and the dp4a path (the router and
    // the small vectors keep their precision)
    static const std::string which = getenv("BNK_HCQ8") ? getenv("BNK_HCQ8") : "down,inject,ple";
    auto sel = [&](const char * part, const char * key) {
        return which.find(key) != std::string::npos && name.find(part) != std::string::npos;
    };
    // ... and so does a BF16 output head (1.2 GiB as F16, 0.65 as Q8_0; the 248K-row GEMV reads half the bytes).
    // BNK_HEAD_Q8=0 keeps it F16.
    static const bool head_q8 = !getenv("BNK_HEAD_Q8") || atoi(getenv("BNK_HEAD_Q8")) != 0;
    const bool to_q8 = t->type == GGML_TYPE_BF16 && t->ne[0] % 32 == 0 && t->nrows() >= 4 &&
                       ((hc_q8_ && (sel("_down", "down") || sel("_up.", "up") || sel("_inject", "inject") ||
                                    sel("ple_key", "ple") || sel("ple_value", "ple"))) ||
                        (head_q8 && name == "output.weight"));
    if (to_q8) {
        const int64_t rows = t->nrows(), cols = t->ne[0];
        std::vector<float> f((size_t) rows * cols);
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) t->data, f.data(), rows * cols);
        const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, cols);
        std::vector<uint8_t> q(rb * rows);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), q.data(), 0, rows, cols, nullptr);
        QMat m = upload_matrix(q.data(), GGML_TYPE_Q8_0, rows, cols, rb, repack, &d);
        device_allocs_.push_back(d);
        vram_dense_bytes += m.row_bytes * m.rows;
        return m;
    }
    // the other BF16 matrices become F16 (exact within fp16's normal range: 3 more mantissa bits), which the
    // tensor cores read directly when several tokens go through them; kept BF16 if a value is out of range
    static const bool keep_bf16 = getenv("BNK_KEEP_BF16") != nullptr;
    // (not the router: its fp32 path picks the experts, and stays exact)
    // (the PLE conv taps are read as raw fp16 by their kernel, whatever their width: 4 per row)
    const bool must_f16 = name.find("ple_conv1d") != std::string::npos;
    if (must_f16 && t->type == GGML_TYPE_F32) {   // Unsloth's GGUFs keep the taps F32
        const int64_t n = t->nrows() * t->ne[0];
        std::vector<ggml_fp16_t> h((size_t) n);
        ggml_fp32_to_fp16_row((const float *) t->data, h.data(), n);
        QMat m = upload_matrix(h.data(), GGML_TYPE_F16, t->nrows(), t->ne[0], (size_t) t->ne[0] * 2, repack, &d);
        device_allocs_.push_back(d);
        vram_dense_bytes += m.row_bytes * m.rows;
        return m;
    }
    if (must_f16 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16)
        throw std::runtime_error(name + ": expected F16, BF16 or F32, got " + ggml_type_name((ggml_type) t->type));
    if ((!keep_bf16 || must_f16) && t->type == GGML_TYPE_BF16 && t->nrows() >= 2 && (t->ne[0] % 32 == 0 || must_f16) &&
        (name.find("ffn_gate_inp") == std::string::npos || getenv("BNK_ROUTER_F16"))) {
        const int64_t n = t->nrows() * t->ne[0];
        std::vector<float> f((size_t) n);
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) t->data, f.data(), n);
        float mx = 0.f;
        for (float v : f) mx = std::max(mx, std::fabs(v));
        if (mx < 65504.f) {
            std::vector<ggml_fp16_t> h((size_t) n);
            ggml_fp32_to_fp16_row(f.data(), h.data(), n);
            QMat m = upload_matrix(h.data(), GGML_TYPE_F16, t->nrows(), t->ne[0], (size_t) t->ne[0] * 2, repack, &d);
            device_allocs_.push_back(d);
            vram_dense_bytes += m.row_bytes * m.rows;
            return m;
        }
    }
    QMat m = upload_matrix(t->data, (int) t->type, t->nrows(), t->ne[0], t->row_bytes(), repack, &d);
    device_allocs_.push_back(d);
    vram_dense_bytes += m.row_bytes * m.rows;
    return m;
}

// The two tensors stacked as one matrix (their host rows concatenated) through the same conversions as upload():
// a and b become views of the result's rows. False (a and b stay separate) when the formats or widths differ.
bool Model::stack(const std::string & na, const std::string & nb, QMat & a, QMat & b, QMat & ab) {
    const TensorRef * ta = gguf.find(na), * tb = gguf.find(nb);
    if (!ta || !tb || ta->type != tb->type || ta->ne[0] != tb->ne[0] || ta->row_bytes() != tb->row_bytes()) return false;
    if (!a.valid() || !b.valid()) return false;
    // the conversions in upload() depend on the name: both must convert the same way
    auto kind = [&](const std::string & n) {
        return (int) (n.find("_down") != std::string::npos || n.find("_inject") != std::string::npos ||
                      n.find("ple_") != std::string::npos) * 2 + (int) (n.find("ffn_gate_inp") != std::string::npos);
    };
    if (ta->type == GGML_TYPE_BF16 && kind(na) != kind(nb)) return false;
    std::vector<uint8_t> buf((size_t) (ta->nrows() + tb->nrows()) * ta->row_bytes());
    memcpy(buf.data(), ta->data, (size_t) ta->nrows() * ta->row_bytes());
    memcpy(buf.data() + (size_t) ta->nrows() * ta->row_bytes(), tb->data, (size_t) tb->nrows() * tb->row_bytes());
    // the old separate uploads are released: the stacked one replaces them
    for (QMat * m : {&a, &b})
        for (size_t i = 0; i < device_allocs_.size(); ++i)
            if (device_allocs_[i] == m->data) {
                vram_dense_bytes -= m->row_bytes * m->rows;
                cudaFree(device_allocs_[i]);
                device_allocs_.erase(device_allocs_.begin() + (long) i);
                break;
            }
    ab = upload_data(na, buf.data(), (int) ta->type, ta->nrows() + tb->nrows(), ta->ne[0], ta->row_bytes());
    if (ab.layout != a.layout || ab.type != a.type) {   // (conversions differ after all: keep them apart)
        a = upload(na);
        b = upload(nb);
        ab = QMat{};
        return false;
    }
    a = qmat_rows(ab, 0, ta->nrows());
    b = qmat_rows(ab, ta->nrows(), tb->nrows());
    return true;
}

Model::~Model() {
    for (void * p : device_allocs_) cudaFree(p);
    for (void * p : host_allocs_) cudaFreeHost(p);
}

void Model::load(const std::string & path, bool verbose, const std::string & ple_path, int first, int end, bool embd,
                 bool head) {
    gguf.open(path);
    gguf.prefetch({"_exps", "per_layer_token_embd"});   // the weights uploaded below (experts: ExpertStore; PLE: locked)
    cfg = load_config(gguf);
    const Config & c = cfg;
    l0 = first;
    l1 = end < 0 ? c.n_layer : end;
    if (verbose && l0 == 0)
        fprintf(stderr, "bnk: %s: %d layers, %d experts (%d used), hc %d, %zu shard(s)\n",
                gguf.get_str("general.name").c_str(), c.n_layer, c.n_expert, c.n_expert_used, c.hc,
                gguf.shard_paths().size());

    static const bool stacks = !getenv("BNK_STACK") || atoi(getenv("BNK_STACK")) != 0;
    auto hcw = [&](const std::string & p, bool inject) {
        HcWeights h;
        h.norm = upload(p + "_norm.weight");
        h.down = upload(p + "_down.weight");
        h.up = upload(p + "_up.weight");
        if (inject) {
            h.inject = upload(p + "_inject.weight");
            if (stacks) stack(p + "_down.weight", p + "_inject.weight", h.down, h.inject, h.down_inject);
        }
        return h;
    };

    layers.resize(c.n_layer);
    for (int il = 0; il < c.n_layer; ++il) {
        LayerWeights & L = layers[il];
        const std::string b = "blk." + std::to_string(il) + ".";
        L.attn = c.is_attn(il);
        if (il < l0 || il >= l1) {   // another stage's layer: only where its experts are (the expert store needs them)
            expert_src(il);
            continue;
        }
        L.hc_attn = hcw(b + "hc_attn", true);
        L.hc_ffn = hcw(b + "hc_ffn", true);
        if (L.attn) {
            L.wq = upload(b + "attn_q.weight");
            L.wk = upload(b + "attn_k.weight");
            L.wv = upload(b + "attn_v.weight");
            L.wo = upload(b + "attn_output.weight");
            L.q_norm = upload(b + "attn_q_norm.weight");
            L.k_norm = upload(b + "attn_k_norm.weight");
            L.idx_q = upload(b + "indexer.q_proj.weight", false);
            L.idx_k = upload(b + "indexer.k_proj.weight", false);
            L.idx_q_norm = upload(b + "indexer.q_norm.weight", false);
            L.idx_k_norm = upload(b + "indexer.k_norm.weight", false);
            if (stacks) {
                stack(b + "attn_k.weight", b + "attn_v.weight", L.wk, L.wv, L.wkv);
                if (L.idx_q.valid()) stack(b + "indexer.k_proj.weight", b + "indexer.q_proj.weight", L.idx_k, L.idx_q, L.idx_kq);
            }
        } else {
            L.wqkv = upload(b + "attn_qkv.weight");
            L.wgate = upload(b + "attn_gate.weight");
            L.ssm_beta = upload(b + "ssm_beta.weight");
            L.ssm_alpha = upload(b + "ssm_alpha.weight");
            L.ssm_out = upload(b + "ssm_out.weight");
            L.ssm_conv1d = upload(b + "ssm_conv1d.weight");
            L.ssm_dt = upload(b + "ssm_dt.bias");
            L.ssm_a = upload(b + "ssm_a");
            L.ssm_norm = upload(b + "ssm_norm.weight");
            if (stacks) stack(b + "ssm_beta.weight", b + "ssm_alpha.weight", L.ssm_beta, L.ssm_alpha, L.ssm_ba);
        }
        if (il == c.ple_layer) {
            L.ple_key = upload(b + "ple_key.weight");
            L.ple_value = upload(b + "ple_value.weight");
            L.ple_norm_key = upload(b + "ple_norm_key.weight");
            L.ple_norm_query = upload(b + "ple_norm_query.weight");
            L.ple_norm_conv = upload(b + "ple_norm_conv.weight");
            L.ple_conv1d = upload(b + "ple_conv1d.weight");
        }
        L.router = upload(b + "ffn_gate_inp.weight");
        L.shexp_gate_inp = upload(b + "ffn_gate_inp_shexp.weight");
        L.sh_gate = upload(b + "ffn_gate_shexp.weight");
        L.sh_up = upload(b + "ffn_up_shexp.weight");
        L.sh_down = upload(b + "ffn_down_shexp.weight");
        if (stacks) {
            stack(b + "ffn_gate_inp.weight", b + "ffn_gate_inp_shexp.weight", L.router, L.shexp_gate_inp, L.router_sg);
            stack(b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight", L.sh_gate, L.sh_up, L.sh_gu);
        }
        expert_src(il);
    }
    if (head) {
        hc_head = hcw("output_hc", false);
        output = upload("output.weight");
    }
    if (embd) tok_embd = upload("token_embd.weight");
    if (c.ple_layer >= l0 && c.ple_layer < l1) {
        // the PLE table may live in another GGUF (--ple-gguf): a fine-tune that left it untouched can share the
        // base quant's copy instead of storing another 28.8 GB. Given explicitly, it also replaces the model's own
        // table (e.g. Qwen4's BF16 table in place of the Q8_0 one in UD-Q8_K_XL); the unused copy is never read.
        ple_table = ple_path.empty() ? gguf.find("per_layer_token_embd.weight") : nullptr;
        const GgufModel * ple_src = &gguf;
        if (!ple_table) {
            if (ple_path.empty())
                throw std::runtime_error("per_layer_token_embd.weight is not in the model; pass --ple-gguf FILE");
            ple_gguf.open(ple_path);
            ple_table = &ple_gguf.get("per_layer_token_embd.weight");
            ple_src = &ple_gguf;
            const uint64_t rows = c.ple_offset[c.ple_heads() - 1] + c.ple_vocab[c.ple_heads() - 1];
            if (ple_table->ne[0] != c.ple_dim || (uint64_t) ple_table->ne[1] < rows)
                throw std::runtime_error("the PLE table in " + ple_path + " does not match the model's PLE metadata");
            if (verbose) fprintf(stderr, "bnk: PLE table (%.2f GiB, %s) from %s\n", ple_table->nbytes / 1073741824.0,
                                 ggml_type_name(ple_table->type), ple_path.c_str());
        }
        // The table is read by rows at hashed positions (16 rows per token): a row whose page the page cache has
        // dropped costs a synchronous 4 KiB disk read, and a new turn's rows are mostly new (measured: a 603-token
        // turn 610 -> 1,160 ms, a 4K prompt with every row cold several seconds). Pull the whole table into RAM
        // and lock it there, unless BNK_PLE_LOCK=0 (then it is only advised). mlock needs RLIMIT_MEMLOCK (root or
        // LimitMEMLOCK=infinity in the service unit); if it fails the pages are still populated, just evictable.
        if (!getenv("BNK_PLE_LOCK") || atoi(getenv("BNK_PLE_LOCK")) != 0) {
            const double t0 = now_ms();
            const size_t pg = 4096;
            const uintptr_t a = (uintptr_t) ple_table->data & ~(pg - 1);
            const size_t len = (uintptr_t) ple_table->data + ple_table->nbytes - a;
            // the mapping is MADV_RANDOM, so locking a cold table faults it in 4 KiB at a time (~85 MB/s, 5 minutes
            // for 27 GiB): read the file into the page cache with large parallel reads first (~3 GB/s)
            if (fast_read()) prefetch_mapped({{(const void *) a, len}}, 8);
            else madvise((void *) a, len, MADV_WILLNEED);
            const bool locked = mlock((const void *) a, len) == 0;
            if (!locked) {   // populate by touching one byte per page (readahead does the rest)
                volatile uint8_t sink = 0;
                for (size_t o = 0; o < len; o += pg) sink += ((const volatile uint8_t *) a)[o];
                (void) sink;
            }
            if (verbose) fprintf(stderr, "bnk: PLE table %s in RAM (%.1f GiB, %.1f s)\n", locked ? "locked" : "populated (mlock refused)",
                                 len / 1073741824.0, (now_ms() - t0) / 1000.0);
        } else {
            ple_src->advise(*ple_table, MADV_RANDOM);
        }
        // a global scale beside the table (NVFP4: the checkpoint's weight_scale_2)
        if (const TensorRef * ps = ple_src->find("per_layer_token_embd.scale")) {
            if (ps->type != GGML_TYPE_F32 || ps->nbytes != 4) throw std::runtime_error("per_layer_token_embd.scale: expected one F32");
            memcpy(&ple_scale, ps->data, 4);
        }
    }
    if (verbose) {
        if (l0 == 0 && l1 == c.n_layer) fprintf(stderr, "bnk: dense weights in VRAM: %.2f GiB\n", vram_dense_bytes / 1073741824.0);
        else fprintf(stderr, "bnk: layers %d-%d: dense weights in VRAM: %.2f GiB\n", l0, l1 - 1, vram_dense_bytes / 1073741824.0);
    }
}

int Model::load_cold(const std::string & path, bool verbose) {
    const Config & c = cfg;
    cold_gguf.open(path);
    if (cold_gguf.get_str("general.architecture") != "bnk-cold-experts")
        throw std::runtime_error(path + " is not a cold-experts file (tools/requant_experts)");
    const std::string name = cold_gguf.get_str("bnk.cold.model");
    if (!name.empty() && name != gguf.get_str("general.name", "")) {
        fprintf(stderr, "bnk: warning: the cold experts were written for '%s', the model is '%s'\n", name.c_str(),
                gguf.get_str("general.name", "").c_str());
    }
    int total = 0;
    size_t bytes = 0;
    std::map<int, int> per_type;
    for (int il = 0; il < c.n_layer; ++il) {
        LayerWeights & L = layers[il];
        if (!L.gate_src) continue;   // not a layer this process loads
        L.cold.clear();
        L.cold_of.assign(c.n_expert, -1);
        const std::string b = "blk." + std::to_string(il) + ".";
        for (const TensorRef & t : cold_gguf.tensors()) {
            if (t.name.compare(0, b.size(), b) != 0 || t.name.compare(b.size(), 5, "cold_") != 0) continue;
            // blk.N.cold_<type>.experts
            const std::string tname = t.name.substr(b.size() + 5, t.name.size() - b.size() - 5 - 8);   // "<band>" of blk.N.cold_<band>.experts
            LayerWeights::ColdGroup g;
            g.experts.assign((const int32_t *) t.data, (const int32_t *) t.data + t.ne[0]);
            const TensorRef & gw = cold_gguf.get(b + "ffn_gate_exps." + tname);
            const TensorRef & uw = cold_gguf.get(b + "ffn_up_exps." + tname);
            const TensorRef & dw = cold_gguf.get(b + "ffn_down_exps." + tname);
            if (gw.ne[2] != (int64_t) g.experts.size() || gw.ne[0] != c.n_embd || gw.ne[1] != c.n_ff_exp ||
                dw.ne[0] != c.n_ff_exp || dw.ne[1] != c.n_embd || gw.type != uw.type)
                throw std::runtime_error("cold experts: tensor shape mismatch in " + t.name);
            g.gate_type = gw.type;
            g.down_type = dw.type;
            g.gate_src = gw.data; g.up_src = uw.data; g.down_src = dw.data;
            g.gate_bytes = gw.nbytes / g.experts.size();
            g.up_bytes = uw.nbytes / g.experts.size();
            g.down_bytes = dw.nbytes / g.experts.size();
            for (size_t i = 0; i < g.experts.size(); ++i) {
                const int e = g.experts[i];
                if (e < 0 || e >= c.n_expert || L.cold_of[e] >= 0) throw std::runtime_error("cold experts: bad expert list in " + t.name);
                L.cold_of[e] = (int8_t) L.cold.size();
            }
            total += (int) g.experts.size();
            bytes += (g.gate_bytes + g.up_bytes + g.down_bytes) * g.experts.size();
            per_type[g.gate_type] += (int) g.experts.size();
            L.cold.push_back(std::move(g));
        }
    }
    if (verbose && total) {
        std::string s;
        for (auto [t, n] : per_type) s += (s.empty() ? "" : ", ") + std::to_string(n) + " at " + ggml_type_name((ggml_type) t);
        fprintf(stderr, "bnk: cold experts: %d (%s), %.2f GiB\n", total, s.c_str(), bytes / 1073741824.0);
    }
    return total;
}

void Model::expert_src(int il) {
    const Config & c = cfg;
    LayerWeights & L = layers[il];
    const std::string b = "blk." + std::to_string(il) + ".";
    const TensorRef & g = gguf.get(b + "ffn_gate_exps.weight");
    const TensorRef & u = gguf.get(b + "ffn_up_exps.weight");
    const TensorRef & d = gguf.get(b + "ffn_down_exps.weight");
    if (g.ne[2] != c.n_expert || u.ne[2] != c.n_expert || d.ne[2] != c.n_expert)
        throw std::runtime_error("expert tensor shape mismatch in layer " + std::to_string(il));
    L.gate_type = g.type; L.up_type = u.type; L.down_type = d.type;
    L.gate_bytes = g.nbytes / c.n_expert;
    L.up_bytes = u.nbytes / c.n_expert;
    L.down_bytes = d.nbytes / c.n_expert;
    L.gate_src = g.data; L.up_src = u.data; L.down_src = d.data;
    // per-expert global scales (NVFP4): absent means 1
    const TensorRef * sg = gguf.find(b + "ffn_gate_exps.scale"), * su = gguf.find(b + "ffn_up_exps.scale"),
                    * sd = gguf.find(b + "ffn_down_exps.scale");
    if (sg || su || sd) {
        auto read = [&](const TensorRef * t, std::vector<float> & v) {
            v.assign(c.n_expert, 1.f);
            if (!t) return;
            if (t->type != GGML_TYPE_F32 || t->ne[0] != c.n_expert)
                throw std::runtime_error("expert scale tensor " + t->name + ": expected F32[" + std::to_string(c.n_expert) + "]");
            memcpy(v.data(), t->data, (size_t) c.n_expert * 4);
        };
        read(sg, L.exp_sgate); read(su, L.exp_sup); read(sd, L.exp_sdown);
        auto up = [&](const std::vector<float> & v) {
            void * p = nullptr;
            if (cudaMalloc(&p, v.size() * 4) != cudaSuccess) throw std::runtime_error("cudaMalloc failed (expert scales)");
            cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
            device_allocs_.push_back(p);
            return (const float *) p;
        };
        L.exp_scales.gate = up(L.exp_sgate);
        L.exp_scales.up = up(L.exp_sup);
        L.exp_scales.down = up(L.exp_sdown);
    }
}

}  // namespace bnk
