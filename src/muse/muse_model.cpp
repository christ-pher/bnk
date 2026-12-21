#include "muse/muse_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#include <cuda_runtime.h>

#include "core/pinned.h"
#include "core/util.h"
#include "ggml.h"

namespace bnk {

MuseConfig load_muse_config(const GgufModel & g) {
    const std::string arch = g.get_str("general.architecture");
    if (arch != "muse-glimmer")
        throw std::runtime_error("unsupported architecture '" + arch + "' (expected muse-glimmer)");
    auto k = [&](const char * s) { return arch + "." + s; };
    MuseConfig c;
    c.n_layer = (int) g.get_u64(k("block_count"));
    c.n_embd = (int) g.get_u64(k("embedding_length"));
    c.n_ff = (int) g.get_u64(k("feed_forward_length"));
    c.n_head = (int) g.get_u64(k("attention.head_count"));
    c.n_head_kv = (int) g.get_u64(k("attention.head_count_kv"));
    c.head_dim = (int) g.get_u64(k("attention.key_length"), 128);
    c.n_rot = (int) g.get_u64(k("rope.dimension_count"), c.head_dim);
    c.rms_eps = (float) g.get_f64(k("attention.layer_norm_rms_epsilon"), 1e-5);
    c.post_norm_eps = (float) g.get_f64(k("post_norm_epsilon"), 1e-8);
    c.rope_base = (float) g.get_f64(k("rope.freq_base_swa"), g.get_f64(k("rope.freq_base"), 500000.0));
    c.n_swa = (int) g.get_u64(k("attention.sliding_window"), 2048);
    c.logit_scale = (float) g.get_f64(k("logit_scale"), 1.0);
    c.softcap = (float) g.get_f64(k("final_logit_softcapping"), 0.0);

    c.swa.resize(c.n_layer, true);
    const auto pat = g.get_int_arr(k("attention.sliding_window_pattern"));
    if ((int) pat.size() == c.n_layer) {
        for (int il = 0; il < c.n_layer; ++il) c.swa[il] = pat[il] != 0;
    } else if (!pat.empty()) {
        for (int il = 0; il < c.n_layer; ++il) c.swa[il] = pat[il % pat.size()] != 0;
    } else {
        // Default Muse-Glimmer 3:1 pattern: [local, local, local, global] repeating
        for (int il = 0; il < c.n_layer; ++il) c.swa[il] = ((il + 1) % 4) != 0;
    }

    c.bos_token = (int) g.get_u64("tokenizer.ggml.bos_token_id", 200000);
    c.eos_token = (int) g.get_u64("tokenizer.ggml.eos_token_id", 200001);
    c.eot_token = (int) g.get_u64("tokenizer.ggml.eot_token_id", c.eos_token);
    c.pad_token = (int) g.get_u64("tokenizer.ggml.padding_token_id", c.eos_token);

    const TensorRef & emb = g.get("token_embd.weight");
    c.n_vocab = (int) emb.ne[1];
    if (c.n_embd != emb.ne[0]) throw std::runtime_error("muse-glimmer: embedding width mismatch");
    if (c.n_layer <= 0 || c.n_ff <= 0 || c.n_head <= 0 || c.n_head_kv <= 0)
        throw std::runtime_error("muse-glimmer: invalid model dimensions");
    if (c.n_head % c.n_head_kv != 0)
        throw std::runtime_error("muse-glimmer: head_count must be divisible by head_count_kv");
    c.vocab0 = 0;
    c.vocab_n = c.n_vocab;
    return c;
}

MuseModel::~MuseModel() {
    for (void * p : device_allocs_) cudaFree(p);
    for (void * p : host_allocs_) cudaFreeHost(p);
}

static bool gemv_format(int t) {
    switch (t) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q2_0: case GGML_TYPE_NVFP4: case GGML_TYPE_NVFP4_16:
            return true;
        default:
            return false;
    }
}

float MuseModel::global_scale(const std::string & wname) const {
    const std::string suf = ".weight";
    if (wname.size() <= suf.size() || wname.compare(wname.size() - suf.size(), suf.size(), suf)) return 1.f;
    const TensorRef * s = gguf.find(wname.substr(0, wname.size() - suf.size()) + ".scale");
    if (!s || s->type != GGML_TYPE_F32 || s->nbytes < 4) return 1.f;
    float v = 1.f;
    memcpy(&v, s->data, 4);
    return v;
}

QMat MuseModel::upload_tensor(const TensorRef & t, bool repack) {
    QMat m = upload_tensor_raw(t, repack);
    m.scale = global_scale(t.name);
    return m;
}

QMat MuseModel::upload_tensor_raw(const TensorRef & t, bool repack) {
    if ((!gemv_format((int) t.type) || t.type == GGML_TYPE_BF16) && t.ne[0] % 32 == 0 && t.nrows() >= 2 &&
        t.name != "token_embd.weight") {
        const auto * tt = ggml_get_type_traits(t.type);
        if (!tt || !tt->to_float)
            throw std::runtime_error(std::string("muse: unsupported weight format ") + ggml_type_name(t.type) + " in " + t.name);
        const int64_t rows = t.nrows(), cols = t.ne[0];
        const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, cols), srb = t.row_bytes();
        std::vector<uint8_t> q(rb * (size_t) rows);
        const int nt = (size_t) rows * cols < (4u << 20) ? 1 : (int) std::min<int64_t>(16, rows);
        auto conv = [&](int64_t r0, int64_t r1) {
            std::vector<float> f((size_t) (r1 - r0) * cols);
            tt->to_float(t.data + (size_t) r0 * srb, f.data(), (r1 - r0) * cols);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), q.data() + (size_t) r0 * rb, 0, r1 - r0, cols, nullptr);
        };
        if (nt <= 1) {
            conv(0, rows);
        } else {
            std::vector<std::thread> th;
            for (int i = 0; i < nt; ++i) th.emplace_back(conv, rows * i / nt, rows * (i + 1) / nt);
            for (auto & x : th) x.join();
        }
        static bool said = false;
        if (!said) {
            fprintf(stderr, "bnk: muse: %s and unsupported matrix formats convert to Q8_0 at load (%s ...)\n",
                    ggml_type_name(t.type), t.name.c_str());
            said = true;
        }
        void * d = nullptr;
        QMat m = upload_matrix(q.data(), GGML_TYPE_Q8_0, rows, cols, rb, repack, &d);
        device_allocs_.push_back(d);
        vram_bytes += m.row_bytes * (size_t) m.rows;
        return m;
    }

    // Token embedding table lives in page-locked portable host memory (saves 1.33 GiB VRAM per card).
    static const bool embd_host = !getenv("BNK_EMBD_HOST") || atoi(getenv("BNK_EMBD_HOST")) != 0;
    if (embd_host && t.name == "token_embd.weight") {
        const size_t bytes = (size_t) t.nrows() * t.row_bytes();
        void * h = nullptr;
        if (cudaHostAlloc(&h, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess)
            throw std::runtime_error("muse: cudaHostAlloc failed (token table)");
        memcpy(h, t.data, bytes);
        void * dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, h, 0) != cudaSuccess)
            throw std::runtime_error("muse: no device pointer for token table");
        host_allocs_.push_back(h);
        QMat m;
        m.type = (int) t.type;
        m.rows = t.nrows();
        m.cols = t.ne[0];
        m.row_bytes = t.row_bytes();
        m.data = dp;
        return m;
    }

    void * d = nullptr;
    QMat m = upload_matrix(t.data, (int) t.type, t.nrows(), t.ne[0], t.row_bytes(), repack, &d);
    device_allocs_.push_back(d);
    vram_bytes += m.row_bytes * (size_t) m.rows;
    return m;
}

QMat MuseModel::upload(const std::string & name, bool required) {
    const TensorRef * t = gguf.find(name);
    if (!t) {
        if (required) throw std::runtime_error("muse: missing tensor " + name);
        return QMat{};
    }
    return upload_tensor(*t, name != "token_embd.weight");
}

const float * MuseModel::upload_f32(const std::string & name, int64_t expect) {
    const TensorRef & t = gguf.get(name);
    const int64_t n = t.nrows() * t.ne[0];
    if (expect > 0 && n != expect)
        throw std::runtime_error("muse: " + name + " has " + std::to_string(n) + " elements, expected " + std::to_string(expect));
    std::vector<float> f((size_t) n);
    if (t.type == GGML_TYPE_F32) {
        memcpy(f.data(), t.data, (size_t) n * 4);
    } else {
        const auto * tt = ggml_get_type_traits(t.type);
        if (!tt || !tt->to_float)
            throw std::runtime_error("muse: cannot convert vector " + name + " (" + ggml_type_name(t.type) + ") to F32");
        tt->to_float(t.data, f.data(), n);
    }
    void * d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, (size_t) n * 4));
    CUDA_CHECK(cudaMemcpy(d, f.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
    device_allocs_.push_back(d);
    vram_bytes += (size_t) n * 4;
    return (const float *) d;
}

static int64_t gather_rows(const TensorRef & t, const MuseModel::Ranges & rows, uint8_t * dst) {
    const size_t rb = t.row_bytes();
    int64_t n = 0;
    size_t off = 0;
    for (const auto & r : rows) {
        if (r.first < 0 || r.second > t.nrows() || r.second < r.first)
            throw std::runtime_error(t.name + ": row slice out of range");
        if (dst) memcpy(dst + off, t.data + (size_t) r.first * rb, (size_t) (r.second - r.first) * rb);
        off += (size_t) (r.second - r.first) * rb;
        n += r.second - r.first;
    }
    return n;
}

QMat MuseModel::upload_rows(const std::string & name, const Ranges & rows) {
    const TensorRef & t = gguf.get(name);
    const int64_t n = gather_rows(t, rows, nullptr);
    LoadScratch buf((size_t) n * t.row_bytes());
    gather_rows(t, rows, buf.data());
    TensorRef tt = t;
    tt.data = buf.data();
    tt.ne[1] = n;
    tt.ne[2] = tt.ne[3] = 1;
    tt.nbytes = buf.size();
    return upload_tensor(tt, name != "token_embd.weight");
}

QMat MuseModel::upload_cols(const std::string & name, const Ranges & cols) {
    const TensorRef & t = gguf.get(name);
    const int64_t blck = ggml_blck_size(t.type);
    const size_t tsz = ggml_type_size(t.type);
    int64_t ncols = 0;
    for (const auto & c : cols) {
        if (c.first % blck || c.second % blck || c.first < 0 || c.second > t.ne[0] || c.second < c.first)
            throw std::runtime_error(name + ": column slice not aligned to " + std::to_string(blck) + "-wide blocks");
        ncols += c.second - c.first;
    }
    const size_t rb = t.row_bytes(), nrb = (size_t) (ncols / blck) * tsz;
    const int64_t nrows = t.nrows();
    LoadScratch buf((size_t) nrows * nrb);
    for (int64_t r = 0; r < nrows; ++r) {
        size_t off = 0;
        for (const auto & c : cols) {
            const size_t bytes = (size_t) ((c.second - c.first) / blck) * tsz;
            memcpy(buf.data() + (size_t) r * nrb + off, t.data + (size_t) r * rb + (size_t) (c.first / blck) * tsz, bytes);
            off += bytes;
        }
    }
    TensorRef tt = t;
    tt.data = buf.data();
    tt.ne[0] = ncols;
    tt.ne[1] = nrows;
    tt.ne[2] = tt.ne[3] = 1;
    tt.nbytes = buf.size();
    return upload_tensor(tt, true);
}

QMat MuseModel::upload_rows2(const std::string & na, const std::string & nb, const Ranges & ra, const Ranges & rb,
                             QMat & a, QMat & b) {
    static const bool stacks = !getenv("BNK_STACK") || atoi(getenv("BNK_STACK")) != 0;
    const TensorRef & ta = gguf.get(na), & tb = gguf.get(nb);
    if (!stacks || ta.type != tb.type || ta.ne[0] != tb.ne[0] || global_scale(na) != global_scale(nb)) {
        a = upload_rows(na, ra);
        b = upload_rows(nb, rb);
        return QMat{};
    }
    const int64_t n1 = gather_rows(ta, ra, nullptr), n2 = gather_rows(tb, rb, nullptr);
    LoadScratch buf((size_t) (n1 + n2) * ta.row_bytes());
    gather_rows(ta, ra, buf.data());
    gather_rows(tb, rb, buf.data() + (size_t) n1 * ta.row_bytes());
    TensorRef tt = ta;
    tt.name = na + "|" + nb;
    tt.data = buf.data();
    tt.ne[1] = n1 + n2;
    tt.ne[2] = tt.ne[3] = 1;
    tt.nbytes = buf.size();
    QMat ab = upload_tensor(tt, true);
    ab.scale = global_scale(na);
    a = qmat_rows(ab, 0, n1);
    b = qmat_rows(ab, n1, n2);
    return ab;
}

void MuseModel::load(const std::string & path, bool verbose, int tp_n, int tp_rank, const QMat * shared_embd) {
    gguf.open(path);
    if (tp_rank == 0) gguf.prefetch();
    cfg = load_muse_config(gguf);
    lc = cfg;
    lc.tp_n = tp_n;
    lc.tp_rank = tp_rank;

    if (tp_n > 1) {
        if (cfg.n_head % tp_n || cfg.n_head_kv % tp_n || cfg.n_ff % tp_n ||
            (cfg.n_head / tp_n) % (cfg.n_head_kv / tp_n))
            throw std::runtime_error("muse tensor parallel: heads, KV heads and FFN must divide by " + std::to_string(tp_n));
        lc.n_head = cfg.n_head / tp_n;
        lc.n_head_kv = cfg.n_head_kv / tp_n;
        lc.n_ff = cfg.n_ff / tp_n;
        lc.vocab0 = (int) ((int64_t) cfg.n_vocab * tp_rank / tp_n);
        const int v1 = (int) ((int64_t) cfg.n_vocab * (tp_rank + 1) / tp_n);
        lc.vocab_n = v1 - lc.vocab0;
    }

    // Populate EngineApi's shared Config view
    base = Config{};
    base.n_layer = cfg.n_layer;
    base.n_embd = cfg.n_embd;
    base.n_vocab = cfg.n_vocab;
    base.n_head = cfg.n_head;
    base.n_head_kv = cfg.n_head_kv;
    base.head_dim = cfg.head_dim;
    base.n_rot = cfg.n_rot;
    base.rope_base = cfg.rope_base;
    base.rms_eps = cfg.rms_eps;
    base.n_ff = cfg.n_ff;
    base.hc = 1;
    base.eos_token = cfg.eos_token;
    base.pad_token = cfg.pad_token;

    if (verbose && tp_rank == 0) {
        fprintf(stderr,
                "bnk: %s (muse-glimmer): %d layers (%d SWA w=%d + %d global NoPE), E=%d, FF=%d, H=%d/%d D=%d, V=%d, "
                "logit_scale=%.5f, softcap=%.1f\n",
                gguf.get_str("general.name", "Muse-Glimmer").c_str(), cfg.n_layer, cfg.n_swa_layers(), cfg.n_swa,
                cfg.n_full_layers(), cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_vocab,
                cfg.logit_scale, cfg.softcap);
    }

    const int r = tp_rank;
    const int64_t D = cfg.head_dim, Hl = lc.n_head, Hkvl = lc.n_head_kv, FFl = lc.n_ff;
    layers.resize(cfg.n_layer);
    for (int il = 0; il < cfg.n_layer; ++il) {
        MuseLayer & L = layers[il];
        L.swa = cfg.swa[il];
        const std::string b = "blk." + std::to_string(il) + ".";

        L.attn_norm = upload_f32(b + "attn_norm.weight", cfg.n_embd);
        L.attn_post_norm = upload_f32(b + "post_attention_norm.weight", cfg.n_embd);
        L.ffn_norm = upload_f32(b + "ffn_norm.weight", cfg.n_embd);
        L.ffn_post_norm = upload_f32(b + "post_ffw_norm.weight", cfg.n_embd);
        L.q_norm = upload_f32(b + "attn_q_norm.weight", cfg.head_dim);
        L.k_norm = upload_f32(b + "attn_k_norm.weight", cfg.head_dim);

        const Ranges rq{{r * Hl * D, (r + 1) * Hl * D}};
        const Ranges rkv{{r * Hkvl * D, (r + 1) * Hkvl * D}};
        const Ranges rff{{r * FFl, (r + 1) * FFl}};

        L.wq_gate = upload_rows2(b + "attn_q.weight", b + "attn_gate.weight", rq, rq, L.wq, L.wgate);
        L.wkv = upload_rows2(b + "attn_k.weight", b + "attn_v.weight", rkv, rkv, L.wk, L.wv);
        L.wo = tp_n > 1 ? upload_cols(b + "attn_output.weight", rq) : upload(b + "attn_output.weight");

        L.gu = upload_rows2(b + "ffn_gate.weight", b + "ffn_up.weight", rff, rff, L.gate, L.up);
        L.down = tp_n > 1 ? upload_cols(b + "ffn_down.weight", rff) : upload(b + "ffn_down.weight");
    }

    output_norm = upload_f32("output_norm.weight", cfg.n_embd);
    if (tp_n > 1) {
        output = upload_rows("output.weight", {{lc.vocab0, lc.vocab0 + lc.vocab_n}});
    } else {
        output = upload("output.weight");
    }

    if (shared_embd && shared_embd->valid()) {
        // Reuse rank 0's portable mapped host allocation without duplicating 1.33 GiB in RAM.
        tok_embd = *shared_embd;
    } else {
        tok_embd = upload("token_embd.weight");
    }

    if (verbose) {
        if (tp_n > 1)
            fprintf(stderr, "bnk: muse rank %d/%d: weights in VRAM: %.2f GiB (vocab slice [%d, %d))\n", tp_rank + 1, tp_n,
                    vram_bytes / 1073741824.0, lc.vocab0, lc.vocab0 + lc.vocab_n);
        else
            fprintf(stderr, "bnk: muse weights in VRAM: %.2f GiB\n", vram_bytes / 1073741824.0);
    }
}

}  // namespace bnk
