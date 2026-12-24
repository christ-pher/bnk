#include "muse/muse_dflash.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "dense/dense_ops.h"
#include "ggml.h"
#include "kernels/gemm.h"
#include "kernels/ops.h"
#include "kernels/rfmt.h"
#include "muse/muse_ops.h"

namespace bnk {

static const float * F(const QMat & m) { return (const float *) m.data; }

static inline half bf16_to_half(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return __float2half(f);
}

static size_t type_block_size(int t, size_t & type_size) {
    // ggml quant block dimensions
    switch (t) {
        case 0: type_size = 4; return 1;       // F32
        case 1: type_size = 2; return 1;       // F16
        case 30: type_size = 2; return 1;      // BF16
        case 8: type_size = 34; return 32;     // Q8_0
        case 12: type_size = 144; return 256;  // Q4_K
        case 13: type_size = 176; return 256;  // Q5_K
        case 14: type_size = 210; return 256;  // Q6_K
        case 20: type_size = 18; return 32;    // IQ4_NL
        case 23: type_size = 136; return 256;  // IQ4_XS
        default: throw std::runtime_error("muse_dflash: unsupported tensor type " + std::to_string(t));
    }
}

MuseDFlash::Uploader::~Uploader() {
    for (void * p : allocs) cudaFree(p);
}

QMat MuseDFlash::Uploader::upload(const std::string & name, bool bf16_to_q8) {
    const TensorRef & t = gguf.get(name);
    const int64_t cols = t.ne[0], rows = t.nrows();
    void * d = nullptr;
    if (bf16_to_q8 && t.type == GGML_TYPE_BF16 && cols % 32 == 0 && rows >= 2) {
        // Convert BF16 -> Q8_0 R-layout for Volta Tensor-Core MMA GEMV (2x smaller + much faster at T=16)
        const size_t n = (size_t) rows * cols;
        std::vector<float> f(n);
        const uint16_t * s16 = (const uint16_t *) t.data;
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t) s16[i] << 16;
            memcpy(&f[i], &u, 4);
        }
        const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, cols);
        std::vector<uint8_t> q(rb * (size_t) rows);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), q.data(), 0, rows, cols, nullptr);
        QMat m = upload_matrix(q.data(), GGML_TYPE_Q8_0, rows, cols, rb, /*repack=*/true, &d);
        allocs.push_back(d);
        vram_bytes += m.row_bytes * (size_t) m.rows;
        return m;
    }
    const bool repack = (t.n_dims >= 2 && rows >= 2 && r_supported((int) t.type) && cols % 32 == 0);
    QMat m = upload_matrix(t.data, (int) t.type, rows, cols, t.row_bytes(), repack, &d);
    allocs.push_back(d);
    vram_bytes += m.row_bytes * (size_t) m.rows;
    return m;
}

QMat MuseDFlash::Uploader::upload_rows(const std::string & name, int64_t r0, int64_t r1) {
    const TensorRef & t = gguf.get(name);
    const int64_t cols = t.ne[0], nrows = r1 - r0;
    const size_t rb = t.row_bytes();
    const uint8_t * src = t.data + (size_t) r0 * rb;
    void * d = nullptr;
    const bool repack = (r_supported((int) t.type) && cols % 32 == 0);
    QMat m = upload_matrix(src, (int) t.type, nrows, cols, rb, repack, &d);
    allocs.push_back(d);
    vram_bytes += m.row_bytes * (size_t) m.rows;
    return m;
}

QMat MuseDFlash::Uploader::upload_cols(const std::string & name, int64_t c0, int64_t c1) {
    const TensorRef & t = gguf.get(name);
    const int64_t rows = t.nrows(), ncols = c1 - c0;
    size_t ts = 0;
    const size_t bs = type_block_size((int) t.type, ts);
    if (c0 % (int64_t) bs != 0 || ncols % (int64_t) bs != 0)
        throw std::runtime_error("muse_dflash: column slice not aligned to quant block for " + name);
    const size_t full_rb = t.row_bytes();
    const size_t sub_rb = (size_t) (ncols / (int64_t) bs) * ts;
    const size_t off_b = (size_t) (c0 / (int64_t) bs) * ts;

    std::vector<uint8_t> sliced((size_t) rows * sub_rb);
    for (int64_t r = 0; r < rows; ++r)
        memcpy(sliced.data() + (size_t) r * sub_rb, t.data + (size_t) r * full_rb + off_b, sub_rb);

    void * d = nullptr;
    const bool repack = (r_supported((int) t.type) && ncols % 32 == 0);
    QMat m = upload_matrix(sliced.data(), (int) t.type, rows, ncols, sub_rb, repack, &d);
    allocs.push_back(d);
    vram_bytes += m.row_bytes * (size_t) m.rows;
    return m;
}

QMat MuseDFlash::Uploader::upload_stack_rows(const std::string & a, const std::string & b, int64_t r0, int64_t r1) {
    const TensorRef & ta = gguf.get(a);
    const TensorRef & tb = gguf.get(b);
    if (ta.type != tb.type || ta.ne[0] != tb.ne[0] || ta.nrows() != tb.nrows())
        throw std::runtime_error("muse_dflash: stack mismatch " + a + " vs " + b);
    const int64_t cols = ta.ne[0], nr = r1 - r0;
    const size_t rb = ta.row_bytes();
    const size_t half_bytes = (size_t) nr * rb;
    std::vector<uint8_t> stacked(2 * half_bytes);
    memcpy(stacked.data(), ta.data + (size_t) r0 * rb, half_bytes);
    memcpy(stacked.data() + half_bytes, tb.data + (size_t) r0 * rb, half_bytes);

    void * d = nullptr;
    const bool repack = (r_supported((int) ta.type) && cols % 32 == 0);
    QMat m = upload_matrix(stacked.data(), (int) ta.type, 2 * nr, cols, rb, repack, &d);
    allocs.push_back(d);
    vram_bytes += m.row_bytes * (size_t) m.rows;
    return m;
}

QMat MuseDFlash::Uploader::upload_stack(const std::string & a, const std::string & b) {
    const TensorRef & ta = gguf.get(a);
    return upload_stack_rows(a, b, 0, ta.nrows());
}

half * MuseDFlash::Uploader::upload_codebook_f16(const std::string & name) {
    const TensorRef & t = gguf.get(name);
    const size_t n = (size_t) t.ne[0] * t.nrows();
    std::vector<half> tmp(n);
    if (t.type == GGML_TYPE_F16) {
        memcpy(tmp.data(), t.data, n * sizeof(half));
    } else if (t.type == GGML_TYPE_BF16) {
        const uint16_t * s16 = (const uint16_t *) t.data;
        for (size_t i = 0; i < n; ++i) tmp[i] = bf16_to_half(s16[i]);
    } else if (t.type == GGML_TYPE_F32) {
        const float * sf = (const float *) t.data;
        for (size_t i = 0; i < n; ++i) tmp[i] = __float2half(sf[i]);
    } else {
        const auto * tt = ggml_get_type_traits(t.type);
        if (!tt || !tt->to_float)
            throw std::runtime_error("muse_dflash: unsupported codebook type " + std::to_string((int) t.type) +
                                     " for " + name);
        std::vector<float> f(n);
        tt->to_float(t.data, f.data(), (int64_t) n);
        for (size_t i = 0; i < n; ++i) tmp[i] = __float2half(f[i]);
    }
    void * d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d, tmp.data(), n * sizeof(half), cudaMemcpyHostToDevice));
    allocs.push_back(d);
    vram_bytes += n * sizeof(half);
    return (half *) d;
}

// ------------------------------------------------------------------------------------------------ Lifecycle & Load
MuseDFlash::~MuseDFlash() {
    if (!loaded_) return;
    if (pdev_ >= 0) {
        DeviceScope dp(pdev_);
        for (cudaEvent_t e : ev_back_) cudaEventDestroy(e);
        if (pst_) cudaStreamDestroy(pst_);
        for (auto * b : {&px_, &pg_, &pu_, &pd_, &pxn_, &plogits_, &pvals_}) b->free();
        px16_.free();
        pxn16_.free();
        pids_.free();
        pactq_.free();
        pactd_.free();
        pacts_.free();
        pacth_.free();
    }
    DeviceScope ds(dev_);
    for (cudaEvent_t e : ev_to_) cudaEventDestroy(e);
    for (cudaGraphExec_t g : graphs_)
        if (g) cudaGraphExecDestroy(g);
    if (h_par_) cudaFreeHost(h_par_);
    if (h_cpos_) cudaFreeHost(h_cpos_);
    if (h_out_) cudaFreeHost(h_out_);
    if (h_prob_) cudaFreeHost(h_prob_);
    if (h_tok_) cudaFreeHost(h_tok_);
    if (h_q_) cudaFreeHost(h_q_);
    if (h_cand_) cudaFreeHost(h_cand_);
}

int MuseDFlash::tap_index(int il) const {
    for (int i = 0; i < (int) taps_.size(); ++i)
        if (taps_[i] == il) return i;
    return -1;
}

size_t MuseDFlash::vram_bytes() const {
    size_t b = w_.vram_bytes;
    for (const auto & k : kc_) b += 2 * k.n * sizeof(half);
    return b;
}

void MuseDFlash::load(const std::string & path, const MuseModel & main0, const MuseModel * main1, int slots,
                      cudaStream_t st, bool verbose, int peer_dev) {
    CUDA_CHECK(cudaGetDevice(&dev_));
    pdev_ = (main1 && peer_dev >= 0) ? peer_dev : -1;
    st_ = st;
    main0_ = &main0;
    main1_ = main1;
    if (!main0.output.valid() || !main0.tok_embd.valid())
        throw std::runtime_error("muse_dflash: needs the target's head and token table");

    w_.gguf.open(path);
    w_.gguf.prefetch();
    const GgufModel & g = w_.gguf;
    const std::string arch = g.get_str("general.architecture", "");
    if (arch != "dflash")
        throw std::runtime_error("muse_dflash: expected architecture 'dflash', got '" + arch + "' in " + path);

    E = (int) g.get_u64("dflash.embedding_length");
    FF = (int) g.get_u64("dflash.feed_forward_length");
    H = (int) g.get_u64("dflash.attention.head_count");
    HKV = (int) g.get_u64("dflash.attention.head_count_kv");
    D = (int) g.get_u64("dflash.attention.key_length", 128);
    eps_ = (float) g.get_f64("dflash.attention.layer_norm_rms_epsilon", 1e-5);
    theta_ = (float) g.get_f64("dflash.rope.freq_base", 500000.0);
    win_ = (int) g.get_u64("dflash.attention.sliding_window", 2048);
    mask_ = (int) g.get_u64("tokenizer.ggml.mask_token_id");
    gsize_ = (int) g.get_u64("dflash.conv_group_size", 16);
    rank_ = (int) g.get_u64("dflash.selector_rank", 256);
    topk_ = (int) g.get_u64("dflash.selector_top_k", 16);
    nvocab_ = (int) g.get("selector_predecessor.weight").nrows();
    const int blk_sz = (int) g.get_u64("dflash.block_size", 16);
    const int conv_k = (int) g.get_u64("dflash.conv_kernel_size", 2);
    const int NL = (int) g.get_u64("dflash.block_count");

    // Optional logit_scale / softcap (absent in Muse-Glimmer-1.5-30B-assistant; env override for A/B checks)
    logit_scale_ = (float) g.get_f64("dflash.logit_scale", 1.0);
    softcap_ = (float) g.get_f64("dflash.final_logit_softcapping", 0.0);
    if (getenv("BNK_MUSE_DFLASH_LOGIT_SCALE") && atoi(getenv("BNK_MUSE_DFLASH_LOGIT_SCALE")) != 0) {
        logit_scale_ = main0.cfg.logit_scale;
        softcap_ = main0.cfg.softcap;
    }
    use_embd_norm_ = getenv("BNK_MUSE_DFLASH_EMBD_NORM") && atoi(getenv("BNK_MUSE_DFLASH_EMBD_NORM")) != 0;

    // llama.cpp stores target_layers as hf_id + 1 (input to layer i+1 = output after layer i)
    taps_.clear();
    for (int64_t t : g.get_int_arr("dflash.target_layers")) taps_.push_back((int) t - 1);

    if (E != main0.cfg.n_embd || nvocab_ != main0.cfg.n_vocab || (int) taps_.size() != kTaps || blk_sz != kBlock ||
        conv_k != 2 || D != 128 || topk_ > 32 || 2 * win_ > kRing)
        throw std::runtime_error("muse_dflash: " + path + " incompatible with Muse-Glimmer target");
    for (int il : taps_)
        if (il < 0 || il >= main0.cfg.n_layer)
            throw std::runtime_error("muse_dflash: tap layer " + std::to_string(il) + " out of range");

    // Split fc.weight [5*E, E] into 5 tap blocks in-memory (no disk copy)
    for (int i = 0; i < kTaps; ++i) fc_[i] = w_.upload_cols("fc.weight", (int64_t) i * E, (int64_t) (i + 1) * E);
    hidden_norm_ = w_.upload("enc.output_norm.weight");
    norm_ = w_.upload("output_norm.weight");
    sel_proj_ = w_.upload("selector_hidden.weight", /*bf16_to_f16=*/true);
    sel_pre_ = w_.upload_codebook_f16("selector_predecessor.weight");
    sel_succ_ = w_.upload_codebook_f16("selector_successor.weight");

    FF2_ = pdev_ >= 0 ? FF / 2 : FF;
    if (pdev_ >= 0 && (FF2_ % 256 != 0)) {
        pdev_ = -1;
        FF2_ = FF;
    }
    V0_ = (int) main0.output.rows;
    Vp_ = (pdev_ >= 0 && main1_) ? (int) main1_->output.rows : 0;
    if (pdev_ >= 0 && V0_ + Vp_ != nvocab_)
        throw std::runtime_error("muse_dflash: TP head vocab split mismatch");

    layers_.resize(NL);
    for (int l = 0; l < NL; ++l) {
        Layer & L = layers_[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        L.in_norm = w_.upload(b + "attn_norm.weight");
        L.post_norm = w_.upload(b + "ffn_norm.weight");
        L.wq = w_.upload(b + "attn_q.weight");
        L.wkv = w_.upload_stack(b + "attn_k.weight", b + "attn_v.weight");
        L.wo = w_.upload(b + "attn_output.weight");
        L.q_norm = w_.upload(b + "attn_q_norm.weight");
        L.k_norm = w_.upload(b + "attn_k_norm.weight");
        L.gu = w_.upload_stack_rows(b + "ffn_gate.weight", b + "ffn_up.weight", 0, FF2_);
        L.down = pdev_ >= 0 ? w_.upload_cols(b + "ffn_down.weight", 0, FF2_) : w_.upload(b + "ffn_down.weight");
        L.aconv_proj = w_.upload(b + "attn_conv_proj.weight", /*bf16_to_f16=*/true);
        L.mconv_proj = w_.upload(b + "ffn_conv_proj.weight", /*bf16_to_f16=*/true);
        L.aconv_base = (float *) w_.upload(b + "attn_conv_base").data;
        L.mconv_base = (float *) w_.upload(b + "ffn_conv_base").data;
    }

    const int W = kMaxWindowDense, B = kBlock;
    x_.alloc((size_t) B * E);
    xn_.alloc((size_t) B * E);
    xc_.alloc((size_t) B * E);
    a_.alloc((size_t) B * E);
    dyn_.alloc((size_t) B * 4 * (E / gsize_));
    q_.alloc((size_t) B * H * D);
    k_.alloc((size_t) W * HKV * D);
    v_.alloc((size_t) W * HKV * D);
    g_.alloc((size_t) B * FF2_);
    u_.alloc((size_t) B * FF2_);
    attn_scratch_.alloc(muse_dflash_attn_scratch_floats(B, H, D));
    logits_.alloc((size_t) (B - 1) * V0_);
    hp_.alloc((size_t) (B - 1) * rank_);
    cids_.alloc((size_t) (B - 1) * topk_);
    cvals_.alloc((size_t) (B - 1) * topk_);
    out_.alloc(B);
    prob_.alloc(B);
    qout_.alloc((size_t) (B - 1) * topk_);
    cn_.alloc((size_t) W * E);

    const int64_t maxcols = std::max<int64_t>({(int64_t) E, (int64_t) FF2_, (int64_t) H * D});
    const int64_t maxcols_pad = (maxcols + 31) / 32 * 32;
    actq_.alloc((size_t) W * maxcols_pad);
    actd_.alloc((size_t) W * (maxcols_pad / 32));
    acts_.alloc((size_t) W * (maxcols_pad / 16));
    acth_.alloc((size_t) W * maxcols_pad);
    act_.q = actq_;
    act_.d = actd_;
    act_.s = acts_;
    act_.h = acth_;

    par_.alloc(1);
    cpos_.alloc(1);
    CUDA_CHECK(cudaHostAlloc((void **) &h_par_, sizeof(DFlashParams), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_cpos_, sizeof(int), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_out_, B * sizeof(int32_t), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_prob_, B * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_tok_, B * sizeof(int32_t), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_q_, (size_t) (B - 1) * topk_ * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_cand_, (size_t) (B - 1) * topk_ * sizeof(int32_t), cudaHostAllocMapped));
    for (int i = 0; i < B; ++i) h_tok_[i] = mask_;

    kc_.resize(slots);
    vc_.resize(slots);
    for (int s = 0; s < slots; ++s) {
        kc_[s].alloc((size_t) NL * kRing * HKV * D);
        vc_[s].alloc((size_t) NL * kRing * HKV * D);
    }

    if (pdev_ >= 0) {
        ev_to_.resize(NL + 1);
        for (auto & e : ev_to_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        DeviceScope dp(pdev_);
        pw_.gguf.open(path);
        pw_.gguf.prefetch();
        players_.resize(NL);
        const int FP = FF - FF2_;
        for (int l = 0; l < NL; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            players_[l].gu = pw_.upload_stack_rows(b + "ffn_gate.weight", b + "ffn_up.weight", FF2_, FF);
            players_[l].down = pw_.upload_cols(b + "ffn_down.weight", FF2_, FF);
        }
        px16_.alloc((size_t) B * E);
        px_.alloc((size_t) B * E);
        pg_.alloc((size_t) B * FP);
        pu_.alloc((size_t) B * FP);
        pd_.alloc((size_t) B * E);
        pxn16_.alloc((size_t) (B - 1) * E);
        pxn_.alloc((size_t) (B - 1) * E);
        plogits_.alloc((size_t) (B - 1) * Vp_);
        pids_.alloc((size_t) (B - 1) * topk_);
        pvals_.alloc((size_t) (B - 1) * topk_);
        const int64_t pc = std::max<int64_t>(E, FP);
        const int64_t pc_pad = (pc + 31) / 32 * 32;
        pactq_.alloc((size_t) B * pc_pad);
        pactd_.alloc((size_t) B * (pc_pad / 32));
        pacts_.alloc((size_t) B * (pc_pad / 16));
        pacth_.alloc((size_t) B * pc_pad);
        pact_.q = pactq_;
        pact_.d = pactd_;
        pact_.s = pacts_;
        pact_.h = pacth_;
        CUDA_CHECK(cudaStreamCreateWithFlags(&pst_, cudaStreamNonBlocking));
        ev_back_.resize(NL + 1);
        for (auto & e : ev_back_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    if (pdev_ >= 0) {
        din16_.alloc((size_t) B * E);
        rids_.alloc((size_t) (B - 1) * topk_);
        rvals_.alloc((size_t) (B - 1) * topk_);
    }

    fed_.assign(slots, 0);
    valid_lo_.assign(slots, 0);
    dists_.assign(slots, {});
    graphs_.assign(slots, nullptr);
    multi_drafts_.assign(slots, {});
    multi_probs_.assign(slots, {});
    multi_next_.assign(slots, 0);
    loaded_ = true;

    if (verbose)
        fprintf(stderr,
                "bnk: muse DFlash2 %s: %d layers, taps %d/%d/%d/%d/%d, block %d, %.2f GiB GPU %d (K/V %.0f MiB/slot)%s\n",
                path.c_str(), NL, taps_[0], taps_[1], taps_[2], taps_[3], taps_[4], kBlock,
                vram_bytes() / 1073741824.0, dev_, 2.0 * kc_[0].n * sizeof(half) / 1048576.0,
                pdev_ >= 0 ? (", FFN half on GPU " + std::to_string(pdev_) + " (" +
                              std::to_string((int) (pw_.vram_bytes >> 20)) + " MiB; head reused)")
                                 .c_str()
                           : "");
}

// ------------------------------------------------------------------------------------------------ Context Feed
void MuseDFlash::ctx_rows(const float * acc_rows, int n, int pos0) {
    *h_cpos_ = pos0;
    CUDA_CHECK(cudaMemcpyAsync(cpos_.p, h_cpos_, sizeof(int), cudaMemcpyHostToDevice, st_));
    muse_rmsnorm_q(acc_rows, F(hidden_norm_), cn_, n, E, eps_, act_, st_);
    const size_t ls = (size_t) kRing * HKV * D;
    for (int l = 0; l < (int) layers_.size(); ++l) {
        const Layer & L = layers_[l];
        gemv(L.wkv, &act_, cn_, E, n, k_, HKV * D, false, st_, GemvSplit{HKV * D, v_, (int64_t) HKV * D});
        dflash_headnorm_rope(k_, n, HKV, D, F(L.k_norm), cpos_, theta_, eps_, st_);
        dflash_kv_store(k_, v_, kc_[cur_].p + l * ls, vc_[cur_].p + l * ls, n, HKV * D, kRing, cpos_, st_);
    }
}

void MuseDFlash::feed(const float * acc_rows, int n, int pos0) {
    DeviceScope ds(dev_);
    const int skip = std::max(0, std::min(n, fed_[cur_] - pos0));
    if (pos0 + skip > fed_[cur_]) valid_lo_[cur_] = pos0 + skip;
    for (int r0 = skip; r0 < n; r0 += kMaxWindowDense) {
        const int rr = std::min(kMaxWindowDense, n - r0);
        ctx_rows(acc_rows + (size_t) r0 * E, rr, pos0 + r0);
        // Only sync between iterations when looping over >16 prefill rows (h_cpos_ reuse)
        if (r0 + kMaxWindowDense < n) CUDA_CHECK(cudaStreamSynchronize(st_));
    }
    fed_[cur_] = std::max(fed_[cur_], pos0 + n);
}

void MuseDFlash::feed_prefill(const float * acc_rows, int n, int pos0, Gemm & gemm, float * kv_scratch,
                              size_t kv_scratch_floats) {
    DeviceScope ds(dev_);
    const int skip = std::max(0, std::min(n, fed_[cur_] - pos0));
    const int cnt = n - skip;
    if (cnt <= 0) {
        fed_[cur_] = std::max(fed_[cur_], pos0 + n);
        return;
    }
    const size_t need_kv = (size_t) cnt * 2 * HKV * D;
    if (cnt <= kMaxWindowDense || !kv_scratch || kv_scratch_floats < need_kv) {
        feed(acc_rows, n, pos0);
        return;
    }
    if (pos0 + skip > fed_[cur_]) valid_lo_[cur_] = pos0 + skip;
    // Batched RMSNorm -> FP16 into gemm.xbuf(), then 1 cuBLAS GEMM + 1 fused headnorm/RoPE/ring-store per DFlash layer
    muse_rmsnorm_f16(acc_rows + (size_t) skip * E, F(hidden_norm_), gemm.xbuf(), cnt, E, eps_, st_);
    const size_t ls = (size_t) kRing * HKV * D;
    for (int l = 0; l < (int) layers_.size(); ++l) {
        const Layer & L = layers_[l];
        gemm.run_h(L.wkv, gemm.xbuf(), E, cnt, kv_scratch, 2 * HKV * D);
        muse_dflash_pf_kv_store(kv_scratch, F(L.k_norm), kc_[cur_].p + l * ls, vc_[cur_].p + l * ls, cnt, HKV, D,
                                kRing, pos0 + skip, theta_, eps_, st_);
    }
    fed_[cur_] = std::max(fed_[cur_], pos0 + n);
}

// ------------------------------------------------------------------------------------------------ Block Draft Pass
void MuseDFlash::ffn(int l) {
    const Layer & L = layers_[l];
    const int B = kBlock;
    if (pdev_ >= 0) {
        const int FP = FF - FF2_;
        // Direct P2P FP16 push -> peer quantizes straight from FP16 into pact_ (zero f16_to_f32!)
        muse_f32_to_f16_v(xc_.p, px16_.p, (int64_t) B * E, st_);
        CUDA_CHECK(cudaEventRecord(ev_to_[l], st_));
        DeviceScope dp(pdev_);
        CUDA_CHECK(cudaStreamWaitEvent(pst_, ev_to_[l], 0));
        const PeerLayer & P = players_[l];
        muse_quantize_f16_act(px16_.p, B, E, pact_, pst_);
        gemv(P.gu, &pact_, nullptr, 0, B, pg_, FP, false, pst_, GemvSplit{FP, pu_, FP});
        quantize_act_silu_mul(pg_, pu_, FP, B, FP, pact_, pst_);
        gemv(P.down, &pact_, nullptr, 0, B, pd_, E, false, pst_);
        muse_f32_to_f16_v(pd_.p, din16_.p, (int64_t) B * E, pst_);
        CUDA_CHECK(cudaEventRecord(ev_back_[l], pst_));
    }
    quantize_act(xc_, E, B, E, act_, st_);
    gemv(L.gu, &act_, nullptr, 0, B, g_, FF2_, false, st_, GemvSplit{FF2_, u_, FF2_});
    quantize_act_silu_mul(g_, u_, FF2_, B, FF2_, act_, st_);
    gemv(L.down, &act_, nullptr, 0, B, a_, E, false, st_);
    if (pdev_ >= 0) {
        CUDA_CHECK(cudaStreamWaitEvent(st_, ev_back_[l], 0));
        muse_add_f16_inplace(a_.p, din16_.p, (int64_t) B * E, st_);
    }
}

void MuseDFlash::head() {
    const int R = kBlock - 1, NL = (int) layers_.size();
    if (pdev_ >= 0 && main1_) {
        muse_f32_to_f16_v(xn_.p, pxn16_.p, (int64_t) R * E, st_);
        CUDA_CHECK(cudaEventRecord(ev_to_[NL], st_));
        DeviceScope dp(pdev_);
        CUDA_CHECK(cudaStreamWaitEvent(pst_, ev_to_[NL], 0));
        muse_quantize_f16_act(pxn16_.p, R, E, pact_, pst_);
        gemv(main1_->output, &pact_, nullptr, 0, R, plogits_, Vp_, false, pst_);
        topk_rows(plogits_, R, Vp_, topk_, pids_, pvals_, pst_);
        CUDA_CHECK(cudaMemcpyAsync(rids_.p, pids_.p, (size_t) R * topk_ * sizeof(int32_t), cudaMemcpyDeviceToDevice, pst_));
        CUDA_CHECK(cudaMemcpyAsync(rvals_.p, pvals_.p, (size_t) R * topk_ * sizeof(float), cudaMemcpyDeviceToDevice, pst_));
        CUDA_CHECK(cudaEventRecord(ev_back_[NL], pst_));
    }
    gemv(main0_->output, &act_, nullptr, 0, R, logits_, V0_, false, st_);
    topk_rows(logits_, R, V0_, topk_, cids_, cvals_, st_);
    if (pdev_ >= 0 && main1_) {
        CUDA_CHECK(cudaStreamWaitEvent(st_, ev_back_[NL], 0));
        dflash_merge_topk(cids_, cvals_, rids_, rvals_, V0_, R, topk_, st_);
    }
    if (logit_scale_ != 1.f || softcap_ > 0.f)
        muse_logit_scale_softcap(cvals_, (int64_t) R * topk_, logit_scale_, softcap_, st_);
}

void MuseDFlash::enqueue_block() {
    const int B = kBlock, G = E / gsize_;
    const size_t ls = (size_t) kRing * HKV * D;
    const int * spos = (const int *) par_.p;
    dequant_gather(main0_->tok_embd, h_tok_, B, x_, st_);
    if (use_embd_norm_) muse_rmsnorm(x_, nullptr, x_, B, E, eps_, st_);

    for (int l = 0; l < (int) layers_.size(); ++l) {
        const Layer & L = layers_[l];
        half * kr = kc_[cur_].p + l * ls, * vr = vc_[cur_].p + l * ls;
        muse_rmsnorm_q(x_, F(L.in_norm), xn_, B, E, eps_, act_, st_);
        gemv(L.aconv_proj, &act_, xn_, E, B, dyn_, 4 * G, false, st_);
        dflash_conv(xn_, dyn_, L.aconv_base, xc_, B, E, gsize_, 0, st_);
        quantize_act(xc_, E, B, E, act_, st_);
        gemv(L.wq, &act_, xc_, E, B, q_, H * D, false, st_);
        gemv(L.wkv, &act_, xc_, E, B, k_, HKV * D, false, st_, GemvSplit{HKV * D, v_, (int64_t) HKV * D});
        dflash_headnorm_rope(q_, B, H, D, F(L.q_norm), spos, theta_, eps_, st_);
        dflash_headnorm_rope(k_, B, HKV, D, F(L.k_norm), spos, theta_, eps_, st_);
        dflash_kv_store(k_, v_, kr, vr, B, HKV * D, kRing, spos, st_);
        // Volta Tensor-Core FlashAttention + fused ActQ8 straight into act_ (zero o_ HBM write!)
        muse_dflash_attn_tc(q_, kr, vr, attn_scratch_, nullptr, &act_, par_, B, H, HKV, D, kRing, win_, st_);
        gemv(L.wo, &act_, nullptr, 0, B, a_, E, false, st_);
        dflash_conv(a_, dyn_, L.aconv_base, xc_, B, E, gsize_, 1, st_);
        add_rows(x_, xc_, (int64_t) B * E, st_);
        muse_rmsnorm_q(x_, F(L.post_norm), xn_, B, E, eps_, act_, st_);
        gemv(L.mconv_proj, &act_, xn_, E, B, dyn_, 4 * G, false, st_);
        dflash_conv(xn_, dyn_, L.mconv_base, xc_, B, E, gsize_, 0, st_);
        ffn(l);
        dflash_conv(a_, dyn_, L.mconv_base, xc_, B, E, gsize_, 1, st_);
        add_rows(x_, xc_, (int64_t) B * E, st_);
    }

    // Drafted rows 1..B-1: final norm, target's split head, rank-256 candidate selector
    muse_rmsnorm_q(x_.p + E, F(norm_), xn_, B - 1, E, eps_, act_, st_);
    head();
    gemv(sel_proj_, &act_, xn_, E, B - 1, hp_, rank_, false, st_);
    muse_dflash_select(cids_, cvals_, hp_, sel_pre_, sel_succ_, par_, B - 1, topk_, rank_, out_, prob_, qout_, st_);
    CUDA_CHECK(cudaMemcpyAsync(h_out_, out_.p, (B - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(h_prob_, prob_.p, (B - 1) * sizeof(float), cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(h_q_, qout_.p, (size_t) (B - 1) * topk_ * sizeof(float), cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(h_cand_, cids_.p, (size_t) (B - 1) * topk_ * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
}

void MuseDFlash::draft_block(int anchor, int s) {
    h_tok_[0] = anchor;
    h_par_->s = s;
    h_par_->lo = std::max(valid_lo_[cur_], s - (win_ - 1));
    h_par_->nkeys = s + kBlock - h_par_->lo;
    h_par_->anchor = anchor;
    h_par_->temp = temp_;
    for (int i = 0; i < kBlock; ++i) {
        uint64_t z = (rng_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        h_par_->u[i] = (float) ((z ^ (z >> 31)) >> 40) / 16777216.f;
    }
    CUDA_CHECK(cudaMemcpyAsync(par_.p, h_par_, sizeof(DFlashParams), cudaMemcpyHostToDevice, st_));
    static const bool graphs = !getenv("BNK_DFLASH_GRAPH") || atoi(getenv("BNK_DFLASH_GRAPH")) != 0;
    cudaGraphExec_t & ge = graphs_[cur_];
    if (graphs && !ge) {
        cudaGraph_t gr;
        CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        enqueue_block();
        CUDA_CHECK(cudaStreamEndCapture(st_, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
        cudaGraphDestroy(gr);
    }
    if (graphs) CUDA_CHECK(cudaGraphLaunch(ge, st_));
    else enqueue_block();
    CUDA_CHECK(cudaStreamSynchronize(st_));
    ndrafts_ = kBlock - 1;
    for (int i = 0; i < ndrafts_; ++i) {
        drafts_[i] = h_out_[i];
        probs_[i] = h_prob_[i];
    }
    auto & ds = dists_[cur_];
    ds.assign(temp_ > 0.f ? ndrafts_ : 0, {});
    for (int i = 0; i < (int) ds.size(); ++i)
        for (int j = 0; j < topk_; ++j)
            if (h_q_[i * topk_ + j] > 0.f) ds[i].emplace_back(h_cand_[i * topk_ + j], h_q_[i * topk_ + j]);
    next_ = 0;
}

int MuseDFlash::run(const float * R_rows, const int32_t * next_tokens, int n, int cell0, bool draft, float * prob) {
    DeviceScope ds(dev_);
    const double t0 = now_ms();
    const int64_t row0 = (R_rows - res_) / E;
    if (row0 < 0 || row0 + n > kMaxWindowDense)
        throw std::runtime_error("muse_dflash: rows outside the decode window");
    feed(acc_ + row0 * E, n, cell0);
    int d = -1;
    if (draft) {
        draft_block(next_tokens[n - 1], cell0 + n);
        d = drafts_[0];
        if (prob) *prob = probs_[0];
        next_ = 1;
    }
    ms += now_ms() - t0;
    calls++;
    return d;
}

int MuseDFlash::step(int32_t, int, float * prob) {
    if (next_ >= ndrafts_) {
        if (prob) *prob = 0.f;
        return -1;
    }
    if (prob) *prob = probs_[next_];
    return drafts_[next_++];
}

void MuseDFlash::run_multi(const std::vector<RunItem> & items, int32_t * tok_out, float * prob_out) {
    const int keep = cur_;
    multi_drafts_.resize(items.size());
    multi_probs_.resize(items.size());
    multi_next_.assign(items.size(), 1);
    mmap_.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const RunItem & it = items[i];
        select(it.slot);
        tok_out[i] = run(it.R_rows, it.tokens, it.n, it.cell0, true, &prob_out[i]);
        multi_drafts_[i].assign(drafts_, drafts_ + ndrafts_);
        multi_probs_[i].assign(probs_, probs_ + ndrafts_);
        mmap_[i] = (int) i;
    }
    select(keep);
}

void MuseDFlash::step_multi(const std::vector<StepItem> & items, int32_t * tok_out, float * prob_out) {
    std::vector<int> map(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const int p = map[i] = mmap_.at(items[i].prev);
        int & nx = multi_next_[p];
        if (nx < (int) multi_drafts_[p].size()) {
            tok_out[i] = multi_drafts_[p][nx];
            prob_out[i] = multi_probs_[p][nx];
            ++nx;
        } else {
            tok_out[i] = -1;
            prob_out[i] = 0.f;
        }
    }
    mmap_ = map;
}

}  // namespace bnk
