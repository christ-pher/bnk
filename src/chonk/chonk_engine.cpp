#include "chonk/chonk_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <cublas_v2.h>

#include "dense/dense_attn.h"
#include "kernels/gemm.h"
#include "kernels/ops.h"

namespace bnk {

namespace {
constexpr int kCkpts = 8;      // snapshots of the recurrent states kept on the host (~31 MB each)
constexpr int kDsaRows = 64;   // queries whose indexer scores are computed at once (a [rows][context] fp32 buffer)
constexpr int kDsaSplits = 16; // a decode window's selected keys split over this many blocks per query
}

ChonkEngine::~ChonkEngine() {
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        if (sp->done) cudaEventDestroy(sp->done);
        if (sp->st) cudaStreamDestroy(sp->st);
    }
    if (h_tok_) cudaFreeHost(h_tok_);
}

std::vector<int> ChonkEngine::devices() const {
    std::vector<int> d;
    for (const auto & s : stages_) d.push_back(s->dev);
    return d;
}

StageInfo ChonkEngine::stage_info(int i) const {
    const Stage & s = *stages_[i];
    StageInfo r;
    r.device = s.dev;
    r.layer_begin = s.W.b0;
    r.layer_end = s.W.b1;
    r.gpu_ms = s.gpu_ms;
    r.gpu_forwards = s.forwards;
    r.prompt_ms = s.prompt_ms;
    r.prompt_tokens = s.prompt_tokens;
    return r;
}

void ChonkEngine::load(const std::string & path, const EngineOptions & opt) {
    opt_ = opt;
    gguf_.open(path);
    gguf_.prefetch();
    cfg_ = ChonkWeights::read_config(gguf_);
    const ChonkConfig & c = cfg_;
    // the GPUs: --gpus, else every GPU (up to two)
    std::vector<int> gpus;
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (opt.gpus.empty() || opt.gpus[0] < 0) {
        for (int d = 0; d < std::min(ndev, 2); ++d) gpus.push_back(d);
    } else {
        gpus = opt.gpus;
    }
    // tests: BNK_CHONK_BLOCKS=N loads only the first N blocks on the first GPU, no head (their streams compared with
    // the reference's: tests/test_chonk --streams)
    const int only = env_int("BNK_CHONK_BLOCKS", 0);
    if (only > 0) gpus.resize(1);
    const int n = (int) gpus.size();
    // the split: blocks in order, each stage about an equal share of the bytes (the embedding on the first, the
    // head on the last); BNK_CHONK_SPLIT=b: stage 0 takes blocks [0, b)
    std::vector<int> bounds = {0};
    if (n == 2) {
        size_t total = 0;
        std::vector<size_t> bb(c.n_block);
        for (int b = 0; b < c.n_block; ++b) total += bb[b] = ChonkWeights::block_bytes(gguf_, b);
        const size_t emb = gguf_.get("token_embd.weight").nbytes, hd = gguf_.get("output.weight").nbytes;
        int split = env_int("BNK_CHONK_SPLIT", 0);
        if (split <= 0) {
            const double target = (total + emb + hd) / 2.0;
            size_t acc = emb;
            split = 0;
            while (split < c.n_block - 1 && acc + bb[split] / 2 < target) acc += bb[split++];
        }
        bounds.push_back(split);
    }
    bounds.push_back(only > 0 ? std::min(only, c.n_block) : c.n_block);
    has_head_ = bounds.back() == c.n_block;
    chunk_ = std::max(kChonkWin + 1, std::min(env_int("BNK_CHONK_CHUNK", 512), 2048));
    const int W = chunk_, E = c.E, P = W * c.n_used;
    const int NZ = c.gdp_conv_ch() + c.gdp_od();
    const int qkv_w = c.q_dim() + 2 * c.head_dim;
    const int maxk = std::max({c.F_dense, c.F_shared, c.q_dim(), c.gdp_od(), E});
    for (int i = 0; i < n; ++i) {
        auto sp = std::make_unique<Stage>();
        Stage & s = *sp;
        s.dev = gpus[i];
        CUDA_CHECK(cudaSetDevice(s.dev));
        DeviceScope ds(s.dev);
        CUDA_CHECK(cudaStreamCreateWithFlags(&s.st, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming));
        s.W.load(gguf_, bounds[i], bounds[i + 1], i == 0, i == n - 1 && has_head_, opt.verbose);
        const int nb = bounds[i + 1] - bounds[i];
        s.conv.resize(nb); s.ssm.resize(nb); s.conv_save.resize(nb); s.ssm_save.resize(nb);
        s.kc.resize(nb); s.vc.resize(nb); s.ikc.resize(nb);
        for (int b = 0; b < nb; ++b) {
            const ChonkBlock & B = s.W.blocks[b];
            if (B.mixer == 'M') {
                const size_t ns = (size_t) c.gdp_h * c.gdp_k * c.gdp_v;
                s.conv[b].alloc((size_t) 3 * c.gdp_conv_ch());
                s.ssm[b].alloc(ns);
                s.conv_save[b].alloc((size_t) 3 * c.gdp_conv_ch());
                s.ssm_save[b].alloc(ns);
            } else {
                s.kc[b].alloc((size_t) opt.max_ctx * c.head_dim);
                s.vc[b].alloc((size_t) opt.max_ctx * c.head_dim);
                kv_bytes_ += (size_t) 2 * opt.max_ctx * c.head_dim * sizeof(half);
                if (B.idx_wq.valid()) {
                    s.ikc[b].alloc((size_t) opt.max_ctx * c.idx_dim);
                    kv_bytes_ += (size_t) opt.max_ctx * c.idx_dim * sizeof(half);
                }
            }
        }
        s.S.alloc((size_t) W * kChonkStreams * E);
        for (DevBuf<float> * b : {&s.h, &s.sc, &s.g, &s.u, &s.u2, &s.x}) b->alloc((size_t) W * E);
        s.proj.alloc((size_t) W * std::max({NZ, qkv_w, c.F_dense}));
        s.cy.alloc((size_t) W * c.gdp_conv_ch());
        s.dbb.alloc((size_t) W * c.gdp_h * (1 + c.gdp_nh));
        s.gg.alloc((size_t) W * c.gdp_h);
        s.beta.alloc((size_t) W * c.gdp_h * c.gdp_nh);
        s.o.alloc((size_t) W * c.gdp_od());
        s.yn.alloc((size_t) W * c.gdp_od());
        s.q.alloc((size_t) W * c.q_dim());
        s.ao.alloc((size_t) W * c.q_dim());
        s.attn_scratch.alloc(attention_decode_tc_scratch_floats(kChonkWin, c.n_head, c.head_dim));
        s.rlog.alloc((size_t) W * c.n_exp);
        s.iq.alloc((size_t) W * c.idx_heads * c.idx_dim); s.ik.alloc((size_t) W * c.idx_dim);
        s.iw.alloc((size_t) W * c.idx_heads);
        s.iscore.alloc((size_t) kDsaRows * opt.max_ctx);
        s.isel.alloc((size_t) W * c.idx_topk); s.icnt.alloc(W);
        s.sp_scratch.alloc(chonk_sparse_attn_scratch_floats(kChonkWin, c.n_head, kDsaSplits));
        s.lat.alloc((size_t) W * c.L); s.lat_out.alloc((size_t) W * c.L); s.lat_n.alloc((size_t) W * c.L);
        s.hbuf.alloc((size_t) W * std::max(c.F_shared, c.F_dense));
        s.tok.alloc(W);
        s.mids.alloc(P); s.mw.alloc(P);
        s.mplan.alloc(chonk_moe_plan_ints(P, c.n_exp));
        const int mk = std::max(c.L, c.F_exp);
        s.mq.alloc((size_t) P * mk); s.mqd.alloc((size_t) P * mk / 32);
        s.mh.alloc((size_t) P * c.F_exp); s.my.alloc((size_t) P * c.L);
        s.d_pos.alloc(1);
        s.actq.alloc((size_t) kMaxGemvRows * maxk); s.actd.alloc((size_t) kMaxGemvRows * maxk / 32);
        s.acts.alloc((size_t) kMaxGemvRows * maxk / 16); s.acth.alloc((size_t) kMaxGemvRows * maxk);
        s.act.q = s.actq; s.act.d = s.actd; s.act.s = s.acts; s.act.h = s.acth;
        s.gemm.init(s.st, (size_t) std::max<int64_t>({(int64_t) NZ * E, (int64_t) c.F_dense * E, (int64_t) c.q_dim() * E}),
                    (size_t) W * maxk);
        if (i == n - 1) {
            s.logits.alloc((size_t) kChonkWin * c.n_vocab);
            s.argmax_dev.alloc(kChonkWin);
        }
        stages_.push_back(std::move(sp));
    }
    for (int i = 0; i + 1 < n; ++i) {   // peer copies of the streams from stage i to i + 1
        int ok = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&ok, stages_[i + 1]->dev, stages_[i]->dev));
        if (ok) {
            DeviceScope ds(stages_[i + 1]->dev);
            const cudaError_t e = cudaDeviceEnablePeerAccess(stages_[i]->dev, 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else CUDA_CHECK(e);
        }
    }
    CUDA_CHECK(cudaSetDevice(stages_[0]->dev));
    CUDA_CHECK(cudaHostAlloc((void **) &h_tok_, (size_t) (W + 1) * 4, cudaHostAllocPortable));
    if (!opt.mmproj.empty()) {   // images: the encoder on stage 0's GPU (its weights stream from pinned host memory)
        Stage & s0 = *stages_[0];
        DeviceScope ds(s0.dev);
        images_ = std::make_unique<ImageStore>();
        images_->cache_limit = (size_t) (opt.vision_cache_gib * 1073741824.0);
        images_->open(opt.mmproj, s0.dev, nullptr, opt.verbose);
        VisionEncoder & enc = images_->encoder();
        if (images_->cfg().kind != Projector::Nemochonk || images_->cfg().out_dim != c.E)
            throw std::runtime_error("vision: " + opt.mmproj + " is not Mistral 5 Nano's encoder (nemochonk, out " +
                                     std::to_string(c.E) + ")");
        // the row markers are the language model's own embeddings of [IMG_BREAK] and [IMG_END]
        DevBuf<int32_t> ids;
        DevBuf<float> rows;
        ids.alloc(2);
        rows.alloc((size_t) 2 * c.E);
        const int32_t hid[2] = {enc.break_id, enc.end_id};
        CUDA_CHECK(cudaMemcpy(ids.p, hid, 8, cudaMemcpyHostToDevice));
        dequant_gather(s0.W.tok_embd, ids, 2, rows, s0.st);
        std::vector<float> m((size_t) 2 * c.E);
        CUDA_CHECK(cudaMemcpyAsync(m.data(), rows.p, m.size() * 4, cudaMemcpyDeviceToHost, s0.st));
        CUDA_CHECK(cudaStreamSynchronize(s0.st));
        enc.set_markers(m);
    }
    ckpts_.resize(kCkpts);
    reset();
    if (opt.verbose) {
        for (const auto & sp : stages_) {
            DeviceScope ds(sp->dev);
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            fprintf(stderr, "bnk: nemochonk: GPU %d: blocks %d-%d, %.1f GiB free\n", sp->dev, sp->W.b0, sp->W.b1 - 1,
                    fr / double(1 << 30));
        }
        fprintf(stderr, "bnk: nemochonk: context %d (K/V %.2f GiB), prompt chunks of %d\n", opt.max_ctx,
                kv_bytes_ / double(1 << 30), chunk_);
    }
}

// ------------------------------------------------------------------------------------------------ state
void ChonkEngine::reset() {
    history_.clear();
    pending_T_ = 0;
    for (auto & k : ckpts_) k.pos = -1;
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        for (auto & b : sp->conv) if (b.p) CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.n * 4, sp->st));
        for (auto & b : sp->ssm) if (b.p) CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.n * 4, sp->st));
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
}

void ChonkEngine::save_states(bool to_save) {
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        for (size_t b = 0; b < sp->conv.size(); ++b) {
            if (!sp->conv[b].p) continue;
            DevBuf<float> & c0 = to_save ? sp->conv_save[b] : sp->conv[b], & c1 = to_save ? sp->conv[b] : sp->conv_save[b];
            DevBuf<float> & s0 = to_save ? sp->ssm_save[b] : sp->ssm[b], & s1 = to_save ? sp->ssm[b] : sp->ssm_save[b];
            CUDA_CHECK(cudaMemcpyAsync(c0.p, c1.p, c0.n * 4, cudaMemcpyDeviceToDevice, sp->st));
            CUDA_CHECK(cudaMemcpyAsync(s0.p, s1.p, s0.n * 4, cudaMemcpyDeviceToDevice, sp->st));
        }
    }
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
}

void ChonkEngine::checkpoint() {
    const int p = pos();
    if (p == 0 || pending_T_) return;
    for (auto & k : ckpts_)
        if (k.pos == p) { k.age = ++ckpt_age_; return; }
    int slot = -1;
    for (int i = 0; i < (int) ckpts_.size(); ++i)
        if (ckpts_[i].pos < 0) { slot = i; break; }
    if (slot < 0)
        slot = (int) (std::min_element(ckpts_.begin(), ckpts_.end(), [](const Ckpt & a, const Ckpt & b) { return a.age < b.age; }) - ckpts_.begin());
    Ckpt & k = ckpts_[slot];
    size_t n = 0;
    for (auto & sp : stages_)
        for (size_t b = 0; b < sp->conv.size(); ++b) n += sp->conv[b].n + sp->ssm[b].n;
    k.data.resize(n);
    size_t off = 0;
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        for (size_t b = 0; b < sp->conv.size(); ++b)
            for (DevBuf<float> * d : {&sp->conv[b], &sp->ssm[b]}) {
                if (!d->n) continue;
                CUDA_CHECK(cudaMemcpyAsync(k.data.data() + off, d->p, d->n * 4, cudaMemcpyDeviceToHost, sp->st));
                off += d->n;
            }
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
    k.pos = p;
    k.age = ++ckpt_age_;
}

int ChonkEngine::rollback(int max_pos) {
    int best = -1;
    for (int i = 0; i < (int) ckpts_.size(); ++i) {
        const auto & k = ckpts_[i];
        if (k.pos >= 0 && k.pos <= max_pos && k.pos <= pos() && (best < 0 || k.pos > ckpts_[best].pos)) best = i;
    }
    if (best < 0) return -1;
    const Ckpt & k = ckpts_[best];
    size_t off = 0;
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        for (size_t b = 0; b < sp->conv.size(); ++b)
            for (DevBuf<float> * d : {&sp->conv[b], &sp->ssm[b]}) {
                if (!d->n) continue;
                CUDA_CHECK(cudaMemcpyAsync(d->p, k.data.data() + off, d->n * 4, cudaMemcpyHostToDevice, sp->st));
                off += d->n;
            }
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
    const int p = k.pos;
    history_.resize(p);
    pending_T_ = 0;
    ckpts_[best].age = ++ckpt_age_;
    for (auto & c : ckpts_)
        if (c.pos > p) c.pos = -1;
    return p;
}

int ChonkEngine::reusable(const std::vector<int32_t> & prompt) const {
    const auto & h = history_;
    size_t common = 0;
    while (common < h.size() && common < prompt.size() && h[common] == prompt[common]) ++common;
    if (!h.empty() && common == h.size() && h.size() < prompt.size()) return (int) h.size();
    if (common == 0) return 0;
    const int lim = (int) std::min(common, prompt.size() - 1);
    int best = 0;
    for (const auto & k : ckpts_)
        if (k.pos >= 0 && k.pos <= lim && k.pos <= (int) h.size()) best = std::max(best, k.pos);
    return best;
}

// ------------------------------------------------------------------------------------------------ pieces
void ChonkEngine::mm(Stage & s, const QMat & W, const float * x, int64_t ldx, int T, float * y, int64_t ldy) {
    if (T <= 0) return;
    if (T <= kMaxGemvRows) {
        gemv_auto(W, x, ldx, T, y, ldy, false, s.act, s.st);
    } else if (W.type == 0) {   // F32 (router, decay / beta): fp32 on the CUDA cores, as the reference computes them
        const float one = 1.f, zero = 0.f;
        if (cublasSgemm(s.gemm.handle(), CUBLAS_OP_T, CUBLAS_OP_N, (int) W.rows, T, (int) W.cols, &one, (const float *) W.data,
                        (int) W.cols, x, (int) ldx, &zero, y, (int) ldy) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("nemochonk: cublasSgemm failed");
    } else {
        s.gemm.run(W, x, ldx, T, y, ldy);
    }
}

void ChonkEngine::flush_write(Stage & s, int T) {
    if (!s.pend_wr) return;
    chonk_wide(s.S, T, cfg_.E, s.pend_wr, s.pend_u, s.pend_u2, WideRd{}, nullptr, nullptr, nullptr, nullptr, nullptr,
               cfg_.eps, s.st);
    s.pend_wr = nullptr;
}

// one block over T rows at positions pos0..: the reads (with the previous block's write), the mixer, its write and
// the FFN's read, the FFN (its write left pending for the next read)
void ChonkEngine::block(Stage & s, int bi, int T, int pos0) {
    const ChonkConfig & c = cfg_;
    const ChonkBlock & B = s.W.blocks[bi - s.W.b0];
    const int lb = bi - s.W.b0, E = c.E;
    cudaStream_t st = s.st;
    if (B.ffn == 'E')
        chonk_wide(s.S, T, E, s.pend_wr, s.pend_u, s.pend_u2, B.attn_rd, B.attn_norm, s.h, &B.sc_rd, B.sc_norm, s.sc, c.eps, st);
    else
        chonk_wide(s.S, T, E, s.pend_wr, s.pend_u, s.pend_u2, B.attn_rd, B.attn_norm, s.h, nullptr, nullptr, nullptr, c.eps, st);
    s.pend_wr = nullptr;
    // ---- the mixer: its output in u
    if (B.mixer == 'M') {
        const int H = c.gdp_h, K = c.gdp_k, V = c.gdp_v, NH = c.gdp_nh, C = c.gdp_conv_ch(), OD = c.gdp_od();
        const int NZ = C + OD;
        mm(s, B.qkvz, s.h, E, T, s.proj, NZ);
        mm(s, B.db, s.h, E, T, s.dbb, H * (1 + NH));
        chonk_conv_silu(s.proj, NZ, s.conv[lb], B.conv_w, s.cy, T, C, st);
        chonk_l2norm(s.cy, C, T, H + H * NH, K, 1e-6f, st);   // q then the keys: contiguous vectors of K
        chonk_gdp_gates(s.dbb, H * (1 + NH), B.a_log, B.dt_bias, s.gg, s.beta, T, H, H * NH, st);
        chonk_gdp_rec(s.cy, C, s.gg, s.beta, s.ssm[lb], s.o, T, H, K, V, NH, st);
        chonk_gated_norm(s.o, s.proj.p + C, NZ, B.o_norm, s.yn, T, H, V, c.eps, st);
        mm(s, B.gdp_out, s.yn, OD, T, s.u, E);
    } else {
        const int QD = c.q_dim(), D = c.head_dim, W3 = QD + 2 * D;
        mm(s, B.qkv, s.h, E, T, s.proj, W3);
        chonk_kv_store(s.proj.p + QD, s.proj.p + QD + D, W3, s.kc[lb], s.vc[lb], s.d_pos, pos0, T, D, st);
        CUDA_CHECK(cudaMemcpy2DAsync(s.q.p, (size_t) QD * 4, s.proj.p, (size_t) W3 * 4, (size_t) QD * 4, T,
                                     cudaMemcpyDeviceToDevice, st));
        const float scale = 1.f / std::sqrt((float) D);
        // DSA: the indexer keys of every token are cached (later queries select among them); each query attends to
        // its indexer's top idx_topk keys, all of them while it sees no more than that (then the dense kernels run)
        const bool has_idx = B.idx_wq.valid();
        if (has_idx) {
            const int IH = c.idx_heads, ID = c.idx_dim;
            chonk_layernorm(s.h, E, B.idx_q_norm, B.idx_q_norm_b, s.x, E, T, E, c.idx_eps, st);
            mm(s, B.idx_wq, s.x, E, T, s.iq, IH * ID);
            mm(s, B.idx_wk, s.h, E, T, s.ik, ID);
            chonk_layernorm(s.ik, ID, B.idx_k_norm, B.idx_k_norm_b, s.ik, ID, T, ID, c.idx_eps, st);
            chonk_store_h(s.ik, ID, s.ikc[lb], s.d_pos, pos0, T, ID, st);
            mm(s, B.idx_wts, s.h, E, T, s.iw, IH);
        }
        if (has_idx && pos0 + T > c.idx_topk) {
            const int IH = c.idx_heads, ID = c.idx_dim, K = c.idx_topk;
            const float wscale = 1.f / std::sqrt((float) ID * IH);
            for (int r0 = 0; r0 < T; r0 += kDsaRows) {
                const int n = std::min(kDsaRows, T - r0);
                chonk_dsa_select(s.iq.p + (size_t) r0 * IH * ID, s.iw.p + (size_t) r0 * IH, wscale, s.ikc[lb], n, IH, ID,
                                 pos0 + r0, K, s.iscore, opt_.max_ctx, s.isel.p + (size_t) r0 * K, s.icnt.p + r0, st);
            }
            chonk_sparse_attn(s.q, s.kc[lb], s.vc[lb], s.isel, s.icnt, K, T, c.n_head, D, scale, s.ao, s.sp_scratch,
                              T <= kChonkWin ? kDsaSplits : 1, st);
        } else {
            const bool ok = T <= kChonkWin
                                ? attention_decode_tc(s.q, s.kc[lb], s.vc[lb], nullptr, s.ao, T, c.n_head, 1, D, s.d_pos, scale,
                                                      s.attn_scratch, st)
                                : attention_prefill_tc(s.q, s.kc[lb], s.vc[lb], nullptr, s.ao, T, c.n_head, 1, D, pos0, scale, st);
            if (!ok) throw std::runtime_error("nemochonk: attention kernel unsupported");
        }
        mm(s, B.attn_out, s.ao, QD, T, s.u, E);
    }
    if (!B.ffn) {
        s.pend_wr = &B.attn_wr;
        s.pend_u = s.u;
        s.pend_u2 = nullptr;
        return;
    }
    chonk_wide(s.S, T, E, &B.attn_wr, s.u, nullptr, B.ffn_rd, B.ffn_norm, s.g, nullptr, nullptr, nullptr, c.eps, st);
    if (B.ffn == '-') {
        mm(s, B.up, s.g, E, T, s.hbuf, c.F_dense);
        chonk_relu2c(s.hbuf, c.F_dense, T, c.F_dense, c.clamp, st);
        mm(s, B.down, s.hbuf, c.F_dense, T, s.u2, E);
        s.pend_wr = &B.ffn_wr;
        s.pend_u = s.u2;
        s.pend_u2 = nullptr;
        return;
    }
    // MoE: routed experts on the latent of the shortcut (read at the block's start), shared expert on the FFN read
    mm(s, B.router, s.sc, E, T, s.rlog, c.n_exp);
    mm(s, B.lat_down, s.sc, E, T, s.lat, c.L);
    ChonkMoe a;
    a.logits = s.rlog;
    a.bias = B.exp_bias;
    a.w_scale = c.w_scale;
    a.T = T;
    a.k = c.n_used;
    a.n_exp = c.n_exp;
    a.L = c.L;
    a.F = c.F_exp;
    a.clamp = c.clamp;
    a.x = s.lat;
    a.up = (const uint8_t *) B.exp_up.data;
    a.up_rb = B.exp_up.row_bytes;
    a.down = (const uint8_t *) B.exp_down.data;
    a.down_rb = B.exp_down.row_bytes;
    a.ids = s.mids;
    a.w = s.mw;
    a.plan = s.mplan;
    a.q = s.mq;
    a.qd = s.mqd;
    a.h = s.mh;
    a.y = s.my;
    a.out = s.lat_out;
    chonk_moe(a, st);
    rmsnorm_rows(s.lat_out, B.lat_norm, s.lat_n, T, c.L, c.L, c.L, c.eps, st);
    mm(s, B.lat_up, s.lat_n, c.L, T, s.u, E);
    mm(s, B.sh_up, s.g, E, T, s.hbuf, c.F_shared);
    chonk_relu2c(s.hbuf, c.F_shared, T, c.F_shared, c.clamp, st);
    mm(s, B.sh_down, s.hbuf, c.F_shared, T, s.u2, E);
    s.pend_wr = &B.ffn_wr;
    s.pend_u = s.u;
    s.pend_u2 = s.u2;
}

// the last stage: the final read (with the last block's write) and the head's rows
void ChonkEngine::head(Stage & s, int T) {
    const ChonkConfig & c = cfg_;
    const int E = c.E, V = c.n_vocab;
    chonk_wide(s.S, T, E, s.pend_wr, s.pend_u, s.pend_u2, s.W.out_rd, s.W.output_norm, s.x, nullptr, nullptr, nullptr, c.eps, s.st);
    s.pend_wr = nullptr;
    if (T <= kChonkWin) {
        mm(s, s.W.output, s.x, E, T, s.logits, V);
        logits_rows_ = T;
        if (logits_hook) {
            CUDA_CHECK(cudaStreamSynchronize(s.st));
            logits_hook(pos(), T, s.logits);
        }
    } else if (logits_hook) {
        const int pos0 = pos();
        for (int r0 = 0; r0 < T; r0 += kChonkWin) {
            const int n = std::min(kChonkWin, T - r0);
            mm(s, s.W.output, s.x.p + (size_t) r0 * E, E, n, s.logits, V);
            CUDA_CHECK(cudaStreamSynchronize(s.st));
            logits_hook(pos0 + r0, n, s.logits);
        }
        logits_rows_ = std::min(kChonkWin, T - (T - 1) / kChonkWin * kChonkWin);
        // the last piece stays: its last row is the prompt's (row logits_rows_ - 1)
    } else {
        mm(s, s.W.output, s.x.p + (size_t) (T - 1) * E, E, 1, s.logits, V);
        logits_rows_ = 1;
    }
}

// The forward over T rows at positions pos()..pos()+T-1; head: the logits (false: a replay of accepted rows)
void ChonkEngine::run(const int32_t * tokens, int T, bool with_head) {
    const ChonkConfig & c = cfg_;
    const int pos0 = pos();
    if (T < 1 || T > chunk_) throw std::runtime_error("nemochonk: window out of range");
    if (pos0 + T > opt_.max_ctx) throw std::runtime_error("nemochonk: context full");
    bool imgs = false;
    for (int t = 0; t < T; ++t) {
        imgs |= is_image_id(tokens[t]);
        h_tok_[t] = is_image_id(tokens[t]) ? 0 : tokens[t];   // an image cell's row is the encoder's (placed below)
    }
    if (imgs) {
        if (!images()) throw std::runtime_error("nemochonk: an image in the prompt, but no vision encoder (mmproj)");
        seq_.assign(history_.begin(), history_.end());
        seq_.insert(seq_.end(), tokens, tokens + T);
    }
    h_tok_[chunk_] = pos0;
    const double t0 = now_ms();
    for (size_t si = 0; si < stages_.size(); ++si) {
        Stage & s = *stages_[si];
        DeviceScope ds(s.dev);
        CUDA_CHECK(cudaMemcpyAsync(s.d_pos.p, h_tok_ + chunk_, 4, cudaMemcpyHostToDevice, s.st));
        if (si == 0) {
            CUDA_CHECK(cudaMemcpyAsync(s.tok.p, h_tok_, (size_t) T * 4, cudaMemcpyHostToDevice, s.st));
            dequant_gather(s.W.tok_embd, s.tok, T, s.x, s.st);
            if (imgs) images_->put_rows(seq_, pos0, T, s.x, s.st);
            chonk_wide_init(s.x, s.S, T, c.E, s.st);
        } else {
            Stage & p = *stages_[si - 1];
            CUDA_CHECK(cudaStreamWaitEvent(s.st, p.done, 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(s.S.p, s.dev, p.S.p, p.dev, (size_t) T * kChonkStreams * c.E * 4, s.st));
        }
        for (int b = s.W.b0; b < s.W.b1; ++b) {
            block(s, b, T, pos0);
            if (dump_streams) {
                flush_write(s, T);
                std::vector<float> h((size_t) T * kChonkStreams * c.E);
                CUDA_CHECK(cudaMemcpyAsync(h.data(), s.S.p, h.size() * 4, cudaMemcpyDeviceToHost, s.st));
                CUDA_CHECK(cudaStreamSynchronize(s.st));
                streams_dump.push_back(std::move(h));
            }
        }
        if (si + 1 < stages_.size()) {
            flush_write(s, T);
            CUDA_CHECK(cudaEventRecord(s.done, s.st));
        } else if (with_head && has_head_) {
            head(s, T);
        } else {
            flush_write(s, T);
        }
    }
    Stage & last = *stages_.back();
    {
        DeviceScope ds(last.dev);
        CUDA_CHECK(cudaStreamSynchronize(last.st));
    }
    const double dt = now_ms() - t0;
    if (T > kChonkWin) {
        stages_[0]->prompt_ms += dt;
        stages_[0]->prompt_tokens += T;
    } else {
        for (auto & sp : stages_) sp->forwards++;
        stages_[0]->gpu_ms += dt;
    }
    if (with_head) last_T = logits_rows_;
    history_.insert(history_.end(), tokens, tokens + T);
}

void ChonkEngine::prefill(const std::vector<int32_t> & tokens) {
    if (pending_T_) throw std::runtime_error("nemochonk: prefill with a verify window pending");
    if (images()) {   // encode the prompt's new images first
        DeviceScope d0(stages_[0]->dev);
        images_->encode_all(tokens.data(), (int) tokens.size());
    }
    const double t0 = now_ms();
    if (dump_streams) streams_dump.clear();
    for (size_t i = 0; i < tokens.size(); i += chunk_) {
        const int n = (int) std::min<size_t>(chunk_, tokens.size() - i);
        run(tokens.data() + i, n, true);
        if (on_prefill_progress) on_prefill_progress(i + n, tokens.size());
    }
    times.total_ms += now_ms() - t0;
}

void ChonkEngine::forward(const int32_t * tokens, int T, bool commit_all) {
    if (pending_T_) throw std::runtime_error("nemochonk: forward with a verify window pending");
    if (T > kChonkWin) throw std::runtime_error("nemochonk: windows of at most 16 rows");
    const double t0 = now_ms();
    if (!commit_all) {
        save_states(true);
        pending_tok_.assign(tokens, tokens + T);
    }
    if (dump_streams) streams_dump.clear();
    run(tokens, T, true);
    if (!commit_all) pending_T_ = T;
    times.total_ms += now_ms() - t0;
    times.calls++;
}

void ChonkEngine::forward_batch(const std::vector<BatchWin> & wins) {
    if (wins.size() != 1 || wins[0].slot != 0) throw std::runtime_error("nemochonk: one conversation slot");
    forward(wins[0].tokens, wins[0].T, wins[0].commit_all);
}

// a verify window's first c rows stay: when not all of them, the recurrent states go back to before the window and
// the c rows run again (their logits are not needed: the head is skipped; the K/V rows are rewritten the same)
void ChonkEngine::commit(int cnt) {
    if (pending_T_ == 0) throw std::runtime_error("commit: no verify window pending");
    if (cnt < 1 || cnt > pending_T_) throw std::runtime_error("commit: count out of range");
    const int T = pending_T_;
    pending_T_ = 0;
    if (cnt == T) return;
    save_states(false);
    history_.resize(history_.size() - T);
    run(pending_tok_.data(), cnt, false);
}

// ------------------------------------------------------------------------------------------------ logits
int ChonkEngine::argmax(int t) {
    Stage & s = *stages_.back();
    DeviceScope ds(s.dev);
    const int V = cfg_.n_vocab;
    argmax_rows(s.logits.p + (size_t) t * V, 1, V, s.argmax_dev, s.st);
    int32_t r;
    CUDA_CHECK(cudaMemcpyAsync(&r, s.argmax_dev.p, 4, cudaMemcpyDeviceToHost, s.st));
    CUDA_CHECK(cudaStreamSynchronize(s.st));
    return r;
}

void ChonkEngine::argmax_all(int T, int32_t * out, int row0) {
    Stage & s = *stages_.back();
    DeviceScope ds(s.dev);
    const int V = cfg_.n_vocab;
    argmax_rows(s.logits.p + (size_t) row0 * V, T, V, s.argmax_dev, s.st);
    CUDA_CHECK(cudaMemcpyAsync(out, s.argmax_dev.p, (size_t) T * 4, cudaMemcpyDeviceToHost, s.st));
    CUDA_CHECK(cudaStreamSynchronize(s.st));
}

void ChonkEngine::topk_rows_host(int row0, int T, int K, int32_t * ids, float * vals, double * z, float temp) {
    Stage & s = *stages_.back();
    DeviceScope ds(s.dev);
    if (K > kTopkMax || T > kChonkWin) throw std::runtime_error("topk_rows_host: too many");
    if (!s.topk_ids.p) {
        s.topk_ids.alloc((size_t) kChonkWin * kTopkMax);
        s.topk_vals.alloc((size_t) kChonkWin * kTopkMax);
    }
    const int V = cfg_.n_vocab;
    topk_rows(s.logits.p + (size_t) row0 * V, T, V, K, s.topk_ids, s.topk_vals, s.st);
    CUDA_CHECK(cudaMemcpyAsync(ids, s.topk_ids.p, (size_t) T * K * 4, cudaMemcpyDeviceToHost, s.st));
    CUDA_CHECK(cudaMemcpyAsync(vals, s.topk_vals.p, (size_t) T * K * 4, cudaMemcpyDeviceToHost, s.st));
    if (z) {
        if (!s.topk_z.p) s.topk_z.alloc(kChonkWin);
        row_expsum(s.logits.p + (size_t) row0 * V, T, V, temp, s.topk_z.p, s.st);
        CUDA_CHECK(cudaMemcpyAsync(z, s.topk_z.p, (size_t) T * sizeof(double), cudaMemcpyDeviceToHost, s.st));
    }
    CUDA_CHECK(cudaStreamSynchronize(s.st));
}

void ChonkEngine::logits_rows_host(int T, float * out, int row0) {
    Stage & s = *stages_.back();
    DeviceScope ds(s.dev);
    CUDA_CHECK(cudaMemcpy(out, s.logits.p + (size_t) row0 * cfg_.n_vocab, (size_t) T * cfg_.n_vocab * 4, cudaMemcpyDeviceToHost));
}

std::vector<float> ChonkEngine::logits_host(int t) {
    Stage & s = *stages_.back();
    DeviceScope ds(s.dev);
    std::vector<float> v(cfg_.n_vocab);
    CUDA_CHECK(cudaMemcpy(v.data(), s.logits.p + (size_t) t * cfg_.n_vocab, v.size() * 4, cudaMemcpyDeviceToHost));
    return v;
}

}  // namespace bnk
