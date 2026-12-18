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
    if (mtp_.loaded()) mtp_.sync_async();
    if (!stages_.empty()) {
        DeviceScope ds(stages_[0]->dev);
        for (int t = 0; t <= kChonkWin; ++t)
            for (int d = 0; d < 2; ++d)
                for (int c = 0; c < 2; ++c)
                    if (graphs_[t][d][c]) cudaGraphExecDestroy(graphs_[t][d][c]);
    }
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        for (int b = 0; b < 2; ++b) {
            if (sp->done[b]) cudaEventDestroy(sp->done[b]);
            if (sp->copied[b]) cudaEventDestroy(sp->copied[b]);
            if (sp->chunk_done[b]) cudaEventDestroy(sp->chunk_done[b]);
        }
        if (sp->ev_fork) cudaEventDestroy(sp->ev_fork);
        if (sp->ev_join) cudaEventDestroy(sp->ev_join);
        if (sp->sb) cudaStreamDestroy(sp->sb);
        if (sp->st) cudaStreamDestroy(sp->st);
    }
    for (int b = 0; b < 2; ++b)
        if (h_tok_[b]) cudaFreeHost(h_tok_[b]);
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
    std::vector<int> gpus;
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (opt.gpus.empty() || opt.gpus[0] < 0) {
        for (int d = 0; d < std::min(ndev, 2); ++d) gpus.push_back(d);
    } else {
        gpus = opt.gpus;
    }
    const int only = env_int("BNK_CHONK_BLOCKS", 0);
    if (only > 0) gpus.resize(1);
    const int n = (int) gpus.size();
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
    graphs_on_ = opt.use_graphs && env_int("BNK_CHONK_GRAPHS", 1) != 0;

    // Load weights & caches first so we can auto-size chunk_ cleanly to available VRAM if needed
    const bool want_mtp = has_head_ && !opt.mtp.empty() && opt.mtp != "none" && opt.mtp != "off" &&
                          gguf_.find("mtp.linear") != nullptr;
    const int chunk_req = env_int("BNK_CHONK_CHUNK", 2048);
    chunk_ = std::max(kChonkWin + 1, std::min(chunk_req, 2048));
    size_t min_free = (size_t) -1;
    for (int i = 0; i < n; ++i) {
        auto sp = std::make_unique<Stage>();
        Stage & s = *sp;
        s.dev = gpus[i];
        CUDA_CHECK(cudaSetDevice(s.dev));
        DeviceScope ds(s.dev);
        CUDA_CHECK(cudaStreamCreateWithFlags(&s.st, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&s.sb, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_join, cudaEventDisableTiming));
        for (int b = 0; b < 2; ++b) {
            CUDA_CHECK(cudaEventCreateWithFlags(&s.done[b], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&s.copied[b], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&s.chunk_done[b], cudaEventDisableTiming));
        }
        s.W.load(gguf_, bounds[i], bounds[i + 1], i == 0, i == n - 1 && has_head_, opt.verbose);
        const int nb = bounds[i + 1] - bounds[i];
        s.conv.resize(nb); s.ssm.resize(nb); s.conv_win.resize(nb); s.ssm_hist.resize(nb);
        s.kc.resize(nb); s.vc.resize(nb); s.ikc.resize(nb);
        std::vector<const float *> cwin_h, shist_h;
        std::vector<float *> conv_h, ssm_h;
        for (int b = 0; b < nb; ++b) {
            const ChonkBlock & B = s.W.blocks[b];
            if (B.mixer == 'M') {
                const size_t ns = (size_t) c.gdp_h * c.gdp_k * c.gdp_v;
                s.conv[b].alloc((size_t) 3 * c.gdp_conv_ch());
                s.ssm[b].alloc(ns);
                s.conv_win[b].alloc((size_t) kChonkWin * c.gdp_conv_ch());
                s.ssm_hist[b].alloc((size_t) (kChonkWin - 1) * ns);
                cwin_h.push_back(s.conv_win[b].p);
                conv_h.push_back(s.conv[b].p);
                shist_h.push_back(s.ssm_hist[b].p);
                ssm_h.push_back(s.ssm[b].p);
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
        s.n_gdp = (int) conv_h.size();
        if (s.n_gdp > 0) {
            s.d_conv_win_ptrs.alloc(s.n_gdp);
            s.d_conv_ptrs.alloc(s.n_gdp);
            s.d_ssm_hist_ptrs.alloc(s.n_gdp);
            s.d_ssm_ptrs.alloc(s.n_gdp);
            CUDA_CHECK(cudaMemcpy(s.d_conv_win_ptrs.p, cwin_h.data(), (size_t) s.n_gdp * sizeof(float *), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(s.d_conv_ptrs.p, conv_h.data(), (size_t) s.n_gdp * sizeof(float *), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(s.d_ssm_hist_ptrs.p, shist_h.data(), (size_t) s.n_gdp * sizeof(float *), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(s.d_ssm_ptrs.p, ssm_h.data(), (size_t) s.n_gdp * sizeof(float *), cudaMemcpyHostToDevice));
        }
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        if (want_mtp && i == n - 1) {
            const size_t mtp_est = (size_t) 2200 << 20;
            const size_t mtp_kv = (size_t) opt.max_ctx * (2 * c.head_dim + c.idx_dim) * sizeof(half);
            fr = fr > (mtp_est + mtp_kv) ? (fr - mtp_est - mtp_kv) : 0;
        }
        min_free = std::min(min_free, fr);
        stages_.push_back(std::move(sp));
    }
    if (!getenv("BNK_CHONK_CHUNK")) {
        // Leave comfortable headroom for vision encoder (~0.5 GiB) and cuBLAS workspaces
        if (min_free < (size_t) 1600 << 20) chunk_ = std::min(chunk_, 512);
        else if (min_free < (size_t) 2400 << 20) chunk_ = std::min(chunk_, 1024);
    }

    const int W = chunk_, E = c.E, P = W * c.n_used, P_dec = kChonkWin * c.n_used;
    const int NZ = c.gdp_conv_ch() + c.gdp_od();
    const int qkv_w = c.q_dim() + 2 * c.head_dim + c.idx_dim;
    const int maxk = std::max({c.F_dense, c.F_shared, c.q_dim(), c.gdp_od(), E});
    for (int i = 0; i < n; ++i) {
        Stage & s = *stages_[i];
        DeviceScope ds(s.dev);
        for (int b = 0; b < 2; ++b) s.S_buf[b].alloc((size_t) W * kChonkStreams * E);
        s.S_cur = s.S_buf[0].p;
        for (DevBuf<float> * b : {&s.h, &s.sc, &s.u, &s.u2, &s.x}) b->alloc((size_t) W * E);
        s.xh_sc.alloc((size_t) W * E);
        s.proj.alloc((size_t) W * std::max({NZ, qkv_w, c.F_dense}));
        s.cy.alloc((size_t) W * c.gdp_conv_ch());
        s.dbb.alloc((size_t) W * c.gdp_h * (1 + c.gdp_nh));
        s.o.alloc((size_t) W * c.gdp_od());
        s.q.alloc((size_t) W * c.q_dim());
        s.ao.alloc((size_t) W * c.q_dim());
        s.attn_scratch.alloc(attention_decode_tc_scratch_floats(kChonkWin, c.n_head, c.head_dim));
        s.rlog.alloc((size_t) W * c.n_exp);
        s.iq.alloc((size_t) W * c.idx_heads * c.idx_dim);
        s.iw.alloc((size_t) W * c.idx_heads);
        s.iscore.alloc((size_t) kDsaRows * opt.max_ctx);
        s.isel.alloc((size_t) W * c.idx_topk);
        s.icnt.alloc(W);
        s.sp_scratch.alloc(chonk_sparse_attn_scratch_floats(kChonkWin, c.n_head, kDsaSplits));
        s.lat.alloc((size_t) W * c.L);
        s.hbuf.alloc((size_t) W * std::max(c.F_shared, c.F_dense));
        s.tok.alloc(W);
        // Decode MoE scratch (sized for kChonkWin only)
        s.mids.alloc(P);
        s.mw.alloc(P);
        s.mplan.alloc(chonk_moe_plan_ints(P_dec, c.n_exp));
        const int mk = std::max(c.L, c.F_exp);
        s.mq.alloc((size_t) P_dec * mk);
        s.mqd.alloc((size_t) P_dec * mk / 32);
        s.my.alloc((size_t) P_dec * c.L);
        // Prefill Tensor-Core MoE scratch
        s.mperm.alloc(P);
        s.minv.alloc(P);
        s.tc_xh.alloc((size_t) W * c.L);
        s.tc_hh.alloc((size_t) P * c.F_exp);
        s.tc_dh.alloc((size_t) P * c.L);
        s.tc_items_up.alloc(c.n_exp);
        s.tc_items_dn.alloc(c.n_exp);
        s.tc_max_blocks = chonk_moe_tc_max_blocks(P, c.n_exp);
        s.tc_blocks.alloc(s.tc_max_blocks);
        s.d_pos.alloc(1);
        // Decode activation quantization buffers (no HAS_MIN formats in NemoChonk -> s = nullptr!)
        s.actq.alloc((size_t) kMaxGemvRows * maxk);
        s.actd.alloc((size_t) kMaxGemvRows * maxk / 32);
        s.acth.alloc((size_t) kMaxGemvRows * maxk);
        s.act.q = s.actq; s.act.d = s.actd; s.act.s = nullptr; s.act.h = s.acth;
        s.act_scq.alloc((size_t) kMaxGemvRows * E);
        s.act_scd.alloc((size_t) kMaxGemvRows * E / 32);
        s.act_sch.alloc((size_t) kMaxGemvRows * E);
        s.act_sc.q = s.act_scq; s.act_sc.d = s.act_scd; s.act_sc.s = nullptr; s.act_sc.h = s.act_sch;
        s.gemm.init(s.st, (size_t) std::max<int64_t>({(int64_t) NZ * E, (int64_t) c.F_dense * E, (int64_t) qkv_w * E}),
                    (size_t) W * maxk);
        if (i == n - 1) {
            s.logits.alloc((size_t) kChonkWin * c.n_vocab);
            s.res_out.alloc((size_t) kChonkWin * c.E);
            s.argmax_dev.alloc(kChonkWin);
        }
    }
    for (int i = 0; i + 1 < n; ++i) {   // bidirectional P2P access between adjacent stages
        int ok = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&ok, stages_[i + 1]->dev, stages_[i]->dev));
        if (ok) {
            DeviceScope ds(stages_[i + 1]->dev);
            const cudaError_t e = cudaDeviceEnablePeerAccess(stages_[i]->dev, 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else CUDA_CHECK(e);
        }
        ok = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&ok, stages_[i]->dev, stages_[i + 1]->dev));
        if (ok) {
            DeviceScope ds(stages_[i]->dev);
            const cudaError_t e = cudaDeviceEnablePeerAccess(stages_[i + 1]->dev, 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else CUDA_CHECK(e);
        }
    }
    CUDA_CHECK(cudaSetDevice(stages_[0]->dev));
    for (int b = 0; b < 2; ++b)
        CUDA_CHECK(cudaHostAlloc((void **) &h_tok_[b], (size_t) (W + 1) * 4, cudaHostAllocPortable));
    if (want_mtp) {
        Stage & last = *stages_.back();
        DeviceScope ds(last.dev);
        int p2p_ok = (stages_.size() == 1) ? 1 : 0;
        if (stages_.size() > 1) CUDA_CHECK(cudaDeviceCanAccessPeer(&p2p_ok, last.dev, stages_[0]->dev));
        mtp_.load(gguf_, cfg_, stages_[0]->W.tok_embd, last.W.output, opt.max_ctx, last.st, opt.verbose,
                  opt.draft_vocab, p2p_ok != 0);
        kv_bytes_ += mtp_.kv_bytes();
        mtp_pending_R_.alloc(cfg_.E);
    }
    if (!opt.mmproj.empty()) {
        Stage & s0 = *stages_[0];
        DeviceScope ds(s0.dev);
        images_ = std::make_unique<ImageStore>();
        images_->cache_limit = (size_t) (opt.vision_cache_gib * 1073741824.0);
        images_->open(opt.mmproj, s0.dev, nullptr, opt.verbose);
        VisionEncoder & enc = images_->encoder();
        if (images_->cfg().kind != Projector::Nemochonk || images_->cfg().out_dim != c.E)
            throw std::runtime_error("vision: " + opt.mmproj + " is not Mistral 5 Nano's encoder (nemochonk, out " +
                                     std::to_string(c.E) + ")");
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
        fprintf(stderr, "bnk: nemochonk: context %d (K/V %.2f GiB), prompt chunks of %d, graphs %s\n", opt.max_ctx,
                kv_bytes_ / double(1 << 30), chunk_, graphs_on_ ? "on" : "off");
    }
}

// ------------------------------------------------------------------------------------------------ state
void ChonkEngine::reset() {
    if (mtp_.loaded()) mtp_.reset();
    mtp_pending_cell_ = -1;
    history_.clear();
    pending_T_ = 0;
    for (auto & k : ckpts_) { k.pos = -1; k.mtp_cell = -1; }
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        for (auto & b : sp->conv) if (b.p) CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.n * 4, sp->st));
        for (auto & b : sp->ssm) if (b.p) CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.n * 4, sp->st));
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
}

void ChonkEngine::set_mtp_pending(const float * R_row_dev, int cell) {
    if (!mtp_.loaded() || !R_row_dev) return;
    Stage & last = *stages_.back();
    DeviceScope ds(last.dev);
    CUDA_CHECK(cudaMemcpyAsync(mtp_pending_R_.p, R_row_dev, (size_t) cfg_.E * 4, cudaMemcpyDeviceToDevice, last.st));
    mtp_pending_cell_ = cell;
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
    k.mtp_cell = mtp_pending_cell_;
    k.mtp_R.clear();
    if (mtp_.loaded() && mtp_pending_cell_ >= 0) {
        Stage & last = *stages_.back();
        DeviceScope ds(last.dev);
        k.mtp_R.resize(cfg_.E);
        CUDA_CHECK(cudaMemcpyAsync(k.mtp_R.data(), mtp_pending_R_.p, (size_t) cfg_.E * 4, cudaMemcpyDeviceToHost, last.st));
        CUDA_CHECK(cudaStreamSynchronize(last.st));
    }
    k.age = ++ckpt_age_;
}

int ChonkEngine::rollback(int max_pos) {
    int best = -1;
    for (int i = 0; i < (int) ckpts_.size(); ++i) {
        const auto & k = ckpts_[i];
        if (k.pos >= 0 && k.pos <= max_pos && k.pos <= pos() && (best < 0 || k.pos > ckpts_[best].pos)) best = i;
    }
    if (best < 0) return -1;
    if (mtp_.loaded()) mtp_.sync_async();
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
    mtp_pending_cell_ = k.mtp_cell;
    if (mtp_.loaded() && k.mtp_cell >= 0 && (int) k.mtp_R.size() == cfg_.E) {
        Stage & last = *stages_.back();
        DeviceScope ds(last.dev);
        CUDA_CHECK(cudaMemcpyAsync(mtp_pending_R_.p, k.mtp_R.data(), (size_t) cfg_.E * 4, cudaMemcpyHostToDevice, last.st));
        CUDA_CHECK(cudaStreamSynchronize(last.st));
    }
    ckpts_[best].age = ++ckpt_age_;
    for (auto & c : ckpts_)
        if (c.pos > p) { c.pos = -1; c.mtp_cell = -1; }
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
void ChonkEngine::mm_q(Stage & s, const QMat & W, const ActQ8 & aq, int T, float * y, int64_t ldy, GemvSplit sp) {
    if (T <= 0) return;
    gemv(W, &aq, nullptr, 0, T, y, ldy, false, s.st, sp);
}

void ChonkEngine::mm_f32(Stage & s, const QMat & W, const float * x, int64_t ldx, int T, float * y, int64_t ldy) {
    if (T <= 0) return;
    if (T <= kMaxGemvRows) {
        gemv(W, nullptr, x, ldx, T, y, ldy, false, s.st);
    } else {
        const float one = 1.f, zero = 0.f;
        if (cublasSgemm(s.gemm.handle(), CUBLAS_OP_T, CUBLAS_OP_N, (int) W.rows, T, (int) W.cols, &one, (const float *) W.data,
                        (int) W.cols, x, (int) ldx, &zero, y, (int) ldy) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("nemochonk: cublasSgemm failed");
    }
}

void ChonkEngine::flush_write(Stage & s, int T) {
    if (!s.pend_wr) return;
    chonk_wide(s.S_cur, T, cfg_.E, s.pend_wr, s.pend_u, s.pend_u2, WideRd{}, nullptr, nullptr, nullptr, nullptr, nullptr,
               cfg_.eps, s.st);
    s.pend_wr = nullptr;
}

// One block over T rows at positions pos0..: fused wide read (+ previous block's write + ActQ8/fp16 output),
// the mixer (GDP or sparse MQA), fused FFN read, and dense / latent-shortcut MoE FFN.
void ChonkEngine::block(Stage & s, int bi, int T, int pos0, bool commit_all, bool graph_mode, bool dsa_active) {
    const ChonkConfig & c = cfg_;
    const ChonkBlock & B = s.W.blocks[bi - s.W.b0];
    const int lb = bi - s.W.b0, E = c.E;
    const bool dec = T <= kMaxGemvRows;
    cudaStream_t st = s.st;

    // 1. Block-start wide read: produces s.h (+ quantized s.act in decode, or fp16 gemm.xbuf() in prefill),
    //    and for MoE blocks also s.sc (+ quantized s.act_sc in decode, or fp16 s.xh_sc in prefill).
    if (B.ffn == 'E') {
        chonk_wide(s.S_cur, T, E, s.pend_wr, s.pend_u, s.pend_u2,
                   B.attn_rd, B.attn_norm, s.h,
                   &B.sc_rd, B.sc_norm, s.sc, c.eps, st,
                   dec ? &s.act : nullptr, dec ? &s.act_sc : nullptr,
                   dec ? nullptr : s.gemm.xbuf(), dec ? nullptr : s.xh_sc.p);
    } else {
        chonk_wide(s.S_cur, T, E, s.pend_wr, s.pend_u, s.pend_u2,
                   B.attn_rd, B.attn_norm, s.h,
                   nullptr, nullptr, nullptr, c.eps, st,
                   dec ? &s.act : nullptr, nullptr,
                   dec ? nullptr : s.gemm.xbuf(), nullptr);
    }
    s.pend_wr = nullptr;

    // 2. Mixer -> s.u
    if (B.mixer == 'M') {
        const int H = c.gdp_h, K = c.gdp_k, V = c.gdp_v, NH = c.gdp_nh, C = c.gdp_conv_ch(), OD = c.gdp_od();
        const int NZ = C + OD;
        if (dec) mm_q(s, B.qkvz, s.act, T, s.proj, NZ);
        else s.gemm.run_h(B.qkvz, s.gemm.xbuf(), E, T, s.proj, NZ);
        mm_f32(s, B.db, s.h, E, T, s.dbb, H * (1 + NH));
        chonk_conv_silu_l2norm(s.proj, NZ, s.conv[lb], commit_all ? nullptr : s.conv_win[lb].p, commit_all,
                               B.conv_w, s.cy, T, C, H + H * NH, K, 1e-6f, st);
        chonk_gdp_rec_fused(s.cy, C, s.dbb, H * (1 + NH), B.a_log, B.dt_bias, s.ssm[lb],
                            (commit_all || T <= 1) ? nullptr : s.ssm_hist[lb].p, s.o, T, H, K, V, NH, st,
                            (!dec && commit_all) ? (float *) s.tc_hh.p : nullptr);
        chonk_gated_norm(s.o, s.proj.p + C, NZ, B.o_norm, nullptr, T, H, V, c.eps, st,
                         dec ? &s.act : nullptr, dec ? nullptr : s.gemm.xbuf());
        if (dec) mm_q(s, B.gdp_out, s.act, T, s.u, E);
        else s.gemm.run_h(B.gdp_out, s.gemm.xbuf(), OD, T, s.u, E);
    } else {
        const int QD = c.q_dim(), D = c.head_dim, IH = c.idx_heads, ID = c.idx_dim;
        const bool has_idx = B.idx_wq.valid();
        const int tail_w = 2 * D + (has_idx ? ID : 0);
        const int W_all = QD + tail_w;
        if (dec) {
            GemvSplit sp;
            sp.r1 = QD;
            sp.y2 = s.proj.p;
            sp.ldy2 = tail_w;
            mm_q(s, B.qkv, s.act, T, s.q, QD, sp);
            chonk_mqa_kv_ik_store(s.proj.p, tail_w, s.kc[lb], s.vc[lb], has_idx ? s.ikc[lb].p : nullptr,
                                  B.idx_k_norm, B.idx_k_norm_b, c.idx_eps, s.d_pos, pos0, T, D, ID, st);
        } else {
            s.gemm.run_h(B.qkv, s.gemm.xbuf(), E, T, s.proj, W_all);
            chonk_mqa_kv_ik_store(s.proj.p + QD, W_all, s.kc[lb], s.vc[lb], has_idx ? s.ikc[lb].p : nullptr,
                                  B.idx_k_norm, B.idx_k_norm_b, c.idx_eps, s.d_pos, pos0, T, D, ID, st);
        }
        const float scale = 1.f / std::sqrt((float) D);
        bool ao_quantized = false;
        if (has_idx && dsa_active) {
            const int K = c.idx_topk;
            const float wscale = 1.f / std::sqrt((float) ID * IH);
            chonk_layernorm(s.h, E, B.idx_q_norm, B.idx_q_norm_b, nullptr, E, T, E, c.idx_eps, st,
                            dec ? &s.act : nullptr, dec ? nullptr : s.gemm.xbuf());
            if (dec) mm_q(s, B.idx_wq, s.act, T, s.iq, IH * ID);
            else s.gemm.run_h(B.idx_wq, s.gemm.xbuf(), E, T, s.iq, IH * ID);
            mm_f32(s, B.idx_wts, s.h, E, T, s.iw, IH);
            if (dec) {
                chonk_dsa_select(s.iq, s.iw, wscale, s.ikc[lb], T, IH, ID, pos0, K, s.iscore, opt_.max_ctx,
                                 s.isel, s.icnt, st, graph_mode ? s.d_pos.p : nullptr, opt_.max_ctx);
                chonk_sparse_attn(s.q, s.kc[lb], s.vc[lb], s.isel, s.icnt, K, T, c.n_head, D, scale, nullptr,
                                  s.sp_scratch, kDsaSplits, st, QD, &s.act);
                ao_quantized = true;
            } else {
                for (int r0 = 0; r0 < T; r0 += kDsaRows) {
                    const int n = std::min(kDsaRows, T - r0);
                    chonk_dsa_select_tc(s.gemm, s.iq.p + (size_t) r0 * IH * ID, s.iw.p + (size_t) r0 * IH, wscale,
                                        s.ikc[lb], n, IH, ID, pos0 + r0, K, s.iscore, opt_.max_ctx, s.gemm.xbuf(),
                                        s.hbuf.p, (int) s.hbuf.n, s.isel.p + (size_t) r0 * K, s.icnt.p + r0, st);
                }
                chonk_sparse_attn(s.proj, s.kc[lb], s.vc[lb], s.isel, s.icnt, K, T, c.n_head, D, scale, s.ao,
                                  s.sp_scratch, 1, st, W_all, nullptr);
            }
        } else {
            if (!dec) {
                CUDA_CHECK(cudaMemcpy2DAsync(s.q.p, (size_t) QD * 4, s.proj.p, (size_t) W_all * 4, (size_t) QD * 4, T,
                                             cudaMemcpyDeviceToDevice, st));
            }
            const bool ok = dec
                                ? attention_decode_tc(s.q, s.kc[lb], s.vc[lb], nullptr, s.ao, T, c.n_head, 1, D, s.d_pos, scale,
                                                      s.attn_scratch, st)
                                : attention_prefill_tc(s.q, s.kc[lb], s.vc[lb], nullptr, s.ao, T, c.n_head, 1, D, pos0, scale, st);
            if (!ok) throw std::runtime_error("nemochonk: attention kernel unsupported");
        }
        if (dec) {
            if (!ao_quantized) quantize_act(s.ao, QD, T, QD, s.act, st);
            mm_q(s, B.attn_out, s.act, T, s.u, E);
        } else {
            s.gemm.run(B.attn_out, s.ao, QD, T, s.u, E);
        }
    }

    if (!B.ffn) {
        s.pend_wr = &B.attn_wr;
        s.pend_u = s.u;
        s.pend_u2 = nullptr;
        return;
    }

    // 3. FFN wide read (applies mixer write + writes quantized s.act in decode or fp16 gemm.xbuf() in prefill; no fp32 s.g!)
    chonk_wide(s.S_cur, T, E, &B.attn_wr, s.u, nullptr, B.ffn_rd, B.ffn_norm, nullptr,
               nullptr, nullptr, nullptr, c.eps, st,
               dec ? &s.act : nullptr, nullptr, dec ? nullptr : s.gemm.xbuf(), nullptr);

    if (B.ffn == '-') {
        if (dec) {
            mm_q(s, B.up, s.act, T, s.hbuf, c.F_dense);
            chonk_relu2c_out(s.hbuf, c.F_dense, T, c.F_dense, c.clamp, &s.act, nullptr, st);
            mm_q(s, B.down, s.act, T, s.u2, E);
        } else {
            s.gemm.run_h(B.up, s.gemm.xbuf(), E, T, s.hbuf, c.F_dense);
            chonk_relu2c_out(s.hbuf, c.F_dense, T, c.F_dense, c.clamp, nullptr, s.gemm.xbuf(), st);
            s.gemm.run_h(B.down, s.gemm.xbuf(), c.F_dense, T, s.u2, E);
        }
        s.pend_wr = &B.ffn_wr;
        s.pend_u = s.u2;
        s.pend_u2 = nullptr;
        return;
    }

    // 4. MoE FFN: in decode overlap shared expert (s.sb, uses s.act -> s.u2) with routed MoE (s.st, uses s.sc /
    //    s.act_sc -> s.u) to hide k_route_plan_quant, k_moe_sum_rmsnorm_quant, router, and tail-wave bubbles!
    static const bool moe_side = env_int("BNK_CHONK_MOE_SIDE", 1) != 0;
    if (dec) {
        cudaStream_t sh_st = moe_side ? s.sb : st;
        if (moe_side) {
            CUDA_CHECK(cudaEventRecord(s.ev_fork, st));
            CUDA_CHECK(cudaStreamWaitEvent(s.sb, s.ev_fork, 0));
        }
        // Shared expert on sh_st (reads/overwrites s.act -> s.hbuf -> s.u2)
        gemv(B.sh_up, &s.act, nullptr, 0, T, s.hbuf, c.F_shared, false, sh_st);
        chonk_relu2c_out(s.hbuf, c.F_shared, T, c.F_shared, c.clamp, &s.act, nullptr, sh_st);
        gemv(B.sh_down, &s.act, nullptr, 0, T, s.u2, E, false, sh_st);

        // Routed experts on st (reads s.sc / s.act_sc, writes s.act_sc -> s.u; zero conflict with sh_st!)
        mm_f32(s, B.router, s.sc, E, T, s.rlog, c.n_exp);
        mm_q(s, B.lat_down, s.act_sc, T, s.lat, c.L);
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
        a.up_layout = B.exp_up.layout;
        a.down = (const uint8_t *) B.exp_down.data;
        a.down_rb = B.exp_down.row_bytes;
        a.down_layout = B.exp_down.layout;
        for (int i = 0; i < 5; ++i) { a.up_off[i] = B.exp_up.r_off[i]; a.down_off[i] = B.exp_down.r_off[i]; }
        a.lat_norm = B.lat_norm;
        a.eps = c.eps;
        a.out_aq = &s.act_sc;
        a.out_h = nullptr;
        a.ids = s.mids;
        a.w = s.mw;
        a.plan = s.mplan;
        a.q = s.mq;
        a.qd = s.mqd;
        a.y = s.my;
        a.out = nullptr;
        chonk_moe(a, st);
        mm_q(s, B.lat_up, s.act_sc, T, s.u, E);

        if (moe_side) {
            CUDA_CHECK(cudaEventRecord(s.ev_join, s.sb));
            CUDA_CHECK(cudaStreamWaitEvent(st, s.ev_join, 0));
        }
    } else {
        s.gemm.run_h(B.sh_up, s.gemm.xbuf(), E, T, s.hbuf, c.F_shared);
        chonk_relu2c_out(s.hbuf, c.F_shared, T, c.F_shared, c.clamp, nullptr, s.gemm.xbuf(), st);
        s.gemm.run_h(B.sh_down, s.gemm.xbuf(), c.F_shared, T, s.u2, E);

        mm_f32(s, B.router, s.sc, E, T, s.rlog, c.n_exp);
        s.gemm.run_h(B.lat_down, s.xh_sc, E, T, s.lat, c.L);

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
        a.up_layout = B.exp_up.layout;
        a.down = (const uint8_t *) B.exp_down.data;
        a.down_rb = B.exp_down.row_bytes;
        a.down_layout = B.exp_down.layout;
        for (int i = 0; i < 5; ++i) { a.up_off[i] = B.exp_up.r_off[i]; a.down_off[i] = B.exp_down.r_off[i]; }
        a.lat_norm = B.lat_norm;
        a.eps = c.eps;
        a.out_aq = nullptr;
        a.out_h = s.gemm.xbuf();
        a.ids = s.mids;
        a.w = s.mw;
        a.plan = s.mplan;
        a.q = s.mq;
        a.qd = s.mqd;
        a.y = s.my;
        a.out = nullptr;
        a.xh = s.tc_xh;
        a.hh = s.tc_hh;
        a.dh = s.tc_dh;
        a.perm = s.mperm;
        a.inv = s.minv;
        a.items_up = s.tc_items_up;
        a.items_dn = s.tc_items_dn;
        a.blocks = s.tc_blocks;
        a.max_blocks = s.tc_max_blocks;
        chonk_moe(a, st);

        s.gemm.run_h(B.lat_up, s.gemm.xbuf(), c.L, T, s.u, E);
    }

    s.pend_wr = &B.ffn_wr;
    s.pend_u = s.u;
    s.pend_u2 = s.u2;
}

// the last stage: the final read (with the last block's write) and the head's rows
void ChonkEngine::head(Stage & s, int T, int pos0, bool save_prefill_res) {
    const ChonkConfig & c = cfg_;
    const int E = c.E, V = c.n_vocab;
    const bool dec = T <= kChonkWin;
    if (dec) {
        float * out_norm = (mtp_.loaded() && !mtp_.raw_mix_input()) ? s.res_out.p : nullptr;
        float * out_raw = (mtp_.loaded() && mtp_.raw_mix_input()) ? s.res_out.p : nullptr;
        chonk_wide(s.S_cur, T, E, s.pend_wr, s.pend_u, s.pend_u2, s.W.out_rd, s.W.output_norm, out_norm,
                   nullptr, nullptr, out_raw, c.eps, s.st, &s.act);
        s.pend_wr = nullptr;
        mm_q(s, s.W.output, s.act, T, s.logits, V);
        logits_rows_ = T;
        if (logits_hook) {
            CUDA_CHECK(cudaStreamSynchronize(s.st));
            logits_hook(pos0, T, s.logits);
        }
    } else if (logits_hook) {
        float * out_raw = (save_prefill_res && mtp_.loaded() && mtp_.raw_mix_input()) ? s.sc.p : nullptr;
        chonk_wide(s.S_cur, T, E, s.pend_wr, s.pend_u, s.pend_u2, s.W.out_rd, s.W.output_norm, s.x,
                   nullptr, nullptr, out_raw, c.eps, s.st);
        s.pend_wr = nullptr;
        for (int r0 = 0; r0 < T; r0 += kChonkWin) {
            const int n = std::min(kChonkWin, T - r0);
            s.act.h = n >= 4 ? s.acth.p : nullptr;
            quantize_act(s.x.p + (size_t) r0 * E, E, n, E, s.act, s.st);
            mm_q(s, s.W.output, s.act, n, s.logits, V);
            CUDA_CHECK(cudaStreamSynchronize(s.st));
            logits_hook(pos0 + r0, n, s.logits);
        }
        logits_rows_ = std::min(kChonkWin, T - (T - 1) / kChonkWin * kChonkWin);
    } else {
        // Prompt chunk: only the last row (T - 1) needs the head!
        float * out_raw = (save_prefill_res && mtp_.loaded() && mtp_.raw_mix_input()) ? s.sc.p : nullptr;
        chonk_wide(s.S_cur, T, E, s.pend_wr, s.pend_u, s.pend_u2, s.W.out_rd, s.W.output_norm, s.x,
                   nullptr, nullptr, out_raw, c.eps, s.st);
        s.pend_wr = nullptr;
        s.act.h = nullptr;
        quantize_act(s.x.p + (size_t) (T - 1) * E, E, 1, E, s.act, s.st);
        mm_q(s, s.W.output, s.act, 1, s.logits, V);
        logits_rows_ = 1;
    }
}

void ChonkEngine::enqueue_stage(size_t si, int T, int pos0, int buf, bool with_head, bool commit_all, bool imgs,
                                bool graph_mode, bool dsa_active, bool feed_mtp) {
    const ChonkConfig & c = cfg_;
    Stage & s = *stages_[si];
    DeviceScope ds(s.dev);
    s.S_cur = s.S_buf[buf].p;
    if (T <= kMaxGemvRows) {
        s.act.h = T >= 4 ? s.acth.p : nullptr;
        s.act_sc.h = T >= 4 ? s.act_sch.p : nullptr;
    }
    if (si == 0) {
        CUDA_CHECK(cudaMemcpyAsync(s.d_pos.p, h_tok_[buf] + chunk_, 4, cudaMemcpyHostToDevice, s.st));
        CUDA_CHECK(cudaMemcpyAsync(s.tok.p, h_tok_[buf], (size_t) T * 4, cudaMemcpyHostToDevice, s.st));
        dequant_gather(s.W.tok_embd, s.tok, T, s.x, s.st);
        if (imgs) images_->put_rows(seq_, pos0, T, s.x, s.st);
        chonk_wide_init(s.x, s.S_cur, T, c.E, s.st);
    } else {
        Stage & p = *stages_[si - 1];
        // Wait for previous stage BEFORE any work on s.st (required so s.st joins stage 0's CUDA graph capture!)
        CUDA_CHECK(cudaStreamWaitEvent(s.st, p.done[buf], 0));
        if (!graph_mode) {
            CUDA_CHECK(cudaMemcpyAsync(s.d_pos.p, h_tok_[buf] + chunk_, 4, cudaMemcpyHostToDevice, s.st));
            CUDA_CHECK(cudaMemcpyAsync(s.S_cur, p.S_buf[buf].p, (size_t) T * kChonkStreams * c.E * 4,
                                       cudaMemcpyDeviceToDevice, s.st));
            CUDA_CHECK(cudaEventRecord(s.copied[buf], s.st));
        }
    }
    for (int b = s.W.b0; b < s.W.b1; ++b) {
        block(s, b, T, pos0, commit_all, graph_mode, dsa_active);
        if (dump_streams) {
            flush_write(s, T);
            std::vector<float> h((size_t) T * kChonkStreams * c.E);
            CUDA_CHECK(cudaMemcpyAsync(h.data(), s.S_cur, h.size() * 4, cudaMemcpyDeviceToHost, s.st));
            CUDA_CHECK(cudaStreamSynchronize(s.st));
            streams_dump.push_back(std::move(h));
        }
    }
    if (si + 1 < stages_.size()) {
        flush_write(s, T);
        if (graph_mode) {
            // Push S_cur and d_pos to next stage over P2P (faster than pull AND valid inside CUDA graph capture!)
            Stage & nx = *stages_[si + 1];
            CUDA_CHECK(cudaMemcpyAsync(nx.S_buf[buf].p, s.S_cur, (size_t) T * kChonkStreams * c.E * 4,
                                       cudaMemcpyDeviceToDevice, s.st));
            CUDA_CHECK(cudaMemcpyAsync(nx.d_pos.p, s.d_pos.p, 4, cudaMemcpyDeviceToDevice, s.st));
        }
        CUDA_CHECK(cudaEventRecord(s.done[buf], s.st));
    } else if (with_head && has_head_) {
        head(s, T, pos0, feed_mtp);
    } else if (feed_mtp && mtp_.loaded()) {
        if (mtp_.raw_mix_input())
            chonk_wide(s.S_cur, T, c.E, s.pend_wr, s.pend_u, s.pend_u2, s.W.out_rd, nullptr, nullptr,
                       nullptr, nullptr, s.sc, c.eps, s.st);
        else
            chonk_wide(s.S_cur, T, c.E, s.pend_wr, s.pend_u, s.pend_u2, s.W.out_rd, s.W.output_norm, s.sc,
                       nullptr, nullptr, nullptr, c.eps, s.st);
        s.pend_wr = nullptr;
    } else {
        flush_write(s, T);
    }
    if (si + 1 == stages_.size() && feed_mtp && mtp_.loaded()) {
        const float * R_rows = (with_head && T <= kChonkWin)
                                   ? s.res_out.p
                                   : ((with_head && !mtp_.raw_mix_input()) ? s.x.p : s.sc.p);
        const float * prev_R = (mtp_pending_cell_ >= 0 && mtp_pending_cell_ == pos0 - 1) ? mtp_pending_R_.p : nullptr;
        ChonkMtp::PrefillScratch psc{s.tok.p, s.h.p, s.u.p, s.proj.p};
        mtp_.feed_prefill(prev_R, R_rows, h_tok_[buf], T, pos0, s.gemm, psc, s.st);
        CUDA_CHECK(cudaMemcpyAsync(mtp_pending_R_.p, R_rows + (size_t) (T - 1) * c.E, (size_t) c.E * 4,
                                   cudaMemcpyDeviceToDevice, s.st));
        mtp_pending_cell_ = pos0 + T - 1;
    }
}

void ChonkEngine::run(const int32_t * tokens, int T, bool with_head, bool commit_all, bool feed_mtp) {
    if (mtp_.loaded()) mtp_.sync_async();
    const ChonkConfig & c = cfg_;
    const int pos0 = pos();
    if (T < 1 || T > chunk_) throw std::runtime_error("nemochonk: window out of range");
    if (pos0 + T > opt_.max_ctx) throw std::runtime_error("nemochonk: context full");
    bool imgs = false;
    for (int t = 0; t < T; ++t) {
        imgs |= is_image_id(tokens[t]);
        h_tok_[0][t] = is_image_id(tokens[t]) ? 0 : tokens[t];
    }
    if (imgs) {
        if (!images()) throw std::runtime_error("nemochonk: an image in the prompt, but no vision encoder (mmproj)");
        seq_.assign(history_.begin(), history_.end());
        seq_.insert(seq_.end(), tokens, tokens + T);
    }
    h_tok_[0][chunk_] = pos0;
    const bool dsa_active = pos0 + T > c.idx_topk;
    const bool use_graph = graphs_on_ && T <= kChonkWin && with_head && !imgs && !dump_streams && !logits_hook && !feed_mtp;
    const double t0 = now_ms();
    if (use_graph) {
        cudaGraphExec_t & g = graphs_[T][dsa_active ? 1 : 0][commit_all ? 1 : 0];
        Stage & s0 = *stages_[0];
        DeviceScope ds0(s0.dev);
        if (!g) {
            cudaGraph_t gr;
            CUDA_CHECK(cudaStreamBeginCapture(s0.st, cudaStreamCaptureModeThreadLocal));
            for (size_t si = 0; si < stages_.size(); ++si)
                enqueue_stage(si, T, pos0, 0, true, commit_all, false, true, dsa_active, false);
            if (stages_.size() > 1) {
                Stage & last = *stages_.back();
                {
                    DeviceScope dsl(last.dev);
                    CUDA_CHECK(cudaEventRecord(last.done[0], last.st));
                }
                CUDA_CHECK(cudaStreamWaitEvent(s0.st, last.done[0], 0));
            }
            CUDA_CHECK(cudaStreamEndCapture(s0.st, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&g, gr, 0));
            cudaGraphDestroy(gr);
            ++graph_captures_;
        }
        CUDA_CHECK(cudaGraphLaunch(g, s0.st));
        CUDA_CHECK(cudaStreamSynchronize(s0.st));
        logits_rows_ = has_head_ ? T : 0;
    } else {
        for (size_t si = 0; si < stages_.size(); ++si)
            enqueue_stage(si, T, pos0, 0, with_head, commit_all, imgs, false, dsa_active, feed_mtp);
        Stage & last = *stages_.back();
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
    if (tokens.empty()) return;
    if (images()) {
        DeviceScope d0(stages_[0]->dev);
        images_->encode_all(tokens.data(), (int) tokens.size());
    }
    const double t0 = now_ms();
    if (dump_streams) streams_dump.clear();

    const size_t total = tokens.size();
    static const bool pipe_on = env_int("BNK_CHONK_PIPE", 1) != 0;
    static const int pipe_min = env_int("BNK_CHONK_PIPE_MIN", 1024);

    // 2-stage asynchronous pipelined prefill: GPU 0 runs chunk c+1 while GPU 1 runs chunk c via double-buffered P2P!
    if (pipe_on && stages_.size() == 2 && !dump_streams && !logits_hook && total >= (size_t) std::max(pipe_min, 2 * kChonkWin + 2)) {
        // Choose chunk size so even moderate prompts (e.g. 2K-4K) split across both GPUs, while long prompts use chunk_ (2048)
        int cs = chunk_;
        if ((int) total < 2 * chunk_) {
            const int parts = std::max(2, (int) total / std::max(pipe_min, 256));
            cs = std::min(chunk_, std::max(kChonkWin + 1, ((int) total + parts - 1) / parts));
        }
        Stage & s0 = *stages_[0], & s1 = *stages_[1];
        const int base_pos = pos();
        if (base_pos + (int) total > opt_.max_ctx) throw std::runtime_error("nemochonk: context full");
        // Check if any images exist in the whole prompt once (images_->put_rows needs seq_ up to pos0 + n)
        const bool any_imgs = std::any_of(tokens.begin(), tokens.end(), is_image_id);
        if (any_imgs) {
            if (!images()) throw std::runtime_error("nemochonk: an image in the prompt, but no vision encoder (mmproj)");
            seq_.assign(history_.begin(), history_.end());
            seq_.insert(seq_.end(), tokens.begin(), tokens.end());
        }
        int c_idx = 0;
        size_t slot_end[2] = {0, 0};
        // Ramp-up schedule: put a small first chunk (~512-1024) first so GPU 1 wakes up in ~100 ms instead of ~330 ms,
        // without creating an extra tiny tail chunk (reuse the remainder when it is already 256..1024 tokens!).
        int first_cs = cs;
        if (total >= (size_t) (2 * cs) && cs >= 1024) {
            const int rem = (int) (total % (size_t) cs);
            if (rem >= 256 && rem <= 1024) first_cs = rem;
            else if (rem > 1024) first_cs = 512;
            else first_cs = 512;
        }
        for (size_t i = 0; i < total; ++c_idx) {
            int cur_cs = (c_idx == 0) ? first_cs : cs;
            // Avoid leaving a tiny tail < 256 tokens after the next chunk: split evenly across the last two chunks.
            const size_t left = total - i;
            if (c_idx > 0 && left > (size_t) cs && left - (size_t) cs < 256) cur_cs = (int) ((left + 1) / 2);
            const int n = (int) std::min<size_t>(cur_cs, left);
            const bool last_chunk = (i + n >= total);
            const int pos0 = base_pos + (int) i;
            const int buf = c_idx & 1;
            const bool dsa_active = pos0 + n > cfg_.idx_topk;
            if (c_idx >= 2) {
                // Ensure previous chunk using `buf` has completed on stage 1 before reusing h_tok_[buf] and S_buf[buf]
                DeviceScope ds1(s1.dev);
                CUDA_CHECK(cudaEventSynchronize(s1.chunk_done[buf]));
                if (on_prefill_progress) on_prefill_progress(slot_end[buf], total);
            }
            bool chunk_imgs = false;
            for (int t = 0; t < n; ++t) {
                const int32_t tk = tokens[i + t];
                chunk_imgs |= is_image_id(tk);
                h_tok_[buf][t] = is_image_id(tk) ? 0 : tk;
            }
            h_tok_[buf][chunk_] = pos0;
            if (c_idx >= 2) {
                DeviceScope ds0(s0.dev);
                CUDA_CHECK(cudaStreamWaitEvent(s0.st, s1.copied[buf], 0));
            }
            // Enqueue stage 0, then stage 1 asynchronously (GPU 0 immediately moves to next chunk on next iteration!)
            enqueue_stage(0, n, pos0, buf, false, true, chunk_imgs, false, dsa_active, false);
            enqueue_stage(1, n, pos0, buf, last_chunk, true, false, false, dsa_active, mtp_.loaded());
            {
                DeviceScope ds1(s1.dev);
                CUDA_CHECK(cudaEventRecord(s1.chunk_done[buf], s1.st));
            }
            slot_end[buf] = i + n;
            i += n;
        }
        {
            DeviceScope ds1(s1.dev);
            CUDA_CHECK(cudaStreamSynchronize(s1.st));
        }
        if (on_prefill_progress) on_prefill_progress(total, total);
        const double dt = now_ms() - t0;
        stages_[0]->prompt_ms += dt;
        stages_[0]->prompt_tokens += (int64_t) total;
        last_T = logits_rows_;
        history_.insert(history_.end(), tokens.begin(), tokens.end());
        times.total_ms += dt;
        return;
    }

    // Fallback: single-stage / dump_streams / logits_hook / short prompt
    for (size_t i = 0; i < total; i += chunk_) {
        const int n = (int) std::min<size_t>(chunk_, total - i);
        const bool need_head = (i + n >= total) || (bool) logits_hook;
        run(tokens.data() + i, n, need_head, true, mtp_.loaded());
        if (on_prefill_progress) on_prefill_progress(i + n, total);
    }
    times.total_ms += now_ms() - t0;
}

void ChonkEngine::forward(const int32_t * tokens, int T, bool commit_all) {
    if (pending_T_) throw std::runtime_error("nemochonk: forward with a verify window pending");
    if (T > kChonkWin) throw std::runtime_error("nemochonk: windows of at most 16 rows");
    const double t0 = now_ms();
    if (dump_streams) streams_dump.clear();
    run(tokens, T, true, commit_all);
    if (!commit_all) pending_T_ = T;
    times.total_ms += now_ms() - t0;
    times.calls++;
}

void ChonkEngine::forward_batch(const std::vector<BatchWin> & wins) {
    if (wins.size() != 1 || wins[0].slot != 0) throw std::runtime_error("nemochonk: one conversation slot");
    forward(wins[0].tokens, wins[0].T, wins[0].commit_all);
}

// Zero-replay commit: advance all GDP conv states by `cnt` rows from win_in (1 launch/stage), and when cnt < T
// restore all GDP ssm states directly from snapshot `cnt - 1` (1 launch/stage). Zero forward replay!
void ChonkEngine::commit(int cnt) {
    if (pending_T_ == 0) throw std::runtime_error("commit: no verify window pending");
    if (cnt < 1 || cnt > pending_T_) throw std::runtime_error("commit: count out of range");
    const int T = pending_T_;
    pending_T_ = 0;
    const size_t ssm_elems = (size_t) cfg_.gdp_h * cfg_.gdp_k * cfg_.gdp_v;
    const int C = cfg_.gdp_conv_ch();
    for (size_t si = 0; si < stages_.size(); ++si) {
        Stage & sp = *stages_[si];
        if (sp.n_gdp <= 0) continue;
        DeviceScope ds(sp.dev);
        chonk_conv_advance_multi(sp.d_conv_win_ptrs.p, sp.d_conv_ptrs.p, sp.n_gdp, cnt, C, sp.st);
        if (cnt < T)
            chonk_ssm_restore_multi(sp.d_ssm_hist_ptrs.p, sp.d_ssm_ptrs.p, sp.n_gdp, cnt - 1, ssm_elems, sp.st);
        if (si > 0) {
            CUDA_CHECK(cudaEventRecord(sp.done[1], sp.st));
            DeviceScope ds0(stages_[0]->dev);
            CUDA_CHECK(cudaStreamWaitEvent(stages_[0]->st, sp.done[1], 0));
        }
    }
    history_.resize(history_.size() - (T - cnt));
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
