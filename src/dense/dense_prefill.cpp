// Batched prompt processing for the dense engine: fp16 tensor-core GEMMs (cuBLAS, weights dequantized on the
// fly) for every projection, the DeltaNet recurrence and the attention over whole chunks.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "dense/dense_attn.h"
#include "dense/dense_engine.h"
#include "dense/dense_ops.h"
#include "kernels/ops.h"
#include "kernels/qsa.h"

namespace bnk {

static const float * F(const QMat & m) { return (const float *) m.data; }

void DenseEngine::prefill_alloc(int N) {
    const Config & c = model_.lc;
    const int E = c.n_embd, C = c.conv_channels(), VI = c.ssm_vheads * c.ssm_state, FF = c.n_ff;
    auto & p = pf_;
    p.x.alloc((size_t) N * E); p.res.alloc((size_t) N * E); p.xn.alloc((size_t) N * E); p.out.alloc((size_t) N * E);
    p.conv.alloc((size_t) (N + c.ssm_conv - 1) * C); p.co.alloc((size_t) N * C); p.z.alloc((size_t) N * VI);
    p.g.alloc((size_t) N * c.ssm_vheads); p.b.alloc((size_t) N * c.ssm_vheads); p.o.alloc((size_t) N * VI);
    p.n.alloc((size_t) N * VI);
    p.qfull.alloc((size_t) N * c.n_head * c.head_dim * 2); p.k.alloc((size_t) N * c.n_head_kv * c.head_dim);
    p.v.alloc((size_t) N * c.n_head_kv * c.head_dim); p.q.alloc((size_t) N * c.n_head * c.head_dim);
    p.ao.alloc((size_t) N * c.n_head * c.head_dim);
    p.sg.alloc((size_t) N * FF); p.su.alloc((size_t) N * FF);
    p.tok.alloc(N);
    if (kv_bnkv()) {
        const size_t stoks = std::min<size_t>((size_t) opt_.max_ctx, (size_t) kQsaBnkvStageToks);
        p.bnkv_stage_k.alloc(stoks * c.n_head_kv * c.head_dim);
        p.bnkv_stage_v.alloc(stoks * c.n_head_kv * c.head_dim);
        p.bnkv_acc_ml.alloc((size_t) N * c.n_head * 2);
    }
    if (model_.lora_width) p.lt.alloc((size_t) N * model_.lora_width);
    // GEMM workspace: the largest matrix dequantized at once (gate / up / down: FF x E), and N x max K inputs
    size_t maxw = (size_t) FF * E;
    for (int il = l0_; il < l1_; ++il) {
        const DenseLayer & L = model_.layers[il];
        for (const QMat * m : {&L.wq, &L.wk, &L.wv, &L.wo, &L.wqkv, &L.wgate, &L.ssm_out, &L.gate, &L.up, &L.down})
            if (m->valid()) maxw = std::max(maxw, (size_t) m->rows * m->cols);
    }
    gemm_.init(st_, maxw, (size_t) N * std::max({(int64_t) E, (int64_t) VI, (int64_t) c.n_head * c.head_dim, (int64_t) FF}));
}

void DenseEngine::pf_gdn(int il, int N) {
    const Config & c = model_.lc;
    const DenseLayer & L = model_.layers[il];
    const int E = c.n_embd, C = c.conv_channels(), K = c.ssm_conv, S = c.ssm_state, nv = c.ssm_vheads;
    auto & p = pf_;
    CUDA_CHECK(cudaMemcpyAsync(p.conv.p, cur_->conv_buf[il].p, (size_t) (K - 1) * C * 4, cudaMemcpyDeviceToDevice, st_));
    f32_to_f16(p.xn, gemm_.xbuf(), (int64_t) N * E, st_);
    gemm_.run_h(L.wqkv, gemm_.xbuf(), E, N, p.conv.p + (size_t) (K - 1) * C, C);
    gemm_.run_h(L.wgate, gemm_.xbuf(), E, N, p.z, nv * S);
    gemm_.run_h(L.ssm_beta, gemm_.xbuf(), E, N, p.b, nv);
    gemm_.run_h(L.ssm_alpha, gemm_.xbuf(), E, N, p.g, nv);
    gdn_conv(p.conv, F(L.ssm_conv1d), p.co, N, C, K, st_);
    gdn_prep(p.co, N, C, c.ssm_groups, nv, S, p.g, p.b, F(L.ssm_dt), F(L.ssm_a), c.rms_eps, st_);
    gdn_recurrence(p.co, C, p.g, p.b, cur_->ssm_state[il], p.o, N, c.ssm_groups, nv, S, N, st_);
    gated_rmsnorm_silu(p.o, p.z, F(L.ssm_norm), p.n, N, nv, S, c.rms_eps, st_);
    gemm_.run(L.ssm_out, p.n, nv * S, N, p.out, E);
    CUDA_CHECK(cudaMemcpyAsync(cur_->conv_buf[il].p, p.conv.p + (size_t) N * C, (size_t) (K - 1) * C * 4,
                               cudaMemcpyDeviceToDevice, st_));
}

void DenseEngine::pf_attn(int il, int N) {
    const Config & c = model_.lc;
    const DenseLayer & L = model_.layers[il];
    const int E = c.n_embd, H = c.n_head, Hkv = c.n_head_kv, D = c.head_dim;
    auto & p = pf_;
    const int pos0 = pos() - N;
    f32_to_f16(p.xn, gemm_.xbuf(), (int64_t) N * E, st_);
    gemm_.run_h(L.wq, gemm_.xbuf(), E, N, p.qfull, H * D * 2);
    gemm_.run_h(L.wk, gemm_.xbuf(), E, N, p.k, Hkv * D);
    gemm_.run_h(L.wv, gemm_.xbuf(), E, N, p.v, Hkv * D);
    if (L.lora_qkv.valid()) pf_lora(L.lora_qkv, gemm_.xbuf(), nullptr, E, N, p.qfull, H * D * 2, p.k, Hkv * D, p.v, Hkv * D);
    const int n_tot = pos0 + N;
    const bool bnkv_single_stage = kv_bnkv() && n_tot <= kQsaBnkvStageToks;
    const bool bnkv_tiled_stage = kv_bnkv() && n_tot > kQsaBnkvStageToks;
    const half * kc_pf = bnkv_single_stage ? p.bnkv_stage_k.p : (kv_bnkv() ? cur_->bnkv[il].host_k : cur_->kc[il].p);
    const half * vc_pf = bnkv_single_stage ? p.bnkv_stage_v.p : (kv_bnkv() ? cur_->bnkv[il].host_v : cur_->vc[il].p);
    if (kv_bnkv()) {
        BnkvLayerBuf & lb = cur_->bnkv[il];
        attn_prep_bnkv(p.qfull, p.k, F(L.q_norm), F(L.k_norm), p.q, N, H, Hkv, D, c.n_rot, c.rope_base, &d_par_->pos0,
                       c.rms_eps, st_, mrope_of(cur_));
        if (lb.needs_dequant_prefill() && !lb.mu_frozen && pos0 == 0 && N >= kBnkvMeanWarmup) {
            bnkv_freeze_from_f32(p.q, p.k, p.v, lb, H, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, st_, 0, 0, 0, c.n_rot);
            lb.mu_frozen = true;
        }
        bnkv_store_kv(p.k, p.v, lb, N, Hkv, D, nullptr, pos0, st_);
        if (!lb.mu_frozen && pos0 + N >= kBnkvMeanWarmup) {
            bnkv_freeze_mean_and_repack(lb, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, pos0 + N, st_);
            lb.mu_frozen = true;
        }
        if (lb.zero_host() && lb.mu_frozen && N >= 64) {
            bnkv_prefill_pin_salient(p.q, p.k, p.v, lb, N, H, Hkv, D, pos0, 1.f / sqrtf((float) D), false,
                                     bnkv_sc_.sal_scratch, st_);
        }
        if (lb.needs_dequant_prefill()) { lb.pf_k = p.k; lb.pf_v = p.v; lb.pf_pos0 = pos0; lb.pf_n = N; lb.pf_ldk = 0; lb.pf_ldv = 0; }
        if (bnkv_single_stage) {
            if (lb.needs_dequant_prefill()) {
                bnkv_dequant_to_f16(lb, Hkv, D, 0, n_tot, p.bnkv_stage_k.p, p.bnkv_stage_v.p, st_);
            } else {
                const size_t bytes = (size_t) n_tot * Hkv * D * sizeof(half);
                CUDA_CHECK(cudaMemcpyAsync(p.bnkv_stage_k.p, cur_->bnkv_host_k[il], bytes, cudaMemcpyHostToDevice, st_));
                CUDA_CHECK(cudaMemcpyAsync(p.bnkv_stage_v.p, cur_->bnkv_host_v[il], bytes, cudaMemcpyHostToDevice, st_));
            }
        }
    } else {
        attn_prep(p.qfull, p.k, p.v, F(L.q_norm), F(L.k_norm), p.q, cur_->kc[il], cur_->vc[il], N, H, Hkv, D, c.n_rot,
                  c.rope_base, &d_par_->pos0, c.rms_eps, st_, mrope_of(cur_));
    }
    // the tensor-core kernel (head dim 256); BNK_PF_ATTN_TC=0: the one-warp-per-row kernel
    static const bool tc = !getenv("BNK_PF_ATTN_TC") || atoi(getenv("BNK_PF_ATTN_TC")) != 0;
    if (bnkv_tiled_stage) {
        QsaShape dsh{};
        dsh.H = H; dsh.Hkv = Hkv; dsh.D = D; dsh.ratio = 1; dsh.top_blocks = 0;
        qsa_attention_prefill_staged(p.q, cur_->bnkv_host_k[il], cur_->bnkv_host_v[il], p.bnkv_stage_k.p,
                                     p.bnkv_stage_v.p, p.bnkv_acc_ml.p, p.qfull, nullptr, nullptr, p.ao, 0, N, dsh,
                                     pos0, n_tot, 1.f / sqrtf((float) D), st_, &cur_->bnkv[il]);
        cur_->bnkv[il].pf_k = nullptr; cur_->bnkv[il].pf_v = nullptr; cur_->bnkv[il].pf_n = 0;
    } else if (!(tc &&
                 attention_prefill_tc(p.q, kc_pf, vc_pf, p.qfull, p.ao, N, H, Hkv, D, pos0, 1.f / sqrtf((float) D),
                                      st_))) {
        attention_prefill(p.q, kc_pf, vc_pf, p.qfull, p.ao, N, H, Hkv, D, pos0, 1.f / sqrtf((float) D), st_);
    }
    if (kv_bnkv()) { cur_->bnkv[il].pf_k = nullptr; cur_->bnkv[il].pf_v = nullptr; cur_->bnkv[il].pf_n = 0; }
    gemm_.run(L.wo, p.ao, H * D, N, p.out, E);
    if (L.lora_o.valid()) pf_lora(L.lora_o, nullptr, p.ao, H * D, N, p.out, E);
}

void DenseEngine::pf_ffn(int il, int N) {
    const Config & c = model_.lc;
    const DenseLayer & L = model_.layers[il];
    const int E = c.n_embd, FF = c.n_ff;
    auto & p = pf_;
    f32_to_f16(p.xn, gemm_.xbuf(), (int64_t) N * E, st_);
    gemm_.run_h(L.gate, gemm_.xbuf(), E, N, p.sg, FF);
    gemm_.run_h(L.up, gemm_.xbuf(), E, N, p.su, FF);
    if (L.lora_gu.valid()) pf_lora(L.lora_gu, gemm_.xbuf(), nullptr, E, N, p.sg, FF, p.su, FF);
    silu_mul(p.sg, p.su, p.sg, (int64_t) N * FF, st_);
    gemm_.run(L.down, p.sg, FF, N, p.out, E);
    if (L.lora_down.valid()) pf_lora(L.lora_down, nullptr, p.sg, FF, N, p.out, E);
}

// A LoRA site over a chunk: T = X A^T (X in fp16 already, or fp32), then y_i += T_i B_i^T. The fp32 products
// (gemm_.run) convert their input into gemm_.xbuf(): the callers are done with it by then.
void DenseEngine::pf_lora(const DenseLora & L, const half * xh, const float * x, int64_t ldx, int N, float * y0, int64_t ld0,
                          float * y1, int64_t ld1, float * y2, int64_t ld2) {
    float * y[3] = {y0, y1, y2};
    const int64_t ld[3] = {ld0, ld1, ld2};
    if (xh) gemm_.run_h(L.a, xh, ldx, N, pf_.lt, L.width);
    else gemm_.run(L.a, x, ldx, N, pf_.lt, L.width);
    for (int i = 0; i < 3; ++i)
        if (L.b[i].valid() && y[i]) gemm_.run(L.b[i], pf_.lt.p + L.off[i], L.width, N, y[i], ld[i], true);
}

void DenseEngine::prefill_chunk(const int32_t * tokens, int N) {
    const double t0 = now_ms();
    for (DenseEngine * s = this; s; s = s->next_.get()) s->prefill_chunk_here(tokens, N);
    pstats.ms += now_ms() - t0;
    pstats.tokens += N;
    pstats.chunks++;
}

// A chunk's inputs on this stage: the history, the parameters, the embeddings (first stage) or the previous
// stage's residual rows.
void DenseEngine::pf_in(const int32_t * tokens, int N, int buf) {
    join_commit_here();
    if (N < 1 || N > pf_max_) throw std::runtime_error("prefill_chunk: bad size");
    if (cur_->pending_T) throw std::runtime_error("prefill_chunk: a verify window is pending");
    if (pos() + N > opt_.max_ctx) throw std::runtime_error("context full");
    const int E = model_.cfg.n_embd;
    auto & p = pf_;
    const int pos0 = pos();
    cur_->history.insert(cur_->history.end(), tokens, tokens + N);
    *h_par_ = WinParams{pos0, N, ++seq_, 0};
    CUDA_CHECK(cudaMemcpyAsync(d_par_, h_par_, sizeof(WinParams), cudaMemcpyHostToDevice, st_));
    if (first()) {
        const bool img = std::any_of(tokens, tokens + N, is_image_id);
        std::vector<int32_t> mapped;
        if (img) {
            mapped.assign(tokens, tokens + N);
            for (auto & t : mapped) t = vocab_id(t);
        }
        CUDA_CHECK(cudaMemcpyAsync(p.tok.p, img ? mapped.data() : tokens, (size_t) N * 4, cudaMemcpyHostToDevice, st_));
        dequant_gather(model_.tok_embd, p.tok, N, p.res, st_);
        if (img) {   // the encoder's rows over the image cells' (every tensor-parallel rank embeds)
            if (!head_->images_) throw std::runtime_error("the prompt has images but no vision encoder is loaded (--mmproj)");
            head_->images_->put_rows(cur_->history, pos0, N, p.res.p, st_);
        }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(p.res.p, pf_xfer_in_[buf], (size_t) N * E * 4, cudaMemcpyHostToDevice, st_));
    }
}

// res -> norm -> attention / DeltaNet -> p.out
void DenseEngine::pf_layer_a(int il, int N) {
    const Config & c = model_.cfg;
    const DenseLayer & L = model_.layers[il];
    rmsnorm_rows(pf_.res, F(L.attn_norm), pf_.xn, N, c.n_embd, c.n_embd, c.n_embd, c.rms_eps, st_);
    if (L.attn) pf_attn(il, N); else pf_gdn(il, N);
}

// res -> norm -> FFN -> p.out  (the residual already holds the block's output)
void DenseEngine::pf_layer_b(int il, int N) {
    const Config & c = model_.cfg;
    const DenseLayer & L = model_.layers[il];
    rmsnorm_rows(pf_.res, F(L.post_norm), pf_.xn, N, c.n_embd, c.n_embd, c.n_embd, c.rms_eps, st_);
    pf_ffn(il, N);
}

// the head on the last token (through the decode buffers, row 0), or the rows out to the next stage
void DenseEngine::pf_out(int N, int buf) {
    const int E = model_.cfg.n_embd;
    auto & p = pf_;
    if (last_) {
        CUDA_CHECK(cudaMemcpyAsync(res_.p, p.res.p + (size_t) (N - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st_));
        pend_ = nullptr;
        head(1);
    } else if (!tp()) {
        CUDA_CHECK(cudaMemcpyAsync(pf_xfer_out_[buf], p.res.p, (size_t) N * E * 4, cudaMemcpyDeviceToHost, st_));
    }
    last_T = 1;
}

// This stage's part of a prompt chunk: embeddings (first stage) or the previous stage's residual rows, its layers,
// then the head on the last token (last stage) or the rows out to the next stage.
void DenseEngine::prefill_chunk_here(const int32_t * tokens, int N, int buf) {
    DeviceScope ds(dev_);
    const double t0 = now_ms();
    const int E = model_.cfg.n_embd, pos0 = pos();
    auto & p = pf_;
    pf_in(tokens, N, buf);
    // BNK_PF_PROF=1: GPU time per block kind over the chunk (attention, DeltaNet, FFN), synchronously measured
    static const bool prof = getenv("BNK_PF_PROF") != nullptr;
    double t_attn = 0, t_gdn = 0, t_ffn = 0;
    auto lap = [&](double & acc, auto && f) {
        if (!prof) { f(); return; }
        CUDA_CHECK(cudaStreamSynchronize(st_));
        const double a = now_ms();
        f();
        CUDA_CHECK(cudaStreamSynchronize(st_));
        acc += now_ms() - a;
    };
    for (int il = l0_; il < l1_; ++il) {
        lap(model_.layers[il].attn ? t_attn : t_gdn, [&]() { pf_layer_a(il, N); });
        add_rows(p.res, p.out, (int64_t) N * E, st_);
        lap(t_ffn, [&]() { pf_layer_b(il, N); });
        add_rows(p.res, p.out, (int64_t) N * E, st_);
        pf_tap(il, N);
    }
    if (prof)
        fprintf(stderr, "pf GPU %d: chunk of %d at %d: attention %.1f ms, DeltaNet %.1f ms, FFN %.1f ms\n", dev_, N, pos0,
                t_attn, t_gdn, t_ffn);
    pf_out(N, buf);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    pf_ms_ += now_ms() - t0;
    pf_tokens_ += N;
}

// Tensor parallel: both ranks run the chunk in lockstep, their partial sums exchanged (as fp16) after each block.
void DenseEngine::tp_prefill_chunk(const int32_t * tokens, int N) {
    const double t0 = now_ms();
    DenseEngine * rk[2] = {this, peer_};
    const Config & c = model_.cfg;
    const int E = c.n_embd;
    for (DenseEngine * r : rk) {
        DeviceScope ds(r->dev_);
        r->pf_in(tokens, N, 0);
    }
    for (int il = 0; il < c.n_layer; ++il) {
        for (DenseEngine * r : rk) {
            DeviceScope ds(r->dev_);
            r->pf_layer_a(il, N);
            r->tp_pf_send(r->pf_.out, N, 0, il);
        }
        for (DenseEngine * r : rk) {
            DeviceScope ds(r->dev_);
            r->tp_pf_recv(r->pf_.res, N, 0, il);
        }
        for (DenseEngine * r : rk) {
            DeviceScope ds(r->dev_);
            r->pf_layer_b(il, N);
            r->tp_pf_send(r->pf_.out, N, 1, il);
        }
        for (DenseEngine * r : rk) {
            DeviceScope ds(r->dev_);
            r->tp_pf_recv(r->pf_.res, N, 1, il);
            r->pf_tap(il, N);
        }
    }
    for (DenseEngine * r : rk) {
        DeviceScope ds(r->dev_);
        r->pf_out(N, 0);
        CUDA_CHECK(cudaStreamSynchronize(r->st_));
        r->pf_tokens_ += N;
    }
    pf_ms_ += now_ms() - t0;
    (void) E;
}

// Processes a prompt (batched chunks for long stretches, decode windows for short tails) and commits it; the
// logits of its last token are in logits row 0. Several stages: chunk k+1 on the first stage while a worker runs
// chunk k through the others.
void DenseEngine::sync_positions(const std::vector<int32_t> & tokens) {
    if (!mrope_) return;
    const auto & h = cur_->history;
    const bool img = std::any_of(h.begin(), h.end(), is_image_id) || std::any_of(tokens.begin(), tokens.end(), is_image_id);
    if (!img && cur_->rpos_plain) return;
    std::vector<int32_t> pos;
    if (img) {
        std::vector<int32_t> seq(h);
        seq.insert(seq.end(), tokens.begin(), tokens.end());
        images_->positions(seq, opt_.max_ctx, pos);
    } else {
        pos.resize((size_t) opt_.max_ctx * 3);
        for (size_t k = 0; k < pos.size(); ++k) pos[k] = (int32_t) (k / 3);
    }
    for (DenseEngine * s = this; s; s = s->next_.get()) {
        DeviceScope d2(s->dev_);
        CUDA_CHECK(cudaMemcpy(s->cur_->rpos.p, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice));
        s->cur_->rpos_plain = !img;
    }
}

void DenseEngine::pf_wait_all() {
    for (DenseEngine * s = next_.get(); s; s = s->next_.get())
        if (s->worker_) s->worker_->wait();
}

void DenseEngine::pf_post_chunk(const int32_t * tokens, int N, int pos0, int buf, double c0) {
    prefill_chunk_here(tokens, N, buf);
    if (next_) {
        next_->worker_->wait();
        next_->worker_->post([next = next_.get(), tokens, N, pos0, buf, c0]() {
            next->pf_post_chunk(tokens, N, pos0, buf, c0);
        });
    } else {
        mtp_feed(pf_.res, tokens, N, pos0);
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        head_->pstats.ms += now_ms() - c0;
        head_->pstats.tokens += N;
        head_->pstats.chunks++;
    }
}

void DenseEngine::prefill(const std::vector<int32_t> & tokens) {
    DeviceScope ds(dev_);
    join_commit();
    sync_positions(tokens);
    // image cells go through prompt chunks however few they are (their embeddings are put in there)
    size_t img_end = 0;
    for (size_t k = tokens.size(); k > 0 && !img_end; --k)
        if (is_image_id(tokens[k - 1])) img_end = k;
    if (img_end && (opt_.prefill_chunk <= 0 || !images_)) throw std::runtime_error("images need the prompt path and a vision encoder (--mmproj)");
    size_t i = 0;
    ensure_ctx(pos() + (int) tokens.size() + kMaxWindowDense);
    const int n = (int) tokens.size();
    DenseEngine * t = tail();
    if (tp()) {   // both ranks together, chunk by chunk
        while (i < tokens.size()) {
            const size_t left = tokens.size() - i;
            const int pos0 = pos();
            if (pf_max_ > 0 && ((int) left >= opt_.prefill_min || i < img_end)) {
                const int N = (int) std::min<size_t>(pf_max_, left);
                const double c0 = now_ms();
                tp_prefill_chunk(tokens.data() + i, N);
                // DFlash2 only retains the last `window()` (2048) context tokens; skip feeding evicted earlier chunks
                const size_t tail_after = left - (size_t) N;
                if (!dflash_.loaded() || tail_after < (size_t) dflash_.window()) {
                    const int dkeep = dflash_.loaded() ? (int) std::min<size_t>(N, (size_t) dflash_.window() - tail_after) : N;
                    const int doff = N - dkeep;
                    mtp_feed(pf_.res.p + (size_t) doff * model_.cfg.n_embd, tokens.data() + i + doff, dkeep, pos0 + doff);
                }
                pstats.ms += now_ms() - c0;
                pstats.tokens += N;
                pstats.chunks++;
                i += N;
            } else {
                const int T = (int) std::min<size_t>(kMaxWindowDense, left);
                forward(tokens.data() + i, T);
                mtp_feed(res_, tokens.data() + i, T, pos0);
                i += T;
            }
            if (on_prefill_progress) on_prefill_progress(i, tokens.size());
        }
        last_rebalance_ms = 0;
        return;
    }
    static const bool pipe = !getenv("BNK_PIPE_PROMPT") || atoi(getenv("BNK_PIPE_PROMPT")) != 0;
    if (next_ && pipe) {
        for (DenseEngine * s = next_.get(); s; s = s->next_.get())
            if (!s->worker_) s->worker_ = std::make_unique<Worker>();
    }
    // Chunks of even size on a pipeline, enough of them that the stages overlap (a read in one chunk leaves the
    // GPUs taking turns: 3,000 tokens 715 tok/s whole, 1,100+ in four): at least one per stage, chunks of at least
    // BNK_PIPE_CHUNK_MIN (512) tokens as the GEMMs lose efficiency below that; a read shorter than BNK_PIPE_SPLIT
    // (256) stays whole.
    static const int split_min = getenv("BNK_PIPE_SPLIT") ? atoi(getenv("BNK_PIPE_SPLIT")) : 256;
    static const int chunk_min = getenv("BNK_PIPE_CHUNK_MIN") ? atoi(getenv("BNK_PIPE_CHUNK_MIN")) : 512;
    static const int min_parts = getenv("BNK_PIPE_PARTS") ? atoi(getenv("BNK_PIPE_PARTS")) : 0;
    int chunk = pf_max_;
    if (next_ && pipe && split_min > 0 && pf_max_ > 0 && n >= split_min && n >= 2 * opt_.prefill_min) {
        int parts = std::max((n + pf_max_ - 1) / pf_max_, std::max(1, n / std::max(chunk_min, opt_.prefill_min)));
        parts = std::max(parts, std::min(stages(), n / opt_.prefill_min));
        if (min_parts > 0) parts = std::max(parts, min_parts);
        chunk = std::max(opt_.prefill_min, (n + parts - 1) / parts);
    }
    size_t handed = 0;
    bool posted = false;
    int buf = 0;
    auto drain = [&]() {
        if (!posted) return;
        pf_wait_all();
        posted = false;
        if (on_prefill_progress && handed < tokens.size()) on_prefill_progress(handed, tokens.size());
    };
    auto settle = [&]() {
        if (!posted) return;
        try {
            pf_wait_all();
        } catch (...) {
        }
        posted = false;
    };
    const bool interleave_decode = on_prefill_progress && other_busy();
    while (i < tokens.size()) try {
        const size_t left = tokens.size() - i;
        const int pos0 = pos();
        const bool chunked = (int) left >= opt_.prefill_min || i < img_end;
        if (pf_max_ > 0 && chunked && next_ && pipe) {
            const int N = (int) std::min<size_t>(chunk, left);
            const int32_t * tk = tokens.data() + i;
            const double c0 = now_ms();
            prefill_chunk_here(tk, N, buf);
            if (interleave_decode) pf_wait_all();
            else next_->worker_->wait();
            if (posted && on_prefill_progress) on_prefill_progress(handed, tokens.size());
            const int b = buf;
            next_->worker_->post([next = next_.get(), tk, N, pos0, b, c0]() {
                next->pf_post_chunk(tk, N, pos0, b, c0);
            });
            posted = true;
            buf ^= 1;
            i += N;
            handed = i;
            continue;
        }
        drain();
        if (pf_max_ > 0 && chunked) {
            const int N = (int) std::min<size_t>(pf_max_, left);
            prefill_chunk(tokens.data() + i, N);
            t->mtp_feed(t->pf_.res, tokens.data() + i, N, pos0);
            i += N;
        } else {
            const int T = (int) std::min<size_t>(kMaxWindowDense, left);
            forward(tokens.data() + i, T);
            t->mtp_feed(t->res_, tokens.data() + i, T, pos0);
            i += T;
        }
        handed = i;
        if (on_prefill_progress) on_prefill_progress(i, tokens.size());
    } catch (...) {
        settle();
        throw;
    }
    if (posted) {
        pf_wait_all();
        if (on_prefill_progress) on_prefill_progress(handed, tokens.size());
    }
    for (DenseEngine * s = this; s; s = s->next_.get()) s->last_T = t->last_T;
    last_rebalance_ms = 0;
}

}  // namespace bnk
