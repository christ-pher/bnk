#include "muse/muse_engine.h"
#include "core/kv_xray.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "dense/dense_ops.h"
#include "kernels/ops.h"
#include "muse/muse_ops.h"

namespace bnk {

MuseEngine::~MuseEngine() {
    rank1_.reset();
    cudaSetDevice(dev_);
    for (auto & kv : fwd_graphs_) cudaGraphExecDestroy(kv.second.exec);
    if (h_par_) cudaFreeHost(h_par_);
    if (h_tok_) cudaFreeHost(h_tok_);
    if (d_par_) cudaFree(d_par_);
    if (head_h_) cudaFreeHost(head_h_);
    for (int pt = 0; pt < 2; ++pt) {
        for (int par = 0; par < 2; ++par) {
            if (tp_h_[pt][par]) cudaFreeHost(tp_h_[pt][par]);
            if (tp_pfh_[pt][par]) cudaFreeHost(tp_pfh_[pt][par]);
            for (int s = 0; s < 4; ++s)
                if (tp_slice_ev_[pt][par][s]) cudaEventDestroy(tp_slice_ev_[pt][par][s]);
        }
        for (cudaEvent_t e : tp_ev_[pt]) cudaEventDestroy(e);
        for (cudaEvent_t e : tp_pfev_[pt]) cudaEventDestroy(e);
    }
    if (tp_fork_) cudaEventDestroy(tp_fork_);
    if (tp_join_) cudaEventDestroy(tp_join_);
    if (tp_head_ev_) cudaEventDestroy(tp_head_ev_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (ev_t0_) cudaEventDestroy(ev_t0_);
    if (ev_t1_) cudaEventDestroy(ev_t1_);
    if (st_side_) cudaStreamDestroy(st_side_);
    if (st_) cudaStreamDestroy(st_);
}

std::vector<int> MuseEngine::devices() const {
    return rank1_ ? std::vector<int>{dev_, rank1_->dev_} : std::vector<int>{dev_};
}

StageInfo MuseEngine::stage_info(int i) const {
    if (i != 0) throw std::runtime_error("muse: no stage " + std::to_string(i));
    return StageInfo{dev_, 0, model_.cfg.n_layer, 0, 0, gpu_ms_, gpu_forwards_, pf_ms_, pf_tokens_};
}

// ------------------------------------------------------------------------------------------------ Loading & TP Setup
void MuseEngine::load(const std::string & path, const EngineOptions & opt) {
    std::vector<int> gpus = opt.gpus;
    if (gpus.empty()) {
        int d = 0;
        CUDA_CHECK(cudaGetDevice(&d));
        gpus = {d};
    }
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (gpus.size() == 1 && gpus[0] < 0) {
        gpus.clear();
        for (int d = 0; d < count; ++d) {
            cudaDeviceProp pr;
            CUDA_CHECK(cudaGetDeviceProperties(&pr, d));
            if (pr.major >= 7) gpus.push_back(d);
        }
        if (gpus.empty()) throw std::runtime_error("no CUDA device of compute capability 7.0 or newer");
    }
    for (int d : gpus)
        if (d < 0 || d >= count)
            throw std::runtime_error("no CUDA device " + std::to_string(d) + " (" + std::to_string(count) + " visible)");

    // Default to TP=2 when 2 GPUs are given (unless --tp 0 forces single GPU on gpus[0]).
    // Check if the model's head_count_kv divides cleanly by 2; fall back to 1 GPU if not.
    bool use_tp = gpus.size() >= 2 && opt.tp != 0;
    if (use_tp && gpus.size() > 2) {
        if (opt.verbose)
            fprintf(stderr, "bnk: muse: using first 2 GPUs (%d, %d) for tensor parallelism\n", gpus[0], gpus[1]);
        gpus.resize(2);
    }
    if (use_tp) {
        GgufModel probe;
        probe.open(path);
        const MuseConfig mc = load_muse_config(probe);
        if (mc.n_head % 2 != 0 || mc.n_head_kv % 2 != 0 || mc.n_ff % 2 != 0) {
            if (opt.verbose)
                fprintf(stderr, "bnk: muse: dimensions (H=%d, Hkv=%d, FF=%d) not divisible by 2; running on GPU %d only\n",
                        mc.n_head, mc.n_head_kv, mc.n_ff, gpus[0]);
            use_tp = false;
        }
    }

    if (use_tp) {
        head_ = this;
        load_rank(path, opt, gpus[0], 2, 0, nullptr);
        rank1_ = std::make_unique<MuseEngine>();
        rank1_->head_ = this;
        peer_ = rank1_.get();
        rank1_->peer_ = this;
        // Share rank 0's portable mapped token embedding table when it lives in host RAM.
        const bool embd_host = !getenv("BNK_EMBD_HOST") || atoi(getenv("BNK_EMBD_HOST")) != 0;
        rank1_->load_rank(path, opt, gpus[1], 2, 1, embd_host ? &model_.tok_embd : nullptr);
        tp_enable_p2p(this, rank1_.get(), opt.verbose);
    } else {
        head_ = this;
        load_rank(path, opt, gpus[0], 1, 0, nullptr);
    }
    CUDA_CHECK(cudaSetDevice(dev_));

    // Optional DFlash2 speculative drafter (--dflash FILE; BNK_DFLASH=0 disables)
    const bool df_on = !getenv("BNK_DFLASH") || atoi(getenv("BNK_DFLASH")) != 0;
    if (!opt.dflash.empty() && df_on) {
        const int E = model_.cfg.n_embd, W = kMaxWindowDense;
        tap_acc_.alloc((size_t) W * E);
        const int64_t epad = (E + 31) / 32 * 32;
        tap_actq_.alloc((size_t) W * epad);
        tap_actd_.alloc((size_t) W * (epad / 32));
        tap_acts_.alloc((size_t) W * (epad / 16));
        tap_acth_.alloc((size_t) W * epad);
        tap_act_.q = tap_actq_;
        tap_act_.d = tap_actd_;
        tap_act_.s = tap_acts_;
        tap_act_.h = tap_acth_;
        if (pf_max_ > 0) pf_tap_acc_.alloc((size_t) pf_max_ * E);
        dflash_ = std::make_unique<MuseDFlash>();
        dflash_->load(opt.dflash, model_, (tp() && tp_p2p_) ? &rank1_->model_ : nullptr, slots(), st_, opt.verbose,
                      (tp() && tp_p2p_) ? rank1_->dev_ : -1);
        dflash_->bind(tap_acc_, res_);
        CUDA_CHECK(cudaSetDevice(dev_));
    }

    // Optional Muse-Glimmer vision encoder (--mmproj FILE) on GPU 0; borrows scratch from budget_ during encode
    if (!opt.mmproj.empty()) {
        DeviceScope ds(dev_);
        images_ = std::make_unique<ImageStore>();
        images_->cache_limit = (size_t) (opt.vision_cache_gib * 1073741824.0);
        images_->open(opt.mmproj, dev_, &budget_, opt.verbose);
        if (images_->cfg().kind != Projector::MuseGlimmer || images_->cfg().out_dim != model_.cfg.n_embd)
            throw std::runtime_error("vision: " + opt.mmproj + " is not Muse-Glimmer's encoder (muse-glimmer-1.5, out " +
                                     std::to_string(model_.cfg.n_embd) + ")");
    }
}

void MuseEngine::tp_enable_p2p(MuseEngine * a, MuseEngine * b, bool verbose) {
    if (getenv("BNK_TP_P2P") && atoi(getenv("BNK_TP_P2P")) == 0) return;
    int ab = 0, ba = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&ab, a->dev_, b->dev_));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&ba, b->dev_, a->dev_));
    if (!ab || !ba) return;
    for (MuseEngine * r : {a, b}) {
        DeviceScope ds(r->dev_);
        const cudaError_t e = cudaDeviceEnablePeerAccess((r == a ? b : a)->dev_, 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else CUDA_CHECK(e);
        for (int pt = 0; pt < 2; ++pt) {
            for (int par = 0; par < 2; ++par) {
                r->tp_d_[pt][par].alloc(r->tp_tmp_.n);
                r->tp_d16_[pt][par].alloc(r->tp_tmp_.n);
                if (r->tp_mine16_.n) {
                    r->tp_pfd_[pt][par].alloc(r->tp_mine16_.n);
                    r->tp_peer16_d_[pt][par].alloc(r->tp_mine16_.n);
                    for (int s = 0; s < 4; ++s)
                        CUDA_CHECK(cudaEventCreateWithFlags(&r->tp_slice_ev_[pt][par][s], cudaEventDisableTiming));
                }
            }
        }
        r->tp_mine_d16_.alloc(r->tp_tmp_.n);
        r->tp_p2p_ = true;
        r->tp_f16_ = !getenv("BNK_MUSE_TP_F16") || atoi(getenv("BNK_MUSE_TP_F16")) != 0;
    }
    if (verbose)
        fprintf(stderr, "bnk: muse tensor parallel exchange: P2P %s GPU %d <-> GPU %d\n",
                a->tp_f16_ ? "FP16" : "FP32", a->dev_, b->dev_);
}

void MuseEngine::load_rank(const std::string & path, const EngineOptions & opt, int dev, int tp_n, int tp_rank,
                           const QMat * shared_embd) {
    dev_ = dev;
    tp_n_ = tp_n;
    tp_rank_ = tp_rank;
    opt_ = opt;
    const int kvm = opt.kv_mode_eff();
    if (kvm != 0 && kvm != 1 && (kvm < 4 || kvm > 8))
        throw std::runtime_error("muse: KV cache supports fp16, q8 (--kv8), bnkv, bnkv3, bnko, bnkv6, or bnkv5 (--kv-type bnkv|bnkv3|bnko|bnkv6|bnkv5)");
    kv_set_mode(kvm);

    CUDA_CHECK(cudaSetDevice(dev_));
    if (cudaSetDeviceFlags(cudaDeviceMapHost) != cudaSuccess) cudaGetLastError();
    CUDA_CHECK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&st_side_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreate(&ev_t0_));
    CUDA_CHECK(cudaEventCreate(&ev_t1_));
    // Default side_ = false: L.wkv is only 256 rows/GPU, so avoiding 104 event fork/joins is faster (18.58 vs 18.71 ms)
    side_ = getenv("BNK_SIDE_STREAMS") && atoi(getenv("BNK_SIDE_STREAMS")) != 0;

    model_.load(path, opt.verbose, tp_n, tp_rank, shared_embd);
    const MuseConfig & c = model_.lc;
    const int W = kMaxWindowDense, E = c.n_embd, FF = c.n_ff;
    const int H = c.n_head, Hkv = c.n_head_kv, D = c.head_dim;

    if (tp_rank == 0) {
        layer_routed.assign(c.n_layer, 0);
        layer_misses.assign(c.n_layer, 0);
    }

    // Decode activation buffers
    res_.alloc((size_t) W * E);
    xn_.alloc((size_t) W * E);
    out_.alloc((size_t) W * E);
    ffn_out_.alloc((size_t) W * E);
    q_.alloc((size_t) W * H * D);
    gate_.alloc((size_t) W * H * D);
    k_.alloc((size_t) W * Hkv * D);
    v_.alloc((size_t) W * Hkv * D);
    attn_o_.alloc((size_t) W * H * D);
    attn_scratch_.alloc(muse_attn_scratch_floats(W, H, D));
    if (kv_bnkv()) {
        bnkv_sc_buf_.alloc(bnkv_scratch_bytes(W, H, Hkv, D, opt_.max_ctx, kv_bnkv_zh()));
        CUDA_CHECK(cudaMemset(bnkv_sc_buf_.p, 0, bnkv_sc_buf_.n));
        bnkv_scratch_bind(bnkv_sc_, bnkv_sc_buf_.p, W, H, Hkv, D, opt_.max_ctx, kv_bnkv_zh());
    }
    sg_.alloc((size_t) W * FF);
    su_.alloc((size_t) W * FF);
    // Rank 0 holds full [W, n_vocab] logits; rank 1 holds its slice [W, lc.vocab_n]
    logits_.alloc((size_t) W * (tp_rank == 0 ? model_.cfg.n_vocab : c.vocab_n));
    if (tp_rank == 0) {
        argmax_dev_.alloc(W);
        topk_ids_.alloc((size_t) W * kTopkMax);
        topk_vals_.alloc((size_t) W * kTopkMax);
        topk_z_.alloc(W);
    }

    const int64_t maxcols = std::max<int64_t>({(int64_t) E, (int64_t) FF, (int64_t) H * D});
    const int64_t maxcols_pad = (maxcols + 31) / 32 * 32;
    actq_.alloc((size_t) W * maxcols_pad);
    actd_.alloc((size_t) W * (maxcols_pad / 32));
    acts_.alloc((size_t) W * (maxcols_pad / 16));
    acth_.alloc((size_t) W * maxcols_pad);
    act_.q = actq_;
    act_.d = actd_;
    act_.s = acts_;
    act_.h = acth_;

    CUDA_CHECK(cudaHostAlloc((void **) &h_par_, kMaxSlots * sizeof(WinParams), cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_CHECK(cudaMalloc(&d_par_, kMaxSlots * sizeof(WinParams)));
    CUDA_CHECK(cudaHostAlloc((void **) &h_tok_, (size_t) W * sizeof(int32_t), cudaHostAllocPortable | cudaHostAllocMapped));

    // Prefill chunk size (default 2048 for optimal cuBLAS TC amortization; override via BNK_MUSE_CHUNK or --prefill-chunk)
    const int env_chunk = env_int("BNK_MUSE_CHUNK", 0);
    pf_max_ = env_chunk > 0 ? env_chunk : (opt.prefill_chunk > 0 ? std::min(opt.prefill_chunk, 2048) : 0);
    if (pf_max_ > 0) prefill_alloc(pf_max_);

    // SWA ring capacity: must hold at least n_swa + max(pf_max_, W) so a prefill chunk or verify window
    // never overwrites live keys within the sliding window.
    ring_ = model_.cfg.n_swa + std::max(pf_max_, W) + 64;

    if (tp()) {
        for (int pt = 0; pt < 2; ++pt) {
            for (int par = 0; par < 2; ++par) {
                CUDA_CHECK(cudaHostAlloc((void **) &tp_h_[pt][par], (size_t) W * E * sizeof(float), cudaHostAllocPortable));
                if (pf_max_ > 0)
                    CUDA_CHECK(cudaHostAlloc((void **) &tp_pfh_[pt][par], (size_t) pf_max_ * E * sizeof(half),
                                             cudaHostAllocPortable));
            }
            tp_ev_[pt].resize(c.n_layer);
            tp_pfev_[pt].resize(c.n_layer);
            for (int il = 0; il < c.n_layer; ++il) {
                CUDA_CHECK(cudaEventCreateWithFlags(&tp_ev_[pt][il], cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&tp_pfev_[pt][il], cudaEventDisableTiming));
            }
        }
        tp_tmp_.alloc((size_t) W * E);
        if (pf_max_ > 0) {
            tp_mine16_.alloc((size_t) pf_max_ * E);
            tp_peer16_.alloc((size_t) pf_max_ * E);
        }
        if (tp_rank == 1)
            CUDA_CHECK(cudaHostAlloc((void **) &head_h_, (size_t) W * c.vocab_n * sizeof(float), cudaHostAllocPortable));
        CUDA_CHECK(cudaEventCreateWithFlags(&tp_fork_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&tp_join_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&tp_head_ev_, cudaEventDisableTiming));
    }

    // Reserve VRAM budget for elastic global-layer KV caches
    const double reserve_gib = opt.vram_reserve_gib > 0 ? opt.vram_reserve_gib : 0.75;
    budget_.set_reserve((size_t) (reserve_gib * 1073741824.0));
    budget_.sync();

    const int nslots = std::max(1, std::min(opt.slots, kMaxSlots));
    seqs_.resize(nslots);
    for (int s = 0; s < nslots; ++s) {
        seqs_[s] = std::make_unique<Seq>();
        alloc_seq(*seqs_[s]);
        seqs_[s]->used = true;
    }
    cur_ = seqs_[0].get();
    map_ctx(std::min(opt_.max_ctx, kCtxBaseline));

    if (opt.verbose && tp_rank == 0) {
        const size_t swa_per_slot = (size_t) model_.cfg.n_swa_layers() * 2 * ring_ * Hkv * kv_row_halves(D) * sizeof(half);
        const size_t full_per_tok = (size_t) model_.cfg.n_full_layers() *
            (kv_bnkv() ? (bnkv_mode_k_row_bytes(kv_mode(), Hkv, D) + bnkv_mode_v_row_bytes(kv_mode(), Hkv, D) +
                          (size_t) Hkv * 2 * sizeof(half) + bnkv_mode_kqh_row_bytes(kv_mode(), Hkv, D) +
                          bnkv_mode_vqh_row_bytes(kv_mode(), Hkv, D))
                       : (2 * (size_t) Hkv * kv_row_halves(D) * sizeof(half)));
        const int cache_cap = bnkv_mode_cache_cap(kv_mode());
        const size_t bnkv_cache_b = kv_bnkv()
            ? (size_t) model_.cfg.n_full_layers() *
                  (2 * bnkv_mode_cache_halves(kv_mode(), Hkv, D) * sizeof(half) + (size_t) Hkv * cache_cap * 8)
            : 0;
        const size_t bnkv_host_b = kv_bnkv()
            ? (size_t) model_.cfg.n_full_layers() * 2 * bnkv_mode_host_bytes(kv_mode(), opt_.max_ctx, Hkv, D)
            : 0;
        char host_note[96] = "";
        if (kv_bnkv_zh()) snprintf(host_note, sizeof(host_note), ", zero-host VRAM");
        else if (kv_bnkv_ultra())
            snprintf(host_note, sizeof(host_note), ", %.2f GiB E8-res RAM (3x)", bnkv_host_b / 1073741824.0);
        else if (kv_bnkv())
            snprintf(host_note, sizeof(host_note), ", %.2f GiB FP16 RAM", bnkv_host_b / 1073741824.0);
        fprintf(stderr,
                "bnk: muse ready: %d slot(s) x %d ctx, %s KV (SWA ring %d = %.1f MiB/slot/GPU, global %.2f KiB/tok/GPU, "
                "%.2f GiB at full ctx/slot/GPU%s)\n",
                nslots, opt_.max_ctx, kv_mode_name(kv_mode()), ring_, swa_per_slot / 1048576.0,
                full_per_tok / 1024.0, ((double) full_per_tok * opt_.max_ctx + bnkv_cache_b) / 1073741824.0,
                host_note);
    }
}

void MuseEngine::prefill_alloc(int N) {
    const MuseConfig & c = model_.lc;
    const int E = c.n_embd, FF = c.n_ff, H = c.n_head, Hkv = c.n_head_kv, D = c.head_dim;
    auto & p = pf_;
    p.res.alloc((size_t) N * E);
    p.out.alloc((size_t) N * E);
    p.ffn_out.alloc((size_t) N * E);
    p.qgate.alloc((size_t) N * 2 * H * D);
    p.kv.alloc((size_t) N * 2 * Hkv * D);
    p.sgu.alloc((size_t) N * 2 * FF);
    p.tok.alloc(N);
    if (kv_bnkv()) {
        p.stage_k.alloc((size_t) kMusePfStageToks * Hkv * D);
        p.stage_v.alloc((size_t) kMusePfStageToks * Hkv * D);
        p.acc_o.alloc((size_t) N * H * D);
        p.acc_ml.alloc((size_t) N * H * 2);
        p.tile_o.alloc((size_t) N * H * D);
        p.tile_ml.alloc((size_t) N * H * 2);
    }

    size_t maxw = (size_t) FF * E;
    for (int il = 0; il < c.n_layer; ++il) {
        const MuseLayer & L = model_.layers[il];
        for (const QMat * m : {&L.wq, &L.wk, &L.wv, &L.wgate, &L.wq_gate, &L.wkv, &L.wo, &L.gate, &L.up, &L.gu, &L.down})
            if (m->valid()) maxw = std::max(maxw, (size_t) m->rows * m->cols);
    }
    gemm_.init(st_, maxw, (size_t) N * std::max({(int64_t) E, (int64_t) FF, (int64_t) H * D}));
}

// ------------------------------------------------------------------------------------------------ Slots & Elastic KV
void MuseEngine::alloc_seq(Seq & q) {
    const MuseConfig & c = model_.lc;
    const int Hkv = c.n_head_kv, D = c.head_dim;
    const size_t k_row_bytes = kv_bnkv() ? bnkv_mode_k_row_bytes(kv_mode(), Hkv, D)
                                         : ((size_t) Hkv * kv_row_halves(D) * sizeof(half));
    const size_t v_row_bytes = kv_bnkv() ? bnkv_mode_v_row_bytes(kv_mode(), Hkv, D)
                                         : ((size_t) Hkv * kv_row_halves(D) * sizeof(half));
    q.swa_k.resize(c.n_layer);
    q.swa_v.resize(c.n_layer);
    q.full_k.resize(c.n_layer);
    q.full_v.resize(c.n_layer);
    if (kv_bnkv()) {
        if (kv_bnkv_zh()) {
            q.full_k_qh.resize(c.n_layer);
            q.full_v_qh.resize(c.n_layer);
        }
        q.full_k_sc.resize(c.n_layer);
        q.full_v_sc.resize(c.n_layer);
        q.bnkv_mu_k.resize(c.n_layer);
        q.bnkv_mu_v.resize(c.n_layer);
        q.bnkv_cache_k.resize(c.n_layer);
        q.bnkv_cache_v.resize(c.n_layer);
        q.bnkv_cache_tag.resize(c.n_layer);
        q.bnkv_cache_stamp.resize(c.n_layer);
        q.bnkv_host_k.assign(c.n_layer, nullptr);
        q.bnkv_host_v.assign(c.n_layer, nullptr);
        q.bnkv.resize(c.n_layer);
    }
    for (int il = 0; il < c.n_layer; ++il) {
        if (model_.layers[il].swa) {
            q.swa_k[il].alloc((size_t) ring_ * Hkv * kv_row_halves(D));
            q.swa_v[il].alloc((size_t) ring_ * Hkv * kv_row_halves(D));
        } else {
            q.full_k[il].reserve((size_t) opt_.max_ctx * k_row_bytes, &budget_, kv_bnkv() ? "bnkv_kq4" : "muse_k");
            q.full_v[il].reserve((size_t) opt_.max_ctx * v_row_bytes, &budget_, kv_bnkv() ? "bnkv_vq4" : "muse_v");
            if (kv_bnkv()) {
                const bool zh = kv_bnkv_zh();
                const int cache_cap = bnkv_mode_cache_cap(kv_mode());
                const size_t cache_h = bnkv_mode_cache_halves(kv_mode(), Hkv, D);
                const size_t host_bytes = bnkv_mode_host_bytes(kv_mode(), opt_.max_ctx, Hkv, D);
                if (zh) {
                    const size_t kqh_bytes = (size_t) opt_.max_ctx * bnkv_mode_kqh_row_bytes(kv_mode(), Hkv, D);
                    const size_t vqh_bytes = (size_t) opt_.max_ctx * bnkv_mode_vqh_row_bytes(kv_mode(), Hkv, D);
                    q.full_k_qh[il].reserve(kqh_bytes, &budget_, "bnkv_kqh");
                    q.full_v_qh[il].reserve(vqh_bytes, &budget_, "bnkv_vqh");
                }
                const size_t sc_bytes = (size_t) opt_.max_ctx * Hkv * sizeof(half);
                q.full_k_sc[il].reserve(sc_bytes, &budget_, "bnkv_ksc");
                q.full_v_sc[il].reserve(sc_bytes, &budget_, "bnkv_vsc");
                q.bnkv_mu_k[il].alloc((size_t) (zh ? 2 : 1) * Hkv * D);
                q.bnkv_mu_v[il].alloc((size_t) (zh ? 2 : 1) * Hkv * D);
                q.bnkv_cache_k[il].alloc(cache_h);
                q.bnkv_cache_v[il].alloc(cache_h);
                q.bnkv_cache_tag[il].alloc((size_t) Hkv * cache_cap);
                q.bnkv_cache_stamp[il].alloc((size_t) Hkv * cache_cap);
                if (host_bytes > 0) {
                    CUDA_CHECK(cudaHostAlloc((void **) &q.bnkv_host_k[il], host_bytes,
                                             cudaHostAllocMapped | cudaHostAllocPortable));
                    CUDA_CHECK(cudaHostAlloc((void **) &q.bnkv_host_v[il], host_bytes,
                                             cudaHostAllocMapped | cudaHostAllocPortable));
                }
                BnkvLayerBuf & lb = q.bnkv[il];
                lb.k_q4 = q.full_k[il].as<uint8_t>();
                lb.v_q4 = q.full_v[il].as<uint8_t>();
                lb.k_qh = zh ? q.full_k_qh[il].as<uint8_t>() : nullptr;
                lb.v_qh = zh ? q.full_v_qh[il].as<uint8_t>() : nullptr;
                lb.k_sc = q.full_k_sc[il].as<half>();
                lb.v_sc = q.full_v_sc[il].as<half>();
                lb.mu_k = q.bnkv_mu_k[il].p;
                lb.mu_v = q.bnkv_mu_v[il].p;
                lb.bw_k = zh ? (q.bnkv_mu_k[il].p + (size_t) Hkv * D) : nullptr;
                lb.bw_v = zh ? (q.bnkv_mu_v[il].p + (size_t) Hkv * D) : nullptr;
                lb.cache_tag = q.bnkv_cache_tag[il].p;
                lb.cache_stamp = q.bnkv_cache_stamp[il].p;
                lb.cache_cap = cache_cap;
                lb.cache_cold_sets = bnkv_mode_cold_sets(kv_mode());
                lb.format = bnkv_mode_format(kv_mode());
                bnkv_bind_ultra_ptrs(lb, kv_mode(), opt_.max_ctx, Hkv, D, q.bnkv_cache_k[il].p, q.bnkv_cache_v[il].p,
                                     q.bnkv_host_k[il], q.bnkv_host_v[il]);
                lb.mu_frozen = false;
                bnkv_layer_reset(lb, Hkv, D, st_);
            }
        }
    }
    if (kv_bnkv()) CUDA_CHECK(cudaStreamSynchronize(st_));
}

void MuseEngine::map_ctx(int cells) {
    cells = std::min(opt_.max_ctx, cells);
    if (cells == cur_->ctx_mapped) return;
    const MuseConfig & c = model_.lc;
    const size_t k_bytes = kv_bnkv() ? ((size_t) cells * bnkv_mode_k_row_bytes(kv_mode(), c.n_head_kv, c.head_dim))
                                     : ((size_t) cells * c.n_head_kv * kv_row_halves(c.head_dim) * sizeof(half));
    const size_t v_bytes = kv_bnkv() ? ((size_t) cells * bnkv_mode_v_row_bytes(kv_mode(), c.n_head_kv, c.head_dim))
                                     : ((size_t) cells * c.n_head_kv * kv_row_halves(c.head_dim) * sizeof(half));
    const size_t kqh_bytes = (size_t) cells * bnkv_mode_kqh_row_bytes(kv_mode(), c.n_head_kv, c.head_dim);
    const size_t vqh_bytes = (size_t) cells * bnkv_mode_vqh_row_bytes(kv_mode(), c.n_head_kv, c.head_dim);
    const size_t sc_bytes = (size_t) cells * c.n_head_kv * sizeof(half);
    if (cells > cur_->ctx_mapped) budget_.sync();
    for (int il = 0; il < c.n_layer; ++il) {
        if (model_.layers[il].swa) continue;
        if (cells > cur_->ctx_mapped) {
            cur_->full_k[il].ensure(k_bytes);
            cur_->full_v[il].ensure(v_bytes);
            if (kv_bnkv()) {
                if (kv_bnkv_zh()) {
                    cur_->full_k_qh[il].ensure(kqh_bytes);
                    cur_->full_v_qh[il].ensure(vqh_bytes);
                }
                cur_->full_k_sc[il].ensure(sc_bytes);
                cur_->full_v_sc[il].ensure(sc_bytes);
            }
        } else {
            cur_->full_k[il].shrink_to(k_bytes);
            cur_->full_v[il].shrink_to(v_bytes);
            if (kv_bnkv()) {
                if (kv_bnkv_zh()) {
                    cur_->full_k_qh[il].shrink_to(kqh_bytes);
                    cur_->full_v_qh[il].shrink_to(vqh_bytes);
                }
                cur_->full_k_sc[il].shrink_to(sc_bytes);
                cur_->full_v_sc[il].shrink_to(sc_bytes);
            }
        }
    }
    cur_->ctx_mapped = cells;
}

void MuseEngine::ensure_ctx_here(int cells) {
    if (cells <= cur_->ctx_mapped) return;
    int target = std::max(kCtxBaseline, ((cells + kCtxStep - 1) / kCtxStep) * kCtxStep);
    map_ctx(std::min(opt_.max_ctx, target));
}

void MuseEngine::ensure_ctx(int cells) {
    {
        DeviceScope ds(dev_);
        ensure_ctx_here(cells);
    }
    if (rank1_) {
        DeviceScope ds(rank1_->dev_);
        rank1_->ensure_ctx_here(cells);
    }
}

size_t MuseEngine::kv_bytes_mapped() const {
    size_t b = 0;
    for (const auto & q : seqs_) {
        for (int il = 0; il < model_.cfg.n_layer; ++il) {
            if (model_.layers[il].swa) {
                b += (q->swa_k[il].n + q->swa_v[il].n) * sizeof(half);
            } else {
                b += q->full_k[il].mapped() + q->full_v[il].mapped();
                if (kv_bnkv()) {
                    if (kv_bnkv_zh()) b += q->full_k_qh[il].mapped() + q->full_v_qh[il].mapped();
                    b += q->full_k_sc[il].mapped() + q->full_v_sc[il].mapped();
                    b += (q->bnkv_cache_k[il].n + q->bnkv_cache_v[il].n) * sizeof(half);
                    b += (q->bnkv_cache_tag[il].n + q->bnkv_cache_stamp[il].n) * sizeof(int32_t);
                    b += (q->bnkv_mu_k[il].n + q->bnkv_mu_v[il].n) * sizeof(float);
                }
            }
        }
    }
    if (rank1_) b += rank1_->kv_bytes_mapped();
    return b;
}

int MuseEngine::current_slot() const {
    for (size_t i = 0; i < seqs_.size(); ++i)
        if (seqs_[i].get() == cur_) return (int) i;
    return 0;
}

void MuseEngine::select_here(int slot) {
    cur_ = seqs_.at(slot).get();
}

void MuseEngine::select(int slot) {
    select_here(slot);
    if (rank1_) rank1_->select_here(slot);
    if (dflash_ && dflash_->loaded()) dflash_->select(slot);
}

void MuseEngine::reset_here() {
    DeviceScope ds(dev_);
    cur_->history.clear();
    cur_->ckpts.clear();
    cur_->pending_T = 0;
    if (kv_bnkv()) {
        const MuseConfig & c = model_.lc;
        for (int il = 0; il < c.n_layer; ++il) {
            if (model_.layers[il].swa) continue;
            cur_->bnkv[il].mu_frozen = false;
            bnkv_layer_reset(cur_->bnkv[il], c.n_head_kv, c.head_dim, st_);
        }
    }
    if (cur_->ctx_mapped > kCtxBaseline) map_ctx(std::min(opt_.max_ctx, kCtxBaseline));
}

void MuseEngine::reset() {
    reset_here();
    if (rank1_) rank1_->reset_here();
    if (dflash_ && dflash_->loaded()) dflash_->restart(0);
}

void MuseEngine::checkpoint_here() {
    DeviceScope ds(dev_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    const int p = (int) cur_->history.size();
    const int keep = std::min(p, model_.cfg.n_swa);
    const int Hkv = model_.lc.n_head_kv, D = model_.lc.head_dim;
    const size_t row_halves = (size_t) Hkv * kv_row_halves(D);

    Checkpoint * dst = nullptr;
    for (auto & ck : cur_->ckpts)
        if (ck.pos == p) { dst = &ck; break; }
    if (!dst) {
        if ((int) cur_->ckpts.size() < kMaxCheckpoints) {
            cur_->ckpts.emplace_back();
            dst = &cur_->ckpts.back();
        } else {
            // Keep the earliest checkpoint pinned (shared system prompt), evict oldest among the rest
            auto best = cur_->ckpts.begin();
            uint64_t min_age = UINT64_MAX;
            int min_pos = INT32_MAX;
            for (const auto & ck : cur_->ckpts) min_pos = std::min(min_pos, ck.pos);
            for (auto it = cur_->ckpts.begin(); it != cur_->ckpts.end(); ++it) {
                if (it->pos == min_pos && cur_->ckpts.size() > 1) continue;
                if (it->age < min_age) { min_age = it->age; best = it; }
            }
            dst = &(*best);
        }
    }
    dst->pos = p;
    dst->age = ++ckpt_age_;
    dst->keep = keep;
    const int n_swa_layers = model_.cfg.n_swa_layers();
    dst->swa_kv.resize((size_t) n_swa_layers * 2 * keep * row_halves);
    if (keep > 0) {
        const int start_pos = p - keep;
        const int c0 = start_pos % ring_;
        const int n1 = std::min(keep, ring_ - c0);
        const int n2 = keep - n1;
        size_t off = 0;
        for (int il = 0; il < model_.cfg.n_layer; ++il) {
            if (!model_.layers[il].swa) continue;
            for (int kv = 0; kv < 2; ++kv) {
                const half * src = kv == 0 ? cur_->swa_k[il].p : cur_->swa_v[il].p;
                CUDA_CHECK(cudaMemcpy(dst->swa_kv.data() + off, src + (size_t) c0 * row_halves,
                                      (size_t) n1 * row_halves * sizeof(half), cudaMemcpyDeviceToHost));
                if (n2 > 0)
                    CUDA_CHECK(cudaMemcpy(dst->swa_kv.data() + off + (size_t) n1 * row_halves, src,
                                          (size_t) n2 * row_halves * sizeof(half), cudaMemcpyDeviceToHost));
                off += (size_t) keep * row_halves;
            }
        }
    }
}

void MuseEngine::checkpoint() {
    checkpoint_here();
    if (rank1_) rank1_->checkpoint_here();
}

int MuseEngine::rollback_here(int max_pos) {
    DeviceScope ds(dev_);
    if (max_pos >= (int) cur_->history.size()) return (int) cur_->history.size();
    // Find the latest checkpoint with pos <= max_pos
    const Checkpoint * best = nullptr;
    for (const auto & ck : cur_->ckpts)
        if (ck.pos <= max_pos && (!best || ck.pos > best->pos)) best = &ck;
    if (!best) {
        reset_here();
        return 0;
    }
    const int p = best->pos;
    const int keep = best->keep;
    const int Hkv = model_.lc.n_head_kv, D = model_.lc.head_dim;
    const size_t row_halves = (size_t) Hkv * kv_row_halves(D);
    if (keep > 0) {
        const int start_pos = p - keep;
        const int c0 = start_pos % ring_;
        const int n1 = std::min(keep, ring_ - c0);
        const int n2 = keep - n1;
        size_t off = 0;
        for (int il = 0; il < model_.cfg.n_layer; ++il) {
            if (!model_.layers[il].swa) continue;
            for (int kv = 0; kv < 2; ++kv) {
                half * dst = kv == 0 ? cur_->swa_k[il].p : cur_->swa_v[il].p;
                CUDA_CHECK(cudaMemcpy(dst + (size_t) c0 * row_halves, best->swa_kv.data() + off,
                                      (size_t) n1 * row_halves * sizeof(half), cudaMemcpyHostToDevice));
                if (n2 > 0)
                    CUDA_CHECK(cudaMemcpy(dst, best->swa_kv.data() + off + (size_t) n1 * row_halves,
                                          (size_t) n2 * row_halves * sizeof(half), cudaMemcpyHostToDevice));
                off += (size_t) keep * row_halves;
            }
        }
    }
    cur_->history.resize(p);
    cur_->pending_T = 0;
    if (kv_bnkv()) {
        const MuseConfig & c = model_.lc;
        for (int il = 0; il < c.n_layer; ++il) {
            if (model_.layers[il].swa) continue;
            // Preserve mu_k/mu_v and mu_frozen so [0..p) stays consistent with mu; reset cache tags/stamps.
            bnkv_cache_reset(cur_->bnkv[il], c.n_head_kv, st_);
        }
    }
    // Remove checkpoints beyond p
    cur_->ckpts.erase(
        std::remove_if(cur_->ckpts.begin(), cur_->ckpts.end(), [&](const Checkpoint & ck) { return ck.pos > p; }),
        cur_->ckpts.end());
    return p;
}

int MuseEngine::rollback(int max_pos) {
    const int r = rollback_here(max_pos);
    if (rank1_) rank1_->rollback_here(max_pos);
    if (dflash_ && dflash_->loaded()) dflash_->restart(r);
    return r;
}

int MuseEngine::reusable(const std::vector<int32_t> & prompt) const {
    const auto & h = cur_->history;
    size_t common = 0;
    const size_t lim = std::min(h.size(), prompt.size());
    while (common < lim && h[common] == prompt[common]) ++common;
    if (common == h.size()) return (int) common;
    int best = 0;
    for (const auto & ck : cur_->ckpts)
        if (ck.pos <= (int) common && ck.pos > best) best = ck.pos;
    return best;
}

void MuseEngine::commit_here(int c) {
    if (!cur_->pending_T) return;
    if (c < 0 || c > cur_->pending_T) throw std::runtime_error("muse: commit count out of range");
    const int drop = cur_->pending_T - c;
    if (drop > 0) cur_->history.resize(cur_->history.size() - (size_t) drop);
    cur_->pending_T = 0;
}

void MuseEngine::commit(int c) {
    commit_here(c);
    if (rank1_) rank1_->commit_here(c);
}

// ------------------------------------------------------------------------------------------------ TP All-Reduce
void MuseEngine::tp_send(const float * buf, int rows, int point, int il) {
    const int par = il & 1;
    const size_t n = (size_t) rows * model_.cfg.n_embd;
    if (tp_p2p_) {
        if (tp_f16_) {
            static const bool p2p_direct = !getenv("BNK_MUSE_P2P_DIRECT") || atoi(getenv("BNK_MUSE_P2P_DIRECT")) != 0;
            if (p2p_direct) {
                muse_f32_to_f16_v(buf, peer_->tp_d16_[point][par].p, (int64_t) n, st_);
            } else {
                muse_f32_to_f16_v(buf, tp_mine_d16_.p, (int64_t) n, st_);
                CUDA_CHECK(cudaMemcpyAsync(peer_->tp_d16_[point][par].p, tp_mine_d16_.p, n * sizeof(half),
                                           cudaMemcpyDeviceToDevice, st_));
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(peer_->tp_d_[point][par].p, buf, n * sizeof(float), cudaMemcpyDeviceToDevice,
                                       st_));
        }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(tp_h_[point][par], buf, n * sizeof(float), cudaMemcpyDeviceToHost, st_));
    }
    CUDA_CHECK(cudaEventRecord(tp_ev_[point][il], st_));
}

void MuseEngine::tp_wait_peer(int rows, int point, int il, const float *& peer_f32, const half *& peer_f16) {
    const int par = il & 1;
    const size_t n = (size_t) rows * model_.cfg.n_embd;
    CUDA_CHECK(cudaStreamWaitEvent(st_, peer_->tp_ev_[point][il], 0));
    if (tp_p2p_) {
        if (tp_f16_) {
            peer_f32 = nullptr;
            peer_f16 = tp_d16_[point][par].p;
        } else {
            peer_f32 = tp_d_[point][par].p;
            peer_f16 = nullptr;
        }
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(tp_tmp_.p, peer_->tp_h_[point][par], n * sizeof(float), cudaMemcpyHostToDevice, st_));
    peer_f32 = tp_tmp_.p;
    peer_f16 = nullptr;
}

void MuseEngine::pf_gemm_tp_send(const QMat & W, const half * X, int K, int N, int point, int il, float * f32_dst) {
    const int E = model_.cfg.n_embd;
    if (!tp()) {
        gemm_.run_h(W, X, K, N, f32_dst, E);
        return;
    }
    const int par = il & 1;
    const size_t n = (size_t) N * E;
    if (tp_p2p_) {
        static const bool overlap = !getenv("BNK_MUSE_PF_OVERLAP") || atoi(getenv("BNK_MUSE_PF_OVERLAP")) != 0;
        half * dst_local = tp_pfd_[point][par].p;
        half * dst_peer = peer_->tp_peer16_d_[point][par].p;
        if (overlap && N >= 256 && (size_t) W.rows * W.cols <= gemm_.wcap()) {
            const half * w16 = gemm_.prepare_w(W);
            const int ns = N >= 1024 ? 4 : 2;
            const int chunk = ((N + ns - 1) / ns + 7) / 8 * 8;
            for (int s = 0; s < ns; ++s) {
                const int r0 = s * chunk;
                const int len = std::min(chunk, N - r0);
                if (len <= 0) break;
                gemm_.raw_f16(w16, E, K, X + (size_t) r0 * K, K, len, dst_local + (size_t) r0 * E, E, 0.f);
                CUDA_CHECK(cudaEventRecord(tp_slice_ev_[point][par][s], st_));
                CUDA_CHECK(cudaStreamWaitEvent(st_side_, tp_slice_ev_[point][par][s], 0));
                CUDA_CHECK(cudaMemcpyPeerAsync(dst_peer + (size_t) r0 * E, peer_->dev_, dst_local + (size_t) r0 * E,
                                               dev_, (size_t) len * E * sizeof(half), st_side_));
            }
            CUDA_CHECK(cudaEventRecord(tp_pfev_[point][il], st_side_));
        } else {
            gemm_.run_h_f16(W, X, K, N, dst_local, E);
            CUDA_CHECK(cudaMemcpyPeerAsync(dst_peer, peer_->dev_, dst_local, dev_, n * sizeof(half), st_));
            CUDA_CHECK(cudaEventRecord(tp_pfev_[point][il], st_));
        }
    } else {
        gemm_.run_h_f16(W, X, K, N, tp_mine16_.p, E);
        CUDA_CHECK(cudaMemcpyAsync(tp_pfh_[point][par], tp_mine16_.p, n * sizeof(half), cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaEventRecord(tp_pfev_[point][il], st_));
    }
}

void MuseEngine::tp_pf_wait_peer(int rows, int point, int il, const half *& a16, const half *& b16) {
    const int par = il & 1;
    const size_t n = (size_t) rows * model_.cfg.n_embd;
    CUDA_CHECK(cudaStreamWaitEvent(st_, peer_->tp_pfev_[point][il], 0));
    if (tp_p2p_) {
        a16 = tp_pfd_[point][par].p;
        b16 = tp_peer16_d_[point][par].p;
    } else {
        CUDA_CHECK(cudaMemcpyAsync(tp_peer16_.p, peer_->tp_pfh_[point][par], n * sizeof(half), cudaMemcpyHostToDevice, st_));
        a16 = tp_mine16_.p;
        b16 = tp_peer16_.p;
    }
}

// ------------------------------------------------------------------------------------------------ Decode Forward
void MuseEngine::fwd_in(int T) {
    const MuseConfig & c = model_.cfg;
    CUDA_CHECK(cudaMemcpyAsync(d_par_, h_par_, wins_.size() * sizeof(WinParams), cudaMemcpyHostToDevice, st_));
    dequant_gather(model_.tok_embd, h_tok_, T, res_, st_);
    // Fused: scaleless RMSNorm on res_ + layer-0 attn_norm + ActQ8
    muse_embd_norm_pre_q(res_, model_.layers[0].attn_norm, xn_, T, c.n_embd, c.rms_eps, act_, st_);
}

void MuseEngine::layer_attn(int il, int T) {
    const MuseConfig & c = model_.lc;
    const MuseLayer & L = model_.layers[il];
    const int E = c.n_embd, H = c.n_head, Hkv = c.n_head_kv, D = c.head_dim;

    // xn_ / act_ already hold attn_norm(res_) from fwd_in (il==0) or previous layer_post_ffn (il>0)
    if (side_) {
        CUDA_CHECK(cudaEventRecord(ev_fork_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(st_side_, ev_fork_, 0));
        if (L.wkv.valid())
            gemv(L.wkv, &act_, xn_, E, T, k_, Hkv * D, false, st_side_, GemvSplit{Hkv * D, v_, (int64_t) Hkv * D});
        else {
            gemv(L.wk, &act_, xn_, E, T, k_, Hkv * D, false, st_side_);
            gemv(L.wv, &act_, xn_, E, T, v_, Hkv * D, false, st_side_);
        }
    }
    if (L.wq_gate.valid())
        gemv(L.wq_gate, &act_, xn_, E, T, q_, H * D, false, st_, GemvSplit{H * D, gate_, (int64_t) H * D});
    else {
        gemv(L.wq, &act_, xn_, E, T, q_, H * D, false, st_);
        gemv(L.wgate, &act_, xn_, E, T, gate_, H * D, false, st_);
    }
    if (side_) {
        CUDA_CHECK(cudaEventRecord(ev_join_, st_side_));
        CUDA_CHECK(cudaStreamWaitEvent(st_, ev_join_, 0));
    } else {
        if (L.wkv.valid())
            gemv(L.wkv, &act_, xn_, E, T, k_, Hkv * D, false, st_, GemvSplit{Hkv * D, v_, (int64_t) Hkv * D});
        else {
            gemv(L.wk, &act_, xn_, E, T, k_, Hkv * D, false, st_);
            gemv(L.wv, &act_, xn_, E, T, v_, Hkv * D, false, st_);
        }
    }

    const float kq_scale = 1.f / sqrtf((float) D);
    const int win = L.swa ? c.n_swa : 0;
    const int ring = L.swa ? ring_ : 0;
    const bool wo_quant = !is_float_format(L.wo.type);
    if (wo_quant) {
        act_.T = T;
        act_.cols = act_.cols_pad = H * D;
    }
    for (size_t wi = 0; wi < wins_.size(); ++wi) {
        const Win & w = wins_[wi];
        const int * pos0 = &d_par_[wi].pos0;
        const size_t r = (size_t) w.r0;
        if (!L.swa && kv_bnkv()) {
            const BnkvLayerBuf & lb = w.q->bnkv[il];
            muse_qk_norm_only(q_.p + r * H * D, k_.p + r * Hkv * D, L.q_norm, L.k_norm, w.T, H, Hkv, D, c.rms_eps, st_);
            bnkv_store_kv(k_.p + r * Hkv * D, v_.p + r * Hkv * D, lb, w.T, Hkv, D, pos0, 0, st_);
            bnkv_attn_decode(q_.p + r * H * D, lb, gate_.p + r * H * D, wo_quant ? nullptr : (attn_o_.p + r * H * D),
                             w.T, H, Hkv, D, pos0, 0, kq_scale, bnkv_sc_, st_, wo_quant ? &act_ : nullptr, w.r0);
        } else {
            half * kc = kc_ptr(w.q, il);
            half * vc = vc_ptr(w.q, il);
            muse_qk_norm_rope_kv(q_.p + r * H * D, k_.p + r * Hkv * D, v_.p + r * Hkv * D, L.q_norm, L.k_norm, kc, vc,
                                 w.T, H, Hkv, D, c.n_rot, c.rope_base, pos0, ring, L.swa, c.rms_eps, st_);
            // When L.wo is quantized, fuse ActQ8 directly into combine and skip writing attn_o_
            muse_attn_decode(q_.p + r * H * D, kc, vc, gate_.p + r * H * D, wo_quant ? nullptr : (attn_o_.p + r * H * D),
                             w.T, H, Hkv, D, pos0, win, ring, kq_scale, attn_scratch_, st_, wo_quant ? &act_ : nullptr,
                             w.r0);
            if (!L.swa && kv_xray_enabled() && tp_rank_ == 0) {
                kv_xray_capture("muse", il, tp_rank_, H, Hkv, D, 0, w.pos0, w.T, q_.p + r * H * D, (int64_t) H * D, kc, vc,
                                nullptr, nullptr, 0, nullptr, 0, nullptr, 0, 0, st_);
            }
        }
    }

    if (wo_quant) gemv(L.wo, &act_, nullptr, 0, T, out_, E, false, st_);
    else gemv(L.wo, nullptr, attn_o_, H * D, T, out_, E, false, st_);
}

void MuseEngine::layer_post_attn(int il, int T, const float * peer_f32, const half * peer_f16) {
    const MuseConfig & c = model_.lc;
    const MuseLayer & L = model_.layers[il];
    // Fused: TP add + post_attention_norm(1e-8) + residual add + ffn_norm(1e-5) + ActQ8
    muse_tp_post_pre_norm_q(res_, out_, peer_f32, peer_f16, L.attn_post_norm, L.ffn_norm, xn_, T, c.n_embd,
                            c.post_norm_eps, c.rms_eps, &act_, st_);
}

void MuseEngine::layer_ffn(int il, int T) {
    const MuseConfig & c = model_.lc;
    const MuseLayer & L = model_.layers[il];
    const int E = c.n_embd, FF = c.n_ff;

    // xn_ / act_ already hold ffn_norm(res_) from layer_post_attn
    if (L.gu.valid())
        gemv(L.gu, &act_, xn_, E, T, sg_, FF, false, st_, GemvSplit{FF, su_, FF});
    else {
        gemv(L.gate, &act_, xn_, E, T, sg_, FF, false, st_);
        gemv(L.up, &act_, xn_, E, T, su_, FF, false, st_);
    }
    if (is_float_format(L.down.type)) {
        silu_mul(sg_, su_, sg_, (int64_t) T * FF, st_);
        gemv(L.down, nullptr, sg_, FF, T, ffn_out_, E, false, st_);
    } else {
        quantize_act_silu_mul(sg_, su_, FF, T, FF, act_, st_);
        gemv(L.down, &act_, nullptr, 0, T, ffn_out_, E, false, st_);
    }
}

void MuseEngine::layer_post_ffn(int il, int T, const float * peer_f32, const half * peer_f16) {
    const MuseConfig & c = model_.lc;
    const MuseLayer & L = model_.layers[il];
    const float * next_w = (il + 1 < c.n_layer) ? model_.layers[il + 1].attn_norm : model_.output_norm;
    // Fused: TP add + post_ffw_norm(1e-8) + residual add + next attn_norm / output_norm (1e-5) + ActQ8
    muse_tp_post_pre_norm_q(res_, ffn_out_, peer_f32, peer_f16, L.ffn_post_norm, next_w, xn_, T, c.n_embd,
                            c.post_norm_eps, c.rms_eps, &act_, st_);
    // DFlash2 tap on GPU 0: accumulate fc_i @ res_ (post-FFN residual) without disturbing act_
    if (tp_rank_ == 0 && dflash_ && dflash_->loaded()) {
        const int ti = dflash_->tap_index(il);
        if (ti >= 0) {
            quantize_act(res_, c.n_embd, T, c.n_embd, tap_act_, st_);
            gemv(dflash_->fc(ti), &tap_act_, res_, c.n_embd, T, tap_acc_, c.n_embd, ti > 0, st_);
        }
    }
}

void MuseEngine::head_local(int T) {
    const MuseConfig & c = model_.lc;
    const int64_t ldy = tp_rank_ == 0 ? (int64_t) model_.cfg.n_vocab : (int64_t) c.vocab_n;
    // xn_ / act_ already hold output_norm(res_) from last layer_post_ffn (or pf_out)
    gemv(model_.output, &act_, xn_, c.n_embd, T, logits_, ldy, false, st_);
    muse_logit_scale_softcap_2d(logits_, T, c.vocab_n, ldy, c.logit_scale, c.softcap, st_);
    if (tp_rank_ != 0) {
        if (tp_p2p_) {
            const int64_t V = model_.cfg.n_vocab;
            CUDA_CHECK(cudaMemcpy2DAsync(peer_->logits_.p + c.vocab0, (size_t) V * sizeof(float), logits_.p,
                                         (size_t) c.vocab_n * sizeof(float), (size_t) c.vocab_n * sizeof(float), T,
                                         cudaMemcpyDeviceToDevice, st_));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(head_h_, logits_.p, (size_t) T * c.vocab_n * sizeof(float),
                                       cudaMemcpyDeviceToHost, st_));
        }
        CUDA_CHECK(cudaEventRecord(tp_head_ev_, st_));
    }
}

void MuseEngine::head_gather_peer(int T) {
    const MuseConfig & pc = peer_->model_.lc;
    CUDA_CHECK(cudaStreamWaitEvent(st_, peer_->tp_head_ev_, 0));
    if (!tp_p2p_) {
        const int64_t V = model_.cfg.n_vocab;
        CUDA_CHECK(cudaMemcpy2DAsync(logits_.p + pc.vocab0, (size_t) V * sizeof(float), peer_->head_h_,
                                     (size_t) pc.vocab_n * sizeof(float), (size_t) pc.vocab_n * sizeof(float), T,
                                     cudaMemcpyHostToDevice, st_));
    }
}

void MuseEngine::enqueue_forward(int T) {
    const MuseConfig & c = model_.cfg;
    fwd_in(T);
    for (int il = 0; il < c.n_layer; ++il) {
        layer_attn(il, T);
        layer_post_attn(il, T, nullptr, nullptr);
        layer_ffn(il, T);
        layer_post_ffn(il, T, nullptr, nullptr);
        if (head_->dump_all) {
            auto & dl = head_->dumped_layers;
            dl.resize(c.n_layer);
            dl[il].resize((size_t) T * c.n_embd);
            CUDA_CHECK(cudaMemcpyAsync(dl[il].data(), res_.p, dl[il].size() * sizeof(float), cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaStreamSynchronize(st_));
        }
    }
    head_local(T);
}

void MuseEngine::tp_enqueue_forward(int T) {
    MuseEngine * rk[2] = {this, peer_};
    const MuseConfig & c = model_.cfg;
    for (MuseEngine * r : rk) {
        DeviceScope ds(r->dev_);
        r->fwd_in(T);
    }
    for (int il = 0; il < c.n_layer; ++il) {
        for (MuseEngine * r : rk) {
            DeviceScope ds(r->dev_);
            r->layer_attn(il, T);
            r->tp_send(r->out_, T, 0, il);
        }
        for (MuseEngine * r : rk) {
            DeviceScope ds(r->dev_);
            const float * pf32 = nullptr;
            const half * pf16 = nullptr;
            r->tp_wait_peer(T, 0, il, pf32, pf16);
            r->layer_post_attn(il, T, pf32, pf16);
            r->layer_ffn(il, T);
            r->tp_send(r->ffn_out_, T, 1, il);
        }
        for (MuseEngine * r : rk) {
            DeviceScope ds(r->dev_);
            const float * pf32 = nullptr;
            const half * pf16 = nullptr;
            r->tp_wait_peer(T, 1, il, pf32, pf16);
            r->layer_post_ffn(il, T, pf32, pf16);
        }
        if (head_->dump_all) {
            DeviceScope ds(dev_);
            auto & dl = head_->dumped_layers;
            dl.resize(c.n_layer);
            dl[il].resize((size_t) T * c.n_embd);
            CUDA_CHECK(cudaMemcpyAsync(dl[il].data(), res_.p, dl[il].size() * sizeof(float), cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaStreamSynchronize(st_));
        }
    }
    for (MuseEngine * r : rk) {
        DeviceScope ds(r->dev_);
        r->head_local(T);
    }
    {
        DeviceScope ds(dev_);
        head_gather_peer(T);
    }
}

void MuseEngine::fwd_prepare(const std::vector<BatchWin> & batch) {
    DeviceScope ds(dev_);
    Seq * keep = cur_;
    int R = 0;
    for (const auto & b : batch) {
        if (b.T < 1) throw std::runtime_error("muse forward: bad window");
        R += b.T;
    }
    if (R > kMaxWindowDense) throw std::runtime_error("muse forward: window exceeds kMaxWindowDense");
    wins_.clear();
    ++seq_;
    std::vector<int> key{(int) batch.size()};
    for (const auto & b : batch) {
        Seq * q = seqs_.at(b.slot).get();
        if (q->pending_T) throw std::runtime_error("muse forward: previous verify window not committed");
        for (const Win & w : wins_)
            if (w.q == q) throw std::runtime_error("muse forward: duplicate slot in batch");
        cur_ = q;
        if (!q->used) { q->used = true; reset_here(); }
        if ((int) q->history.size() + b.T > opt_.max_ctx) { cur_ = keep; throw std::runtime_error("muse: context full"); }
        ensure_ctx_here((int) q->history.size() + b.T + kMaxWindowDense);
        if (kv_bnkv() && (int) q->history.size() >= kBnkvMeanWarmup) {
            const MuseConfig & c = model_.lc;
            for (int il = 0; il < c.n_layer; ++il) {
                if (model_.layers[il].swa || q->bnkv[il].mu_frozen) continue;
                bnkv_freeze_mean_and_repack(q->bnkv[il], c.n_head_kv, c.head_dim, kBnkvSinks, kBnkvMeanWarmup,
                                            (int) q->history.size(), st_);
                q->bnkv[il].mu_frozen = true;
            }
        }
        const int r0 = wins_.empty() ? 0 : wins_.back().r0 + wins_.back().T;
        wins_.push_back(Win{q, r0, b.T, (int) q->history.size(), b.commit_all});
        q->history.insert(q->history.end(), b.tokens, b.tokens + b.T);
        q->pending_T = b.commit_all ? 0 : b.T;
        q->last_r0 = r0;
        for (int j = 0; j < b.T; ++j) {
            if (is_image_id(b.tokens[j]))
                throw std::runtime_error("muse forward: image tokens must be processed via prefill()");
            h_tok_[r0 + j] = b.tokens[j];
        }
        h_par_[wins_.size() - 1] = WinParams{wins_.back().pos0, b.T, seq_, 0};
        key.insert(key.end(), {b.slot, b.T});
    }
    cur_ = keep;
    last_T = R;

    if (tp_rank_ == 0) {
        fwd_graph_ = opt_.use_graphs && !head_->dump_all;
        fwd_exec_ = nullptr;
        if (fwd_graph_) {
            auto it = fwd_graphs_.find(key);
            if (it != fwd_graphs_.end()) {
                it->second.used = ++fwd_graph_age_;
                fwd_exec_ = it->second.exec;
            } else {
                if ((int) fwd_graphs_.size() >= kMaxFwdGraphs) {
                    auto oldest = fwd_graphs_.begin();
                    for (auto j = fwd_graphs_.begin(); j != fwd_graphs_.end(); ++j)
                        if (j->second.used < oldest->second.used) oldest = j;
                    cudaGraphExecDestroy(oldest->second.exec);
                    graph_bytes_ -= std::min(graph_bytes_, oldest->second.bytes);
                    fwd_graphs_.erase(oldest);
                }
                // Warm up capture in one clean graph
                CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeRelaxed));
                if (tp()) {
                    CUDA_CHECK(cudaEventRecord(tp_fork_, st_));
                    {
                        DeviceScope d2(peer_->dev_);
                        CUDA_CHECK(cudaStreamWaitEvent(peer_->st_, tp_fork_, 0));
                    }
                    tp_enqueue_forward(R);
                    {
                        DeviceScope d2(peer_->dev_);
                        CUDA_CHECK(cudaEventRecord(peer_->tp_join_, peer_->st_));
                    }
                    CUDA_CHECK(cudaStreamWaitEvent(st_, peer_->tp_join_, 0));
                } else {
                    enqueue_forward(R);
                }
                cudaGraph_t g = nullptr;
                CUDA_CHECK(cudaStreamEndCapture(st_, &g));
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
                cudaGraphDestroy(g);
                fwd_graphs_[key] = FwdGraph{exec, ++fwd_graph_age_, kGraphBytesEst};
                graph_captures_++;
                graph_bytes_ += kGraphBytesEst;
                fwd_exec_ = exec;
            }
        }
    }
}

void MuseEngine::forward(const int32_t * tokens, int T, bool commit_all) {
    forward_batch({BatchWin{current_slot(), tokens, T, commit_all}});
}

void MuseEngine::forward_batch(const std::vector<BatchWin> & batch_in) {
    std::vector<BatchWin> batch = batch_in;
    std::sort(batch.begin(), batch.end(), [](const BatchWin & a, const BatchWin & b) { return a.slot < b.slot; });
    if (batch.empty() || batch.size() > (size_t) kMaxSlots) throw std::runtime_error("muse forward: bad batch");
    const double t0 = now_ms();
    if (tp()) peer_->fwd_prepare(batch);
    fwd_prepare(batch);

    DeviceScope ds(dev_);
    CUDA_CHECK(cudaEventRecord(ev_t0_, st_));
    if (fwd_exec_) {
        CUDA_CHECK(cudaGraphLaunch(fwd_exec_, st_));
    } else if (tp()) {
        CUDA_CHECK(cudaEventRecord(tp_fork_, st_));
        {
            DeviceScope d2(peer_->dev_);
            CUDA_CHECK(cudaStreamWaitEvent(peer_->st_, tp_fork_, 0));
        }
        tp_enqueue_forward(last_T);
        {
            DeviceScope d2(peer_->dev_);
            CUDA_CHECK(cudaEventRecord(peer_->tp_join_, peer_->st_));
        }
        CUDA_CHECK(cudaStreamWaitEvent(st_, peer_->tp_join_, 0));
    } else {
        enqueue_forward(last_T);
    }
    CUDA_CHECK(cudaEventRecord(ev_t1_, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_t0_, ev_t1_));
    gpu_ms_ += ms;
    gpu_forwards_++;
    times.total_ms += now_ms() - t0;
    times.calls++;
}

// ------------------------------------------------------------------------------------------------ Prefill
void MuseEngine::pf_in(const int32_t * tokens, int N) {
    if (N < 1 || N > pf_max_) throw std::runtime_error("muse prefill_chunk: bad size");
    if (cur_->pending_T) throw std::runtime_error("muse prefill_chunk: verify window pending");
    if ((int) cur_->history.size() + N > opt_.max_ctx) throw std::runtime_error("muse prefill_chunk: context full");
    const int pos0 = (int) cur_->history.size();
    cur_->history.insert(cur_->history.end(), tokens, tokens + N);
    *h_par_ = WinParams{pos0, N, ++seq_, 0};
    CUDA_CHECK(cudaMemcpyAsync(d_par_, h_par_, sizeof(WinParams), cudaMemcpyHostToDevice, st_));
    bool has_img = false;
    for (int j = 0; j < N; ++j) if (is_image_id(tokens[j])) { has_img = true; break; }
    const int32_t * tok_src = tokens;
    if (has_img) {
        if (!head_->images()) throw std::runtime_error("muse: prompt contains images but no vision encoder is loaded (--mmproj)");
        pf_tok_safe_.resize(N);
        for (int j = 0; j < N; ++j) pf_tok_safe_[j] = is_image_id(tokens[j]) ? 0 : tokens[j];
        tok_src = pf_tok_safe_.data();
    }
    CUDA_CHECK(cudaMemcpyAsync(pf_.tok.p, tok_src, (size_t) N * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
    dequant_gather(model_.tok_embd, pf_.tok, N, pf_.res, st_);
    // Muse-Glimmer applies scaleless embd_norm (RMSNorm 1e-5) to both text and vision embeddings (llama_model_muse_glimmer::graph).
    if (has_img) head_->images_->put_rows(cur_->history, pos0, N, pf_.res, st_);
    // Fused: scaleless RMSNorm on pf_.res + layer-0 attn_norm -> gemm_.xbuf() (FP16)
    muse_embd_norm_pre_f16(pf_.res, model_.layers[0].attn_norm, gemm_.xbuf(), N, model_.cfg.n_embd, model_.cfg.rms_eps,
                           st_);
}

void MuseEngine::pf_layer_attn(int il, int N) {
    const MuseConfig & c = model_.lc;
    const MuseLayer & L = model_.layers[il];
    const int E = c.n_embd, H = c.n_head, Hkv = c.n_head_kv, D = c.head_dim;
    const int pos0 = (int) cur_->history.size() - N;
    auto & p = pf_;

    // gemm_.xbuf() already holds FP16 attn_norm(p.res) from pf_in (il==0) or previous pf_layer_post_ffn (il>0).
    // Use stacked wq_gate [2*H*D, E] and wkv [2*Hkv*D, E] to halve xbuf HBM reads and avoid tiny M=128 wk/wv GEMMs.
    const bool use_qg = L.wq_gate.valid() && (size_t) L.wq_gate.rows * L.wq_gate.cols <= gemm_.wcap();
    float * q_ptr = p.qgate.p;
    float * gate_ptr = use_qg ? (p.qgate.p + H * D) : (p.qgate.p + (size_t) N * H * D);
    const int64_t ldq = use_qg ? (int64_t) (2 * H * D) : (int64_t) (H * D);
    const int64_t ldgate = ldq;
    if (use_qg) {
        gemm_.run_h(L.wq_gate, gemm_.xbuf(), E, N, p.qgate, ldq);
    } else {
        gemm_.run_h(L.wq, gemm_.xbuf(), E, N, q_ptr, H * D);
        gemm_.run_h(L.wgate, gemm_.xbuf(), E, N, gate_ptr, H * D);
    }

    const bool bnkv_global = !L.swa && kv_bnkv();
    const bool use_wkv = !bnkv_global && L.wkv.valid() && (size_t) L.wkv.rows * L.wkv.cols <= gemm_.wcap();
    float * k_ptr = p.kv.p;
    float * v_ptr = use_wkv ? (p.kv.p + Hkv * D) : (p.kv.p + (size_t) N * Hkv * D);
    const int64_t ldkv = use_wkv ? (int64_t) (2 * Hkv * D) : (int64_t) (Hkv * D);
    if (use_wkv) {
        gemm_.run_h(L.wkv, gemm_.xbuf(), E, N, p.kv, ldkv);
    } else {
        gemm_.run_h(L.wk, gemm_.xbuf(), E, N, k_ptr, Hkv * D);
        gemm_.run_h(L.wv, gemm_.xbuf(), E, N, v_ptr, Hkv * D);
    }

    if (bnkv_global) {
        BnkvLayerBuf & lb = cur_->bnkv[il];
        muse_qk_norm_only(q_ptr, k_ptr, L.q_norm, L.k_norm, N, H, Hkv, D, c.rms_eps, st_, ldq, Hkv * D);
        if (lb.needs_dequant_prefill() && !lb.mu_frozen && pos0 == 0 && N >= kBnkvMeanWarmup) {
            bnkv_freeze_from_f32(q_ptr, k_ptr, v_ptr, lb, H, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, st_, ldq);
            lb.mu_frozen = true;
        }
        bnkv_store_kv(k_ptr, v_ptr, lb, N, Hkv, D, nullptr, pos0, st_);
        if (!lb.mu_frozen && pos0 + N >= kBnkvMeanWarmup) {
            bnkv_freeze_mean_and_repack(lb, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, pos0 + N, st_);
            lb.mu_frozen = true;
        }
        if (lb.zero_host() && lb.mu_frozen && N >= 64) {
            bnkv_prefill_pin_salient(q_ptr, k_ptr, v_ptr, lb, N, H, Hkv, D, pos0, 1.f / sqrtf((float) D), false,
                                     bnkv_sc_.sal_scratch, st_, ldq);
        }
        if (lb.needs_dequant_prefill()) { lb.pf_k = k_ptr; lb.pf_v = v_ptr; lb.pf_pos0 = pos0; lb.pf_n = N; lb.pf_ldk = 0; lb.pf_ldv = 0; }
        muse_attn_prefill_staged(q_ptr, lb.host_k, lb.host_v, p.stage_k, p.stage_v, p.acc_o, p.acc_ml, p.tile_o,
                                 p.tile_ml, gate_ptr, N, H, Hkv, D, pos0, 1.f / sqrtf((float) D), st_, gemm_.xbuf(),
                                 &lb, ldq, ldgate);
        lb.pf_k = nullptr; lb.pf_v = nullptr; lb.pf_n = 0;
    } else {
        half * kc = kc_ptr(cur_, il);
        half * vc = vc_ptr(cur_, il);
        const int win = L.swa ? c.n_swa : 0;
        const int ring = L.swa ? ring_ : 0;
        muse_qk_norm_rope_kv(q_ptr, k_ptr, v_ptr, L.q_norm, L.k_norm, kc, vc, N, H, Hkv, D, c.n_rot, c.rope_base,
                             &d_par_->pos0, ring, L.swa, c.rms_eps, st_, ldq, ldkv, ldkv);
        // Reuse idle p.sgu (163 MB) as split-K scratch for wave-balanced follow-ups; write FP16 straight to gemm_.xbuf()
        muse_attn_prefill(q_ptr, kc, vc, gate_ptr, nullptr, N, H, Hkv, D, pos0, win, ring, 1.f / sqrtf((float) D), st_,
                          gemm_.xbuf(), p.sgu.p, p.sgu.n, ldq, ldgate);
    }
    pf_gemm_tp_send(L.wo, gemm_.xbuf(), H * D, N, 0, il, p.out.p);
}

void MuseEngine::pf_layer_post_attn(int il, int N, const half * a16, const half * b16) {
    const MuseConfig & c = model_.lc;
    const MuseLayer & L = model_.layers[il];
    muse_pf_post_pre_norm_f16(pf_.res, pf_.out, a16, b16, L.attn_post_norm, L.ffn_norm, gemm_.xbuf(), N, c.n_embd,
                              c.post_norm_eps, c.rms_eps, st_);
}

void MuseEngine::pf_layer_ffn(int il, int N) {
    const MuseConfig & c = model_.lc;
    const MuseLayer & L = model_.layers[il];
    const int E = c.n_embd, FF = c.n_ff;
    auto & p = pf_;
    static const bool f16_gu = !getenv("BNK_MUSE_PF_F16_GU") || atoi(getenv("BNK_MUSE_PF_F16_GU")) != 0;

    // gemm_.xbuf() already holds FP16 ffn_norm(p.res) from pf_layer_post_attn
    if (L.gu.valid() && (size_t) L.gu.rows * L.gu.cols <= gemm_.wcap()) {
        if (f16_gu) {
            half * sgu16 = (half *) p.sgu.p;
            gemm_.run_h_f16(L.gu, gemm_.xbuf(), E, N, sgu16, 2 * FF);
            muse_swiglu_strided_h16(sgu16, gemm_.xbuf(), N, FF, st_);
        } else {
            gemm_.run_h(L.gu, gemm_.xbuf(), E, N, p.sgu, 2 * FF);
            muse_swiglu_strided_f16(p.sgu, gemm_.xbuf(), N, FF, st_);
        }
    } else {
        float * sg = p.sgu.p;
        float * su = p.sgu.p + (size_t) N * FF;
        gemm_.run_h(L.gate, gemm_.xbuf(), E, N, sg, FF);
        gemm_.run_h(L.up, gemm_.xbuf(), E, N, su, FF);
        silu_mul(sg, su, sg, (int64_t) N * FF, st_);
        f32_to_f16(sg, gemm_.xbuf(), (int64_t) N * FF, st_);
    }
    pf_gemm_tp_send(L.down, gemm_.xbuf(), FF, N, 1, il, p.ffn_out.p);
}

void MuseEngine::pf_layer_post_ffn(int il, int N, const half * a16, const half * b16, bool want_tap) {
    const MuseConfig & c = model_.lc;
    const MuseLayer & L = model_.layers[il];
    const float * next_w = (il + 1 < c.n_layer) ? model_.layers[il + 1].attn_norm : nullptr;
    const int ti = (want_tap && tp_rank_ == 0 && dflash_ && dflash_->loaded()) ? dflash_->tap_index(il) : -1;
    if (ti >= 0) {
        muse_pf_post_pre_norm_f16(pf_.res, pf_.ffn_out, a16, b16, L.ffn_post_norm, nullptr, nullptr, N, c.n_embd,
                                  c.post_norm_eps, c.rms_eps, st_);
        gemm_.run(dflash_->fc(ti), pf_.res, c.n_embd, N, pf_tap_acc_, c.n_embd, ti > 0);
        if (next_w) muse_rmsnorm_f16(pf_.res, next_w, gemm_.xbuf(), N, c.n_embd, c.rms_eps, st_);
    } else {
        half * next_y16 = next_w ? gemm_.xbuf() : nullptr;
        muse_pf_post_pre_norm_f16(pf_.res, pf_.ffn_out, a16, b16, L.ffn_post_norm, next_w, next_y16, N, c.n_embd,
                                  c.post_norm_eps, c.rms_eps, st_);
    }
}

void MuseEngine::pf_out(int N) {
    const MuseConfig & c = model_.cfg;
    const int E = c.n_embd;
    CUDA_CHECK(cudaMemcpyAsync(res_.p, pf_.res.p + (size_t) (N - 1) * E, (size_t) E * sizeof(float),
                               cudaMemcpyDeviceToDevice, st_));
    muse_rmsnorm_q(res_, model_.output_norm, xn_, 1, E, c.rms_eps, act_, st_);
    head_local(1);
    last_T = 1;
}

void MuseEngine::prefill_chunk(const int32_t * tokens, int N, bool want_tap, bool need_head) {
    const double t0 = now_ms();
    const MuseConfig & c = model_.cfg;
    const int pos0 = pos();
    if (tp()) {
        MuseEngine * rk[2] = {this, peer_};
        for (MuseEngine * r : rk) {
            DeviceScope ds(r->dev_);
            r->pf_in(tokens, N);
        }
        for (int il = 0; il < c.n_layer; ++il) {
            for (MuseEngine * r : rk) {
                DeviceScope ds(r->dev_);
                r->pf_layer_attn(il, N);
            }
            for (MuseEngine * r : rk) {
                DeviceScope ds(r->dev_);
                const half * a16 = nullptr, * b16 = nullptr;
                r->tp_pf_wait_peer(N, 0, il, a16, b16);
                r->pf_layer_post_attn(il, N, a16, b16);
                r->pf_layer_ffn(il, N);
            }
            for (MuseEngine * r : rk) {
                DeviceScope ds(r->dev_);
                const half * a16 = nullptr, * b16 = nullptr;
                r->tp_pf_wait_peer(N, 1, il, a16, b16);
                r->pf_layer_post_ffn(il, N, a16, b16, want_tap);
            }
        }
        if (need_head) {
            for (MuseEngine * r : rk) {
                DeviceScope ds(r->dev_);
                r->pf_out(N);
            }
            {
                DeviceScope ds(dev_);
                head_gather_peer(1);
            }
        }
        for (MuseEngine * r : rk) {
            DeviceScope ds(r->dev_);
            CUDA_CHECK(cudaStreamSynchronize(r->st_));
            r->pf_tokens_ += N;
        }
    } else {
        DeviceScope ds(dev_);
        pf_in(tokens, N);
        for (int il = 0; il < c.n_layer; ++il) {
            pf_layer_attn(il, N);
            pf_layer_post_attn(il, N, nullptr, nullptr);
            pf_layer_ffn(il, N);
            pf_layer_post_ffn(il, N, nullptr, nullptr, want_tap);
        }
        if (need_head) pf_out(N);
        CUDA_CHECK(cudaStreamSynchronize(st_));
        pf_tokens_ += N;
    }
    if (want_tap && dflash_ && dflash_->loaded()) {
        DeviceScope ds(dev_);
        // Also populate tap_acc_ row 0 with the last token's tap for Generator::start's first draft call
        CUDA_CHECK(cudaMemcpyAsync(tap_acc_.p, pf_tap_acc_.p + (size_t) (N - 1) * c.n_embd,
                                   (size_t) c.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st_));
        dflash_->feed_prefill(pf_tap_acc_, N, pos0, gemm_, pf_.sgu.p, pf_.sgu.n);
        CUDA_CHECK(cudaStreamSynchronize(st_));
    }
    pf_ms_ += now_ms() - t0;
}

void MuseEngine::prefill(const std::vector<int32_t> & tokens) {
    if (tokens.empty()) return;
    bool has_images = false;
    for (int32_t t : tokens) if (is_image_id(t)) { has_images = true; break; }
    if (has_images) {
        if (!images()) throw std::runtime_error("muse: prompt contains images but no vision encoder is loaded (--mmproj)");
        if (pf_max_ <= 0) throw std::runtime_error("muse: images need the prompt chunk path (--prefill-chunk > 0)");
        images_->encode_all(tokens.data(), (int) tokens.size());
    }
    const int final_pos = pos() + (int) tokens.size();
    ensure_ctx(final_pos + kMaxWindowDense);
    size_t i = 0;
    while (i < tokens.size()) {
        const size_t left = tokens.size() - i;
        const int p0 = pos();
        const int N_cand = pf_max_ > 0 ? (int) std::min<size_t>(pf_max_, left) : 0;
        bool chunk_has_img = false;
        if (has_images && N_cand > 0)
            for (int j = 0; j < N_cand; ++j) if (is_image_id(tokens[i + j])) { chunk_has_img = true; break; }
        if (pf_max_ > 0 && ((int) left >= opt_.prefill_min || chunk_has_img)) {
            const int N = N_cand;
            const bool want_tap = dflash_ && dflash_->loaded() && (p0 + N > final_pos - dflash_->window());
            const bool need_head = (i + (size_t) N >= tokens.size());
            prefill_chunk(tokens.data() + i, N, want_tap, need_head);
            i += (size_t) N;
        } else {
            const int T = (int) std::min<size_t>(kMaxWindowDense, left);
            forward(tokens.data() + i, T, true);
            if (dflash_ && dflash_->loaded() && (p0 + T > final_pos - dflash_->window()))
                dflash_->feed(tap_acc_, T, p0);
            i += (size_t) T;
        }
        if (on_prefill_progress) on_prefill_progress(i, tokens.size());
    }
}

// ------------------------------------------------------------------------------------------------ Logits & Sampling
int MuseEngine::argmax(int t) {
    int32_t out = 0;
    argmax_all(1, &out, t);
    return out;
}

void MuseEngine::argmax_all(int T, int32_t * out, int row0) {
    DeviceScope ds(dev_);
    argmax_rows(logits_.p + (size_t) row0 * model_.cfg.n_vocab, T, model_.cfg.n_vocab, argmax_dev_, st_);
    CUDA_CHECK(cudaMemcpyAsync(out, argmax_dev_.p, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

std::vector<float> MuseEngine::logits_host(int t) {
    std::vector<float> v(model_.cfg.n_vocab);
    logits_rows_host(1, v.data(), t);
    return v;
}

void MuseEngine::logits_rows_host(int T, float * out, int row0) {
    DeviceScope ds(dev_);
    CUDA_CHECK(cudaMemcpyAsync(out, logits_.p + (size_t) row0 * model_.cfg.n_vocab,
                               (size_t) T * model_.cfg.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void MuseEngine::topk_rows_host(int row0, int T, int K, int32_t * ids, float * vals, double * z, float temp) {
    DeviceScope ds(dev_);
    const int V = model_.cfg.n_vocab;
    const float * src = logits_.p + (size_t) row0 * V;
    topk_rows(src, T, V, K, topk_ids_, topk_vals_, st_);
    CUDA_CHECK(cudaMemcpyAsync(ids, topk_ids_.p, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(vals, topk_vals_.p, (size_t) T * K * sizeof(float), cudaMemcpyDeviceToHost, st_));
    if (z) {
        row_expsum(src, T, V, temp, topk_z_, st_);
        CUDA_CHECK(cudaMemcpyAsync(z, topk_z_.p, (size_t) T * sizeof(double), cudaMemcpyDeviceToHost, st_));
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

}  // namespace bnk
