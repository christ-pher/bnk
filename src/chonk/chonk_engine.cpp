#include "chonk/chonk_engine.h"
#include "chonk/chonk_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <cublas_v2.h>

#include "core/pinned.h"
#include "dense/dense_attn.h"
#include "kernels/gemm.h"
#include "kernels/ops.h"

namespace bnk {

namespace {
constexpr int kCkpts = 16;     // snapshots of the recurrent states kept on the host (~25 MB each)
constexpr int kDsaRows = 32;   // queries whose indexer scores are computed at once (a [rows][context] fp32 buffer)
constexpr int kDsaSplits = 16; // a decode window's selected keys split over this many blocks per query

template <typename C>
int reuse_of(const std::vector<int32_t> & h, const std::vector<C> & ckpts, const std::vector<int32_t> & prompt) {
    size_t common = 0;
    while (common < h.size() && common < prompt.size() && h[common] == prompt[common]) ++common;
    if (!h.empty() && common == h.size() && h.size() < prompt.size()) return (int) h.size();
    if (common == 0) return 0;
    const int lim = (int) std::min(common, prompt.size() - 1);
    int best = 0;
    for (const auto & k : ckpts)
        if (k.pos >= 0 && k.pos <= lim && k.pos <= (int) h.size()) best = std::max(best, k.pos);
    return best;
}

bool extends_history(const std::vector<int32_t> & h, const std::vector<int32_t> & prompt) {
    return !h.empty() && h.size() < prompt.size() && std::equal(h.begin(), h.end(), prompt.begin());
}

int fork_min_env(int dflt) {
    static const int v = getenv("BNK_FORK_MIN") ? atoi(getenv("BNK_FORK_MIN")) : dflt;
    return v;
}
}

ChonkEngine::~ChonkEngine() {
    if (mtp_.loaded()) mtp_.sync_async();
    drop_parked_all();
    for (const auto & s : spare_) unpin_host(s.p, s.cap);
    spare_.clear();
    if (!stages_.empty()) {
        for (auto & cs : convs_) {
            {
                DeviceScope ds0(stages_.front()->dev);
                for (int t = 0; t <= kChonkWin; ++t)
                    for (int d = 0; d < 2; ++d) {
                        for (int l = 0; l < 2; ++l)
                            if (cs->spec_graphs[l][t][d]) cudaGraphExecDestroy(cs->spec_graphs[l][t][d]);
                        for (int c = 0; c < 2; ++c) {
                            if (cs->graphs[t][d][c]) cudaGraphExecDestroy(cs->graphs[t][d][c]);
                            for (int l = 0; l < 2; ++l)
                                if (cs->s0_graphs[l][t][d][c]) cudaGraphExecDestroy(cs->s0_graphs[l][t][d][c]);
                        }
                    }
            }
            if (stages_.size() > 1) {
                DeviceScope ds1(stages_[1]->dev);
                for (int l = 0; l < 2; ++l)
                    for (int t = 0; t <= kChonkWin; ++t)
                        for (int d = 0; d < 2; ++d)
                            for (int c = 0; c < 2; ++c)
                                if (cs->s1_graphs[l][t][d][c]) cudaGraphExecDestroy(cs->s1_graphs[l][t][d][c]);
            }
        }
        {
            DeviceScope dsm(stages_[mtp_stage_]->dev);
            convs_.clear();
        }
    }
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        sp->slots.clear();
        sp->spec_state.reset();
        sp->pre_ssm.clear();
        for (int b = 0; b < kChonkMaxBufs; ++b) {
            if (sp->done[b]) cudaEventDestroy(sp->done[b]);
            if (sp->copied[b]) cudaEventDestroy(sp->copied[b]);
            if (sp->chunk_done[b]) cudaEventDestroy(sp->chunk_done[b]);
            if (sp->r_copied[b]) cudaEventDestroy(sp->r_copied[b]);
        }
        if (sp->ev_fork) cudaEventDestroy(sp->ev_fork);
        if (sp->ev_join) cudaEventDestroy(sp->ev_join);
        if (sp->copy_st) cudaStreamDestroy(sp->copy_st);
        if (sp->sb) cudaStreamDestroy(sp->sb);
        if (sp->st) cudaStreamDestroy(sp->st);
    }
    for (int b = 0; b < kChonkMaxBufs; ++b)
        if (h_tok_[b]) cudaFreeHost(h_tok_[b]);
    for (int b = 0; b < 2; ++b)
        if (h_pos_batch_[b]) cudaFreeHost(h_pos_batch_[b]);
    if (h_argmax_) cudaFreeHost(h_argmax_);
    if (h_topk_ids_) cudaFreeHost(h_topk_ids_);
    if (h_topk_vals_) cudaFreeHost(h_topk_vals_);
    if (h_topk_z_) cudaFreeHost(h_topk_z_);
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
    r.experts_resident = offload_ ? s.cache.resident() : 0;
    r.cache_bytes = offload_ ? s.cache.bytes() : 0;
    r.gpu_ms = s.gpu_ms;
    r.gpu_forwards = s.forwards;
    r.prompt_ms = s.prompt_ms;
    r.prompt_tokens = s.prompt_tokens;
    return r;
}

int64_t ChonkEngine::cache_swaps() const {
    if (!offload_) return 0;
    int64_t n = 0;
    for (const auto & sp : stages_) n += sp->cache.swaps();
    return n;
}

int ChonkEngine::cache_slots(int il) const {
    if (!offload_) return 0;
    for (const auto & sp : stages_)
        if (il >= sp->W.b0 && il < sp->W.b1) return sp->cache.slots(il);
    return 0;
}

int ChonkEngine::cache_resident() const {
    if (!offload_) return 0;
    int n = 0;
    for (const auto & sp : stages_) n += sp->cache.resident();
    return n;
}

size_t ChonkEngine::cache_bytes() const {
    if (!offload_) return 0;
    size_t b = 0;
    for (const auto & sp : stages_) b += sp->cache.bytes();
    return b;
}

void ChonkEngine::save_counts() {
    if (!offload_ || opt_.counts_out.empty()) return;
    std::vector<uint32_t> counts((size_t) cfg_.n_block * cfg_.n_exp, 0);
    Ranking res;
    for (const auto & sp : stages_) sp->cache.export_counts(counts, res);
    const std::vector<uint32_t> prev = load_counts(opt_.counts_out, cfg_.n_block, cfg_.n_exp);
    if (prev.size() == counts.size()) merge_counts(counts, prev);
    bnk::save_counts(opt_.counts_out, counts, cfg_.n_block, cfg_.n_exp);
    bnk::save_resident(resident_path(opt_.counts_out), res, cfg_.n_block, cfg_.n_exp);
}

size_t ChonkEngine::kv_bytes_mapped() const {
    size_t b = 0;
    for (const auto & sp : stages_)
        for (const auto & sl : sp->slots) {
            for (const auto & e : sl->kc) b += e.mapped();
            for (const auto & e : sl->vc) b += e.mapped();
            for (const auto & e : sl->kv_k_qh) b += e.mapped();
            for (const auto & e : sl->kv_v_qh) b += e.mapped();
            for (const auto & e : sl->kv_k_sc) b += e.mapped();
            for (const auto & e : sl->kv_v_sc) b += e.mapped();
            for (const auto & e : sl->ikc) b += e.mapped();
        }
    if (mtp_.loaded()) b += mtp_.kv_bytes_mapped();
    return b;
}

void ChonkEngine::load(const std::string & path, const EngineOptions & opt) {
    opt_ = opt;
    // Chonk's q8 cache is its own packed layout (BNK_CHONK_Q8, FP16 dense prefix), not the kvq
    // cell format: the global kv-mode must stay 0 on the f16/q8 paths or the shared dense-attention
    // kernels unpack kvq rows (stride D/2+D/32) from chonk rows and corrupt every dense read.
    // fp8/nvfp4 cells have no chonk reader at all, so reject them instead of silently running f16.
    const int kvm = opt.kv_mode_eff();
    if (kvm == 2 || kvm == 3)
        throw std::runtime_error("nemochonk: K/V cache is f16, q8 (--kv8), bnkv, bnkv3, bnko, bnkv6, or bnkv5 "
                                 "(--kv-type bnkv|bnkv3|bnko|bnkv6|bnkv5): FP8 / NVFP4 cells are the main engine's");
    if (kvm == 1 && !getenv("BNK_CHONK_Q8")) setenv("BNK_CHONK_Q8", "1", 0);
    kv_set_mode(kvm >= 4 ? kvm : 0);
    gguf_.open(path);
    gguf_.prefetch();
    cfg_ = ChonkWeights::read_config(gguf_);
    const ChonkConfig & c = cfg_;
    layer_routed.assign(c.n_block, 0);
    layer_misses.assign(c.n_block, 0);
    const int n_slots = std::max(1, opt.slots);
    std::vector<int> gpus;
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (opt.gpus.empty() || opt.gpus[0] < 0) {
        for (int d = 0; d < ndev; ++d) gpus.push_back(d);
    } else {
        gpus = opt.gpus;
    }
    const int only = env_int("BNK_CHONK_BLOCKS", 0);
    if (only > 0) gpus.resize(1);
    const int n = (int) gpus.size();
    const int n_blk = only > 0 ? std::min(only, c.n_block) : c.n_block;
    const bool want_mtp_early = (n_blk == c.n_block) && !opt.mtp.empty() && opt.mtp != "none" && opt.mtp != "off" &&
                                gguf_.find("mtp.linear") != nullptr;
    const bool mtp_on_gpu0 = want_mtp_early && n >= 2 && gpus[0] != gpus.back() &&
                             env_int("BNK_CHONK_MTP_GPU0", 1) != 0;
    const size_t mtp_est = (size_t) 2050 << 20;
    std::vector<int> bounds = {0};
    if (n >= 2) {
        if ((int) opt.split.size() == n - 1) {
            for (int sp : opt.split) bounds.push_back(std::max(bounds.back() + 1, std::min(n_blk - 1, sp)));
        } else if (n == 2 && env_int("BNK_CHONK_SPLIT", 0) > 0) {
            bounds.push_back(std::max(1, std::min(n_blk - 1, env_int("BNK_CHONK_SPLIT", 0))));
        } else {
            size_t total = 0;
            std::vector<size_t> bb(n_blk);
            for (int b = 0; b < n_blk; ++b) total += bb[b] = ChonkWeights::block_bytes(gguf_, b);
            const size_t emb = gguf_.get("token_embd.weight").nbytes, hd = gguf_.get("output.weight").nbytes;
            const size_t mtp_w = want_mtp_early ? mtp_est : 0;
            const double per = (double) (total + emb + hd + mtp_w) / n;
            size_t acc = emb + (mtp_on_gpu0 ? mtp_w : 0);
            int b = 0;
            for (int si = 1; si < n; ++si) {
                const double target = per * si;
                while (b < n_blk - (n - si) && acc + bb[b] / 2 < target) acc += bb[b++];
                if (b <= bounds.back()) b = bounds.back() + 1;
                bounds.push_back(b);
            }
        }
    }
    bounds.push_back(n_blk);
    has_head_ = bounds.back() == c.n_block;
    graphs_on_ = opt.use_graphs && env_int("BNK_CHONK_GRAPHS", 1) != 0;

    const bool want_mtp = has_head_ && !opt.mtp.empty() && opt.mtp != "none" && opt.mtp != "off" &&
                          gguf_.find("mtp.linear") != nullptr;
    mtp_stage_ = (want_mtp && mtp_on_gpu0) ? 0 : (n - 1);
    nbufs_ = std::min(kChonkMaxBufs, std::max(2, n));

    // Detect whether all routed MXFP4 experts fit in VRAM; if not (or if --cache-gib / BNK_CHONK_OFFLOAD is set),
    // activate hybrid VRAM/RAM expert offloading. When all experts fit, offload_ stays false with zero overhead!
    offload_ = (opt.expert_cache_gib >= 0.0) || !opt.stage_cache_gib.empty() || (env_int("BNK_CHONK_OFFLOAD", 0) != 0);
    if (!offload_) {
        const size_t emb_b = gguf_.get("token_embd.weight").nbytes;
        const size_t hd_b = has_head_ ? gguf_.get("output.weight").nbytes : 0;
        for (int i = 0; i < n; ++i) {
            size_t need = (i == 0 ? emb_b : 0) + (i == n - 1 ? hd_b : 0) + (want_mtp && i == mtp_stage_ ? mtp_est : 0);
            for (int b = bounds[i]; b < bounds[i + 1]; ++b) need += ChonkWeights::block_bytes(gguf_, b);
            // Account for ~3% R-layout padding + ~2 GiB scratch/KV headroom
            const size_t need_all = need + need / 32 + (2000ULL << 20);
            DeviceScope ds(gpus[i]);
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            if (fr < need_all) {
                offload_ = true;
                if (opt.verbose)
                    fprintf(stderr, "bnk: nemochonk: GPU %d has %.1f GiB free (< %.1f GiB for all-resident); enabling hybrid VRAM/RAM MXFP4 expert offload\n",
                            gpus[i], fr / double(1 << 30), need_all / double(1 << 30));
                break;
            }
        }
    }
    if (offload_) {
        graphs_on_ = false;
        host_store_.build(gguf_, cfg_, opt.cpu_threads, opt.verbose);
        cpu_pool_.init(opt.cpu_threads, kChonkWin, c.n_used, c.L, c.F_exp);
    }

    // 1. Load stage weights & per-slot GDP states + reserve elastic KV/IK virtual address space (0 physical VRAM yet!)
    size_t min_free = (size_t) -1;
    for (int i = 0; i < n; ++i) {
        auto sp = std::make_unique<Stage>();
        Stage & s = *sp;
        s.dev = gpus[i];
        CUDA_CHECK(cudaSetDevice(s.dev));
        DeviceScope ds(s.dev);
        CUDA_CHECK(cudaStreamCreateWithFlags(&s.st, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&s.sb, cudaStreamNonBlocking));
        if (i > 0) CUDA_CHECK(cudaStreamCreateWithFlags(&s.copy_st, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_join, cudaEventDisableTiming));
        for (int b = 0; b < nbufs_; ++b) {
            CUDA_CHECK(cudaEventCreateWithFlags(&s.done[b], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&s.copied[b], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&s.chunk_done[b], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&s.r_copied[b], cudaEventDisableTiming));
        }
        s.W.load(gguf_, bounds[i], bounds[i + 1], i == 0, i == n - 1 && has_head_, opt.verbose, offload_);
        const int nb = bounds[i + 1] - bounds[i];
        if (chonk_q8()) {
            if (c.head_dim != 256 || c.idx_dim != 128 || c.idx_heads != 4 || c.idx_topk != kChonkDensePrefix)
                throw std::runtime_error("nemochonk Q8 requires 256-wide MQA and 4x128 top-2048 DSA");
            for (const auto & block : s.W.blocks)
                if (block.mixer == '*' && !block.idx_wq.valid())
                    throw std::runtime_error("nemochonk Q8 requires an indexer in every attention layer");
        }
        const bool use_bnkv = kv_bnkv();
        const bool use_zh = kv_bnkv_zh();
        const int cache_cap = bnkv_mode_cache_cap(kv_mode());
        const size_t cache_h = bnkv_mode_cache_halves(kv_mode(), 1, c.head_dim);
        const size_t host_bytes = bnkv_mode_host_bytes(kv_mode(), opt.max_ctx, 1, c.head_dim);
        const size_t kv_k_max_bytes = use_bnkv ? ((size_t) opt.max_ctx * bnkv_mode_k_row_bytes(kv_mode(), 1, c.head_dim))
                                               : chonk_cache_bytes(opt.max_ctx, c.head_dim);
        const size_t kv_v_max_bytes = use_bnkv ? ((size_t) opt.max_ctx * bnkv_mode_v_row_bytes(kv_mode(), 1, c.head_dim))
                                               : chonk_cache_bytes(opt.max_ctx, c.head_dim);
        const size_t kv_kqh_max_bytes = use_zh ? ((size_t) opt.max_ctx * bnkv_mode_kqh_row_bytes(kv_mode(), 1, c.head_dim)) : 0;
        const size_t kv_vqh_max_bytes = use_zh ? ((size_t) opt.max_ctx * bnkv_mode_vqh_row_bytes(kv_mode(), 1, c.head_dim)) : 0;
        const size_t kv_sc_max_bytes = use_bnkv ? ((size_t) opt.max_ctx * sizeof(half)) : 0;
        const size_t ik_max_bytes = chonk_cache_bytes(opt.max_ctx, c.idx_dim);
        for (int sl_idx = 0; sl_idx < n_slots; ++sl_idx) {
            auto ss = std::make_unique<SlotState>();
            ss->conv.resize(nb); ss->ssm.resize(nb); ss->conv_win.resize(nb); ss->ssm_hist.resize(nb);
            ss->kc.resize(nb); ss->vc.resize(nb); ss->ikc.resize(nb);
            if (use_bnkv) {
                if (use_zh) { ss->kv_k_qh.resize(nb); ss->kv_v_qh.resize(nb); }
                ss->kv_k_sc.resize(nb); ss->kv_v_sc.resize(nb);
                ss->bnkv_mu_k.resize(nb); ss->bnkv_mu_v.resize(nb);
                ss->bnkv_cache_k.resize(nb); ss->bnkv_cache_v.resize(nb);
                ss->bnkv_cache_tag.resize(nb); ss->bnkv_cache_stamp.resize(nb);
                ss->bnkv_host_k.assign(nb, nullptr); ss->bnkv_host_v.assign(nb, nullptr);
                ss->bnkv.resize(nb); ss->bnkv_mean_frozen.assign(nb, 0);
            }
            std::vector<const float *> cwin_h, shist_h;
            std::vector<float *> conv_h, ssm_h;
            for (int b = 0; b < nb; ++b) {
                const ChonkBlock & B = s.W.blocks[b];
                if (B.mixer == 'M') {
                    const size_t ns = (size_t) c.gdp_h * c.gdp_k * c.gdp_v;
                    ss->conv[b].alloc((size_t) 3 * c.gdp_conv_ch());
                    ss->ssm[b].alloc(ns);
                    ss->conv_win[b].alloc((size_t) kChonkWin * c.gdp_conv_ch());
                    ss->ssm_hist[b].alloc((size_t) (kChonkWin - 1) * ns);
                    cwin_h.push_back(ss->conv_win[b].p);
                    conv_h.push_back(ss->conv[b].p);
                    shist_h.push_back(ss->ssm_hist[b].p);
                    ssm_h.push_back(ss->ssm[b].p);
                } else {
                    ss->kc[b].reserve(kv_k_max_bytes, &s.budget, use_bnkv ? "Chonk bnkv K4" : "Chonk K");
                    ss->vc[b].reserve(kv_v_max_bytes, &s.budget, use_bnkv ? "Chonk bnkv V4" : "Chonk V");
                    if (use_bnkv) {
                        if (use_zh) {
                            ss->kv_k_qh[b].reserve(kv_kqh_max_bytes, &s.budget, "Chonk bnkv Kqh");
                            ss->kv_v_qh[b].reserve(kv_vqh_max_bytes, &s.budget, "Chonk bnkv Vqh");
                        }
                        ss->kv_k_sc[b].reserve(kv_sc_max_bytes, &s.budget, "Chonk bnkv Ks");
                        ss->kv_v_sc[b].reserve(kv_sc_max_bytes, &s.budget, "Chonk bnkv Vs");
                        ss->bnkv_mu_k[b].alloc((size_t) (use_zh ? 2 : 1) * c.head_dim);
                        ss->bnkv_mu_v[b].alloc((size_t) (use_zh ? 2 : 1) * c.head_dim);
                        ss->bnkv_cache_k[b].alloc(cache_h);
                        ss->bnkv_cache_v[b].alloc(cache_h);
                        ss->bnkv_cache_tag[b].alloc((size_t) cache_cap);
                        ss->bnkv_cache_stamp[b].alloc((size_t) cache_cap);
                        half * dev_hk = nullptr, * dev_hv = nullptr;
                        if (host_bytes > 0) {
                            CUDA_CHECK(cudaHostAlloc((void **) &ss->bnkv_host_k[b], host_bytes,
                                                     cudaHostAllocMapped | cudaHostAllocPortable));
                            CUDA_CHECK(cudaHostAlloc((void **) &ss->bnkv_host_v[b], host_bytes,
                                                     cudaHostAllocMapped | cudaHostAllocPortable));
                            CUDA_CHECK(cudaHostGetDevicePointer(&dev_hk, ss->bnkv_host_k[b], 0));
                            CUDA_CHECK(cudaHostGetDevicePointer(&dev_hv, ss->bnkv_host_v[b], 0));
                        }
                        BnkvLayerBuf & lb = ss->bnkv[b];
                        lb.k_q4 = ss->kc[b].as<uint8_t>();
                        lb.v_q4 = ss->vc[b].as<uint8_t>();
                        lb.k_qh = use_zh ? ss->kv_k_qh[b].as<uint8_t>() : nullptr;
                        lb.v_qh = use_zh ? ss->kv_v_qh[b].as<uint8_t>() : nullptr;
                        lb.k_sc = ss->kv_k_sc[b].as<half>();
                        lb.v_sc = ss->kv_v_sc[b].as<half>();
                        lb.mu_k = ss->bnkv_mu_k[b].p;
                        lb.mu_v = ss->bnkv_mu_v[b].p;
                        lb.bw_k = use_zh ? (ss->bnkv_mu_k[b].p + (size_t) c.head_dim) : nullptr;
                        lb.bw_v = use_zh ? (ss->bnkv_mu_v[b].p + (size_t) c.head_dim) : nullptr;
                        lb.cache_tag = ss->bnkv_cache_tag[b].p;
                        lb.cache_stamp = ss->bnkv_cache_stamp[b].p;
                        lb.cache_cap = cache_cap;
                        lb.cache_cold_sets = bnkv_mode_cold_sets(kv_mode());
                        lb.format = bnkv_mode_format(kv_mode());
                        bnkv_bind_ultra_ptrs(lb, kv_mode(), opt.max_ctx, 1, c.head_dim, ss->bnkv_cache_k[b].p,
                                             ss->bnkv_cache_v[b].p, dev_hk, dev_hv);
                        bnkv_layer_reset(lb, 1, c.head_dim, s.st);
                    }
                    if (B.idx_wq.valid()) ss->ikc[b].reserve(ik_max_bytes, &s.budget, "Chonk IK");
                }
            }
            s.n_gdp = (int) conv_h.size();
            if (s.n_gdp > 0) {
                ss->d_conv_win_ptrs.alloc(s.n_gdp);
                ss->d_conv_ptrs.alloc(s.n_gdp);
                ss->d_ssm_hist_ptrs.alloc(s.n_gdp);
                ss->d_ssm_ptrs.alloc(s.n_gdp);
                CUDA_CHECK(cudaMemcpy(ss->d_conv_win_ptrs.p, cwin_h.data(), (size_t) s.n_gdp * sizeof(float *), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(ss->d_conv_ptrs.p, conv_h.data(), (size_t) s.n_gdp * sizeof(float *), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(ss->d_ssm_hist_ptrs.p, shist_h.data(), (size_t) s.n_gdp * sizeof(float *), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(ss->d_ssm_ptrs.p, ssm_h.data(), (size_t) s.n_gdp * sizeof(float *), cudaMemcpyHostToDevice));
            }
            s.slots.push_back(std::move(ss));
        }
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        if (want_mtp && i == mtp_stage_) {
            fr = fr > mtp_est ? (fr - mtp_est) : 0;
        }
        min_free = std::min(min_free, fr);
        stages_.push_back(std::move(sp));
    }

    // Auto-size chunk_: keep generous elastic KV headroom when running multi-slot or >=256K context
    const int chunk_req = env_int("BNK_CHONK_CHUNK", offload_ ? 1024 : 2048);
    chunk_ = std::max(kChonkWin + 1, std::min(chunk_req, 2048));
    if (!getenv("BNK_CHONK_CHUNK")) {
        const size_t total_ctx_req = (size_t) n_slots * (size_t) opt.max_ctx;
        if (min_free < (size_t) 2000 << 20) chunk_ = std::min(chunk_, 512);
        else if (min_free < (size_t) 3500 << 20 && total_ctx_req >= 262144) chunk_ = std::min(chunk_, 1024);
        else if (min_free < (size_t) 2800 << 20) chunk_ = std::min(chunk_, 1024);
    }

    // 2. Allocate stage activation & GEMM scratch
    const int W = chunk_, E = c.E, P = W * c.n_used, P_dec = kChonkWin * c.n_used;
    const int NZ = c.gdp_conv_ch() + c.gdp_od();
    const int qkv_w = c.q_dim() + 2 * c.head_dim + c.idx_dim;
    const int maxk = std::max({c.F_dense, c.F_shared, c.q_dim(), c.gdp_od(), E});
    for (int i = 0; i < n; ++i) {
        Stage & s = *stages_[i];
        DeviceScope ds(s.dev);
        for (int b = 0; b < nbufs_; ++b) s.S_buf[b].alloc((size_t) W * kChonkStreams * E);
        if (want_mtp && n > 1) {
            if (i == 0) {
                for (int b = 0; b < nbufs_; ++b) s.emb_buf[b].alloc((size_t) W * E);
                if (mtp_stage_ == 0) {
                    for (int b = 0; b < nbufs_; ++b) s.R_buf[b].alloc((size_t) W * E);
                    s.res_stage.alloc((size_t) kChonkWin * E);
                }
            } else if (i == n - 1 && mtp_stage_ != 0) {
                for (int b = 0; b < nbufs_; ++b) s.emb_buf[b].alloc((size_t) W * E);
            }
        }
        s.S_cur = s.S_buf[0].p;
        for (DevBuf<float> * b : {&s.h, &s.sc, &s.u, &s.u2, &s.x}) b->alloc((size_t) W * E);
        s.u_moe.alloc((size_t) kChonkWin * E);
        s.xh_sc.alloc((size_t) W * E);
        bool has_dense = false;
        for (const auto & B : s.W.blocks)
            if (B.ffn == '-') has_dense = true;
        const int stage_F = has_dense ? std::max(c.F_shared, c.F_dense) : c.F_shared;
        const int stage_maxk = std::max({stage_F, c.q_dim(), c.gdp_od(), E});
        s.proj.alloc((size_t) W * std::max({NZ, qkv_w, stage_F}));
        s.cy.alloc((size_t) W * c.gdp_conv_ch());
        s.dbb.alloc((size_t) W * c.gdp_h * (1 + c.gdp_nh));
        s.o.alloc((size_t) W * c.gdp_od());
        s.q.alloc((size_t) kChonkWin * c.q_dim());
        s.ao.alloc((size_t) kChonkWin * c.q_dim());
        s.attn_scratch.alloc(attention_decode_tc_scratch_floats(kChonkWin, c.n_head, c.head_dim));
        if (kv_bnkv()) {
            const size_t sc_bytes = bnkv_scratch_bytes(kChonkWin, c.n_head, 1, c.head_dim, opt.max_ctx, kv_bnkv_zh());
            s.bnkv_sc_buf.alloc(sc_bytes);
            CUDA_CHECK(cudaMemset(s.bnkv_sc_buf.p, 0, sc_bytes));
            bnkv_scratch_bind(s.bnkv_sc, s.bnkv_sc_buf.p, kChonkWin, c.n_head, 1, c.head_dim, opt.max_ctx, kv_bnkv_zh());
            const size_t stage_toks = std::min<size_t>((size_t) opt.max_ctx, (size_t) kChonkBnkvStageToks);
            s.bnkv_pf_k.alloc(stage_toks * c.head_dim);
            s.bnkv_pf_v.alloc(stage_toks * c.head_dim);
            if (opt.max_ctx > kChonkBnkvStageToks) {
                s.bnkv_pf_acc.alloc((size_t) W * c.n_head * (c.head_dim + 2));
                s.bnkv_pf_sel.alloc((size_t) W * c.idx_topk);
                s.bnkv_pf_cnt.alloc(W);
            }
        }
        s.rlog.alloc((size_t) W * c.n_exp);
        s.iq.alloc((size_t) W * c.idx_heads * c.idx_dim);
        s.iw.alloc((size_t) W * c.idx_heads);
        s.iscore.alloc((size_t) kDsaRows * opt.max_ctx);
        s.isel.alloc((size_t) W * c.idx_topk);
        s.dsa_topk_scratch.alloc(chonk_dsa_topk_scratch_ints(kChonkWin));
        s.icnt.alloc(W);
        s.sp_scratch.alloc(chonk_sparse_attn_scratch_floats(kChonkWin, c.n_head, kDsaSplits));
        s.lat.alloc((size_t) W * c.L);
        s.hbuf.alloc((size_t) W * stage_F);
        s.tok.alloc(W);
        s.mids.alloc(P);
        s.mw.alloc(P);
        s.mplan.alloc(chonk_moe_plan_ints(P_dec, c.n_exp));
        const int mk = std::max(c.L, c.F_exp);
        s.mq.alloc((size_t) P_dec * mk);
        s.mqd.alloc((size_t) P_dec * mk / 32);
        s.my.alloc((size_t) P_dec * c.L);
        s.mperm.alloc(P);
        s.minv.alloc(P);
        s.tc_xh.alloc((size_t) W * c.L);
        s.tc_hh.alloc((size_t) P * c.F_exp);
        s.tc_dh.alloc((size_t) P * c.L);
        s.tc_items_up.alloc(c.n_exp);
        s.tc_items_dn.alloc(c.n_exp);
        s.tc_max_blocks = chonk_moe_tc_max_blocks(P, c.n_exp);
        s.tc_blocks.alloc(s.tc_max_blocks);
        s.d_pos.alloc(nbufs_);
        s.d_pos_batch.alloc(kChonkWin);
        s.actq.alloc((size_t) kMaxGemvRows * maxk);
        s.actd.alloc((size_t) kMaxGemvRows * maxk / 32);
        s.acth.alloc((size_t) kMaxGemvRows * maxk);
        s.act.q = s.actq; s.act.d = s.actd; s.act.s = nullptr; s.act.h = s.acth;
        s.act_scq.alloc((size_t) kMaxGemvRows * E);
        s.act_scd.alloc((size_t) kMaxGemvRows * E / 32);
        s.act_sch.alloc((size_t) kMaxGemvRows * E);
        s.act_sc.q = s.act_scq; s.act_sc.d = s.act_scd; s.act_sc.s = nullptr; s.act_sc.h = s.act_sch;
        s.gemm.init(s.st, (size_t) std::max<int64_t>({(int64_t) NZ * E, (int64_t) stage_F * E, (int64_t) qkv_w * E}),
                    (size_t) W * stage_maxk);
        if (i == n - 1) {
            s.logits.alloc((size_t) kChonkWin * c.n_vocab);
            s.res_out.alloc((size_t) kChonkWin * c.E);
            s.argmax_dev.alloc(kChonkWin);
        }
    }

    // 3. Bidirectional P2P access between all stages (needed for adjacent transfer + GPU last -> GPU 0 MTP embedding)
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            int ok = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&ok, stages_[i]->dev, stages_[j]->dev));
            if (ok) {
                DeviceScope ds(stages_[i]->dev);
                const cudaError_t e = cudaDeviceEnablePeerAccess(stages_[j]->dev, 0);
                if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                else CUDA_CHECK(e);
            }
        }

    CUDA_CHECK(cudaSetDevice(stages_[0]->dev));
    for (int b = 0; b < nbufs_; ++b)
        CUDA_CHECK(cudaHostAlloc((void **) &h_tok_[b], (size_t) (W + 1) * 4, cudaHostAllocPortable));
    for (int b = 0; b < 2; ++b)
        CUDA_CHECK(cudaHostAlloc((void **) &h_pos_batch_[b], (size_t) kChonkWin * 4, cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc((void **) &h_argmax_, (size_t) kChonkWin * 4, cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc((void **) &h_topk_ids_, (size_t) kChonkWin * kTopkMax * 4, cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc((void **) &h_topk_vals_, (size_t) kChonkWin * kTopkMax * 4, cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc((void **) &h_topk_z_, (size_t) kChonkWin * sizeof(double), cudaHostAllocPortable));

    // 4. Built-in depth-3 MTP (GPU 0 by default on 2+ GPUs for local tok_embd, balanced VRAM, and Stage 1 overlap!)
    bool load_mtp = want_mtp;
    if (load_mtp && offload_) {
        DeviceScope ds(stages_[mtp_stage_]->dev);
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        if (fr < mtp_est + (2000ULL << 20)) {
            if (opt.verbose)
                fprintf(stderr, "bnk: nemochonk offload: GPU %d has %.1f GiB free after trunk/scratch; disabling built-in MTP to preserve expert cache/KV headroom\n",
                        stages_[mtp_stage_]->dev, fr / double(1 << 30));
            load_mtp = false;
        }
    }
    if (load_mtp) {
        Stage & ms = *stages_[mtp_stage_];
        Stage & last = *stages_.back();
        DeviceScope ds(ms.dev);
        int p2p_ok = (ms.dev == stages_[0]->dev) ? 1 : 0;
        if (!p2p_ok) CUDA_CHECK(cudaDeviceCanAccessPeer(&p2p_ok, ms.dev, stages_[0]->dev));
        mtp_.load(gguf_, cfg_, stages_[0]->W.tok_embd, last.W.output, opt.max_ctx, last.st, opt.verbose,
                  opt.draft_vocab, p2p_ok != 0, &ms.budget, n_slots, last.dev);
    }

    // 5. Optional Pixtral vision encoder on GPU 0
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

    // 5b. Optional Stage 0 shared GDP shadow for single-slot multi-GPU lookahead pipelining (~224 MiB on GPU 0)
    if (!offload_ && n >= 2 && dev0_distinct() && load_mtp && env_int("BNK_CHONK_LOOKAHEAD", 1) != 0) {
        Stage & s0 = *stages_[0];
        DeviceScope ds0(s0.dev);
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        if (fr > (size_t) 1500 << 20 && s0.n_gdp > 0) {
            const int nb = (int) s0.W.blocks.size();
            auto ss = std::make_unique<SlotState>();
            ss->conv.resize(nb); ss->ssm.resize(nb); ss->conv_win.resize(nb); ss->ssm_hist.resize(nb);
            s0.pre_ssm.resize(nb);
            std::vector<const float *> cwin_h, shist_h;
            std::vector<float *> conv_h, ssm_h;
            for (int b = 0; b < nb; ++b) {
                if (s0.W.blocks[b].mixer != 'M') continue;
                const size_t ns = (size_t) c.gdp_h * c.gdp_k * c.gdp_v;
                ss->conv[b].alloc((size_t) 3 * c.gdp_conv_ch());
                ss->ssm[b].alloc(ns);
                ss->conv_win[b].alloc((size_t) kChonkWin * c.gdp_conv_ch());
                ss->ssm_hist[b].alloc((size_t) (kChonkWin - 1) * ns);
                s0.pre_ssm[b].alloc(ns);
                cwin_h.push_back(ss->conv_win[b].p);
                conv_h.push_back(ss->conv[b].p);
                shist_h.push_back(ss->ssm_hist[b].p);
                ssm_h.push_back(ss->ssm[b].p);
            }
            ss->d_conv_win_ptrs.alloc(s0.n_gdp);
            ss->d_conv_ptrs.alloc(s0.n_gdp);
            ss->d_ssm_hist_ptrs.alloc(s0.n_gdp);
            ss->d_ssm_ptrs.alloc(s0.n_gdp);
            CUDA_CHECK(cudaMemcpy(ss->d_conv_win_ptrs.p, cwin_h.data(), (size_t) s0.n_gdp * sizeof(float *), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ss->d_conv_ptrs.p, conv_h.data(), (size_t) s0.n_gdp * sizeof(float *), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ss->d_ssm_hist_ptrs.p, shist_h.data(), (size_t) s0.n_gdp * sizeof(float *), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ss->d_ssm_ptrs.p, ssm_h.data(), (size_t) s0.n_gdp * sizeof(float *), cudaMemcpyHostToDevice));
            s0.spec_state = std::move(ss);
        }
    }

    // 5c. Hybrid VRAM/RAM MXFP4 expert caches (allocated ONLY when offload_ is active!)
    if (offload_) {
        bool warm = false;
        const Ranking rank = !opt.counts_out.empty()
                                 ? warm_ranking(opt.counts_out, c.n_block, c.n_exp, &warm)
                                 : (!opt.profile.empty() ? load_ranking(opt.profile, c.n_block, c.n_exp) : Ranking{});
        const int pf_stage_exps = env_int("BNK_CHONK_PF_STAGE", ChonkStageCache::kDefaultPfStageExps);
        const size_t pf_stage_bytes = (size_t) 2 * std::max(1, pf_stage_exps) * host_store_.blob_bytes();
        const size_t kv_res_default = (size_t) std::max(256, env_int("BNK_CHONK_KV_RESERVE_MIB", 1536)) << 20;
        const int env_res_mib = env_int("BNK_CHONK_RESERVE_MIB", 0);
        for (int i = 0; i < n; ++i) {
            Stage & s = *stages_[i];
            DeviceScope ds(s.dev);
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            const size_t vis_res = env_res_mib > 0 ? ((size_t) env_res_mib << 20)
                                                   : (size_t) ((i == 0 && images_) ? (900ULL << 20) : (350ULL << 20));
            const size_t min_floor = pf_stage_bytes + vis_res + (256ULL << 20);
            const size_t max_safe = fr > min_floor ? (fr - min_floor) : 0;
            size_t budget_i = 0;
            if (!opt.stage_cache_gib.empty()) {
                const double g = opt.stage_cache_gib[std::min((size_t) i, opt.stage_cache_gib.size() - 1)];
                budget_i = std::min((size_t) std::max(0.0, g * double(1ULL << 30)), max_safe);
            } else if (opt.expert_cache_gib >= 0.0) {
                budget_i = std::min((size_t) (opt.expert_cache_gib * double(1ULL << 30)), max_safe);
            } else {
                const size_t keep = pf_stage_bytes + kv_res_default + vis_res;
                budget_i = fr > keep ? (fr - keep) : 0;
            }
            s.cache.init(s.dev, host_store_, c, s.W.b0, s.W.b1, budget_i, rank, pf_stage_exps, s.st, opt.verbose);
            s.h_pf_ids.resize((size_t) W * c.n_used);
            for (int b = 0; b < 2; ++b) {
                s.pf_items_up[b].alloc(c.n_exp);
                s.pf_items_dn[b].alloc(c.n_exp);
                s.pf_blocks[b].alloc(s.tc_max_blocks);
            }
        }
        if (opt.verbose && warm)
            fprintf(stderr, "bnk: nemochonk offload: warm-started expert cache from %s\n", opt.counts_out.c_str());
    }

    // 6. Initialize per-slot conversation records & sync elastic VRAM budgets on every stage
    convs_.clear();
    {
        Stage & ms = *stages_[mtp_stage_];
        DeviceScope dsm(ms.dev);
        for (int s = 0; s < n_slots; ++s) {
            auto cs = std::make_unique<ConvSlot>();
            cs->ckpts.resize(kCkpts);
            if (mtp_.loaded()) cs->mtp_pending_R.alloc(cfg_.E);
            convs_.push_back(std::move(cs));
        }
    }
    for (int i = 0; i < n; ++i) {
        Stage & s = *stages_[i];
        DeviceScope ds(s.dev);
        // Reserve ~350 MiB on non-vision GPUs for lazy CUDA graphs/cuBLAS, and ~900 MiB on GPU 0 when vision is loaded
        // (Pixtral encoder needs ~550 MiB temporary workspace during encode_all).
        const int env_res_mib = env_int("BNK_CHONK_RESERVE_MIB", 0);
        const size_t res = env_res_mib > 0 ? ((size_t) env_res_mib << 20)
                                           : (size_t) ((i == 0 && images_) ? (900ULL << 20) : (350ULL << 20));
        s.budget.set_reserve(res);
        s.budget.sync();
    }
    for (int s = 0; s < n_slots; ++s) {
        select(s);
        reset();
    }
    select(0);

    if (opt.verbose) {
        for (const auto & sp : stages_) {
            DeviceScope ds(sp->dev);
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            fprintf(stderr, "bnk: nemochonk: GPU %d: blocks %d-%d, %.1f GiB free (elastic K/V budget %.1f GiB)\n",
                    sp->dev, sp->W.b0, sp->W.b1 - 1, fr / double(1 << 30), sp->budget.free() / double(1 << 30));
        }
        fprintf(stderr, "bnk: nemochonk: %d slot%s x %d context (elastic %s), prompt chunks of %d, graphs %s%s\n",
                n_slots, n_slots == 1 ? "" : "s", opt.max_ctx,
                kv_bnkv_ultra3() ? "bnkv3 K/V (PR-DREA K4/V3 + Q8ResC + 3x E8-res RAM)"
                                 : kv_bnkv_ultra() ? "bnkv K/V (PR-DREA WHT-4/4 + Q8ResC + 3x E8-res RAM)"
                                                   : kv_bnkv5() ? "bnkv5 K/V (zero-host E8-DSO 45/32 VRAM)"
                                                                : kv_bnkv6() ? "bnkv6 K/V (zero-host E8-DSO 6+4 VRAM)"
                                                                             : kv_bnkv() ? "bnko K/V (original WHT-4b + FP16 host)"
                                                                                         : (chonk_q8() ? "Q8 K/V/IK, dense K/V prefix FP16" : "FP16 K/V"),
                chunk_, graphs_on_ ? "on" : "off",
                offload_ ? ", hybrid MXFP4 offload" : "");
    }
}

// ------------------------------------------------------------------------------------------------ elastic KV & state
void ChonkEngine::evict_idle_for_stage(size_t si, int keep_slot, size_t need) {
    Stage & st = *stages_[si];
    auto room = [&]() {
        DeviceScope ds(st.dev);
        return st.budget.make_room(need);
    };
    auto is_busy = [&](int s) {
        return std::find(busy_slots_.begin(), busy_slots_.end(), s) != busy_slots_.end();
    };
    while (!room()) {
        int bi = -1;
        for (int i = 0; i < (int) convs_.size(); ++i) {
            if (i == keep_slot || i == protect_slot_ || is_busy(i) || convs_[i]->ctx_mapped <= 0) continue;
            if (bi < 0 || convs_[i]->ctx_mapped > convs_[bi]->ctx_mapped) bi = i;
        }
        if (bi < 0) break;
        const int n = (int) convs_[bi]->history.size();
        const size_t before = parked_.size();
        if (opt_.park_gib > 0 && n >= opt_.park_min) park_slot(bi, restoring_id_, true);
        if (opt_.verbose)
            fprintf(stderr, "bnk: nemochonk: VRAM is short on GPU %d: moved an idle conversation of %d tokens off the GPU (slot %d, %s)\n",
                    st.dev, n, bi, parked_.size() > before ? "parked in RAM" : "not parked: its next turn reads it again");
        const int saved = cur_slot_;
        select(bi);
        reset();
        select(saved);
    }
}

void ChonkEngine::ensure_ctx(int slot, int cells) {
    ConvSlot & cs = *convs_.at(slot);
    const int need = std::min(opt_.max_ctx, std::max(0, cells));
    if (need <= cs.ctx_mapped) return;
    // Grow in chunks of at least 4096 tokens (~20-25 MiB/GPU) to avoid frequent cuMemMap calls during decode
    const int target = std::min(opt_.max_ctx, std::max(need, (need + 4095) / 4096 * 4096));
    const bool use_bnkv = kv_bnkv();
    const bool use_zh = kv_bnkv_zh();
    const size_t kv_k_bytes = use_bnkv ? ((size_t) target * bnkv_mode_k_row_bytes(kv_mode(), 1, cfg_.head_dim))
                                       : chonk_cache_bytes(target, cfg_.head_dim);
    const size_t kv_v_bytes = use_bnkv ? ((size_t) target * bnkv_mode_v_row_bytes(kv_mode(), 1, cfg_.head_dim))
                                       : chonk_cache_bytes(target, cfg_.head_dim);
    const size_t kv_kqh_bytes = use_zh ? ((size_t) target * bnkv_mode_kqh_row_bytes(kv_mode(), 1, cfg_.head_dim)) : 0;
    const size_t kv_vqh_bytes = use_zh ? ((size_t) target * bnkv_mode_vqh_row_bytes(kv_mode(), 1, cfg_.head_dim)) : 0;
    const size_t kv_sc_bytes = use_bnkv ? ((size_t) target * sizeof(half)) : 0;
    const size_t ik_bytes = chonk_cache_bytes(target, cfg_.idx_dim);
    const size_t kv_k_rnd = vmem_round(kv_k_bytes);
    const size_t kv_v_rnd = vmem_round(kv_v_bytes);
    const size_t kv_kqh_rnd = use_zh ? vmem_round(kv_kqh_bytes) : 0;
    const size_t kv_vqh_rnd = use_zh ? vmem_round(kv_vqh_bytes) : 0;
    const size_t kv_sc_rnd = use_bnkv ? vmem_round(kv_sc_bytes) : 0;
    const size_t ik_rnd = vmem_round(ik_bytes);
    for (size_t si = 0; si < stages_.size(); ++si) {
        Stage & s = *stages_[si];
        SlotState & sl = *s.slots[slot];
        size_t stage_need = 0;
        for (size_t b = 0; b < s.W.blocks.size(); ++b) {
            if (s.W.blocks[b].mixer != '*') continue;
            if (kv_k_rnd > sl.kc[b].mapped()) stage_need += kv_k_rnd - sl.kc[b].mapped();
            if (kv_v_rnd > sl.vc[b].mapped()) stage_need += kv_v_rnd - sl.vc[b].mapped();
            if (use_bnkv) {
                if (use_zh) {
                    if (kv_kqh_rnd > sl.kv_k_qh[b].mapped()) stage_need += kv_kqh_rnd - sl.kv_k_qh[b].mapped();
                    if (kv_vqh_rnd > sl.kv_v_qh[b].mapped()) stage_need += kv_vqh_rnd - sl.kv_v_qh[b].mapped();
                }
                if (kv_sc_rnd > sl.kv_k_sc[b].mapped()) stage_need += kv_sc_rnd - sl.kv_k_sc[b].mapped();
                if (kv_sc_rnd > sl.kv_v_sc[b].mapped()) stage_need += kv_sc_rnd - sl.kv_v_sc[b].mapped();
            }
            if (s.W.blocks[b].idx_wq.valid() && ik_rnd > sl.ikc[b].mapped()) stage_need += ik_rnd - sl.ikc[b].mapped();
        }
        if ((int) si == mtp_stage_ && mtp_.loaded()) stage_need += mtp_.kv_bytes_needed(slot, target);
        if (stage_need > 0) evict_idle_for_stage(si, slot, stage_need);
    }
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        SlotState & sl = *sp->slots[slot];
        for (size_t b = 0; b < sp->W.blocks.size(); ++b) {
            if (sp->W.blocks[b].mixer != '*') continue;
            sl.kc[b].ensure(kv_k_bytes);
            sl.vc[b].ensure(kv_v_bytes);
            if (use_bnkv) {
                if (use_zh) {
                    sl.kv_k_qh[b].ensure(kv_kqh_bytes);
                    sl.kv_v_qh[b].ensure(kv_vqh_bytes);
                }
                sl.kv_k_sc[b].ensure(kv_sc_bytes);
                sl.kv_v_sc[b].ensure(kv_sc_bytes);
            }
            if (sp->W.blocks[b].idx_wq.valid()) sl.ikc[b].ensure(ik_bytes);
        }
    }
    if (mtp_.loaded()) mtp_.ensure_ctx(slot, target);
    cs.ctx_mapped = target;
}

void ChonkEngine::release_ctx(int slot, int cells) {
    ConvSlot & cs = *convs_.at(slot);
    const int target = std::min(opt_.max_ctx, std::max(0, cells));
    const bool use_bnkv = kv_bnkv();
    const bool use_zh = kv_bnkv_zh();
    const size_t kv_k_bytes = use_bnkv ? ((size_t) target * bnkv_mode_k_row_bytes(kv_mode(), 1, cfg_.head_dim))
                                       : chonk_cache_bytes(target, cfg_.head_dim);
    const size_t kv_v_bytes = use_bnkv ? ((size_t) target * bnkv_mode_v_row_bytes(kv_mode(), 1, cfg_.head_dim))
                                       : chonk_cache_bytes(target, cfg_.head_dim);
    const size_t kv_kqh_bytes = use_zh ? ((size_t) target * bnkv_mode_kqh_row_bytes(kv_mode(), 1, cfg_.head_dim)) : 0;
    const size_t kv_vqh_bytes = use_zh ? ((size_t) target * bnkv_mode_vqh_row_bytes(kv_mode(), 1, cfg_.head_dim)) : 0;
    const size_t kv_sc_bytes = use_bnkv ? ((size_t) target * sizeof(half)) : 0;
    const size_t ik_bytes = chonk_cache_bytes(target, cfg_.idx_dim);
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        SlotState & sl = *sp->slots[slot];
        for (size_t b = 0; b < sp->W.blocks.size(); ++b) {
            if (sp->W.blocks[b].mixer != '*') continue;
            sl.kc[b].shrink_to(kv_k_bytes);
            sl.vc[b].shrink_to(kv_v_bytes);
            if (use_bnkv) {
                if (use_zh) {
                    sl.kv_k_qh[b].shrink_to(kv_kqh_bytes);
                    sl.kv_v_qh[b].shrink_to(kv_vqh_bytes);
                }
                sl.kv_k_sc[b].shrink_to(kv_sc_bytes);
                sl.kv_v_sc[b].shrink_to(kv_sc_bytes);
            }
            if (sp->W.blocks[b].idx_wq.valid()) sl.ikc[b].shrink_to(ik_bytes);
        }
    }
    if (mtp_.loaded()) mtp_.release_ctx(slot, target);
    cs.ctx_mapped = target;
}

void ChonkEngine::freeze_bnkv_means(int slot, int s0_pos, int s1_pos) {
    const int min_pos = (s1_pos >= 0) ? std::min(s0_pos, s1_pos) : s0_pos;
    if (!kv_bnkv() || min_pos < kBnkvMeanWarmup) return;
    for (size_t si = 0; si < stages_.size(); ++si) {
        auto & sp = stages_[si];
        const int repack_end = (si == 0 || s1_pos < 0) ? s0_pos : s1_pos;
        DeviceScope ds(sp->dev);
        SlotState & sl = *sp->slots[slot];
        bool any = false;
        for (size_t b = 0; b < sp->W.blocks.size(); ++b) {
            if (sp->W.blocks[b].mixer != '*' || sl.bnkv_mean_frozen[b]) continue;
            bnkv_freeze_mean_and_repack(sl.bnkv[b], 1, cfg_.head_dim, kBnkvSinks, kBnkvMeanWarmup, repack_end, sp->st);
            sl.bnkv_mean_frozen[b] = 1;
            any = true;
        }
        if (any) CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
}

void ChonkEngine::select(int slot) {
    if (slot < 0 || slot >= (int) convs_.size()) throw std::runtime_error("nemochonk: bad slot");
    cur_slot_ = slot;
    if (mtp_.loaded()) mtp_.select(slot);
}

void ChonkEngine::reset() {
    ConvSlot & cs = *convs_[cur_slot_];
    if (mtp_.loaded()) mtp_.reset();
    cs.mtp_pending_cell = -1;
    cs.history.clear();
    cs.pending_T = 0;
    cs.spec_T = 0;
    cs.spec_lane = -1;
    for (auto & k : cs.ckpts) { k.pos = -1; k.mtp_cell = -1; }
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        SlotState & sl = *sp->slots[cur_slot_];
        for (auto & b : sl.conv) if (b.p) CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.n * 4, sp->st));
        for (auto & b : sl.ssm) if (b.p) CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.n * 4, sp->st));
        if (kv_bnkv()) {
            for (size_t b = 0; b < sp->W.blocks.size(); ++b) {
                if (sp->W.blocks[b].mixer != '*') continue;
                bnkv_layer_reset(sl.bnkv[b], 1, cfg_.head_dim, sp->st);
                sl.bnkv_mean_frozen[b] = 0;
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
    release_ctx(cur_slot_, 0);
}

void ChonkEngine::set_mtp_pending(const float * R_row_dev, int cell) {
    if (!mtp_.loaded() || !R_row_dev) return;
    ConvSlot & cs = *convs_[cur_slot_];
    Stage & ms = *stages_[mtp_stage_];
    DeviceScope ds(ms.dev);
    CUDA_CHECK(cudaMemcpyAsync(cs.mtp_pending_R.p, R_row_dev, (size_t) cfg_.E * 4, cudaMemcpyDeviceToDevice, ms.st));
    cs.mtp_pending_cell = cell;
}

void ChonkEngine::checkpoint() {
    ConvSlot & cs = *convs_[cur_slot_];
    const int p = (int) cs.history.size();
    if (p == 0 || cs.pending_T) return;
    for (auto & k : cs.ckpts)
        if (k.pos == p) { k.age = ++ckpt_age_; return; }
    int idx = -1;
    for (int i = 0; i < (int) cs.ckpts.size(); ++i)
        if (cs.ckpts[i].pos < 0) { idx = i; break; }
    if (idx < 0) {
        // Keep the earliest-position snapshot (the system-prompt prefix) so subagent forks stay hot across long sessions
        int keep = 0;
        for (int i = 1; i < (int) cs.ckpts.size(); ++i)
            if (cs.ckpts[i].pos < cs.ckpts[keep].pos) keep = i;
        for (int i = 0; i < (int) cs.ckpts.size(); ++i) {
            if (i == keep && cs.ckpts.size() > 1) continue;
            if (idx < 0 || cs.ckpts[i].age < cs.ckpts[idx].age) idx = i;
        }
    }
    Ckpt & k = cs.ckpts[idx];
    size_t n = 0;
    for (auto & sp : stages_) {
        SlotState & sl = *sp->slots[cur_slot_];
        for (size_t b = 0; b < sl.conv.size(); ++b) n += sl.conv[b].n + sl.ssm[b].n;
    }
    k.data.resize(n);
    size_t off = 0;
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        SlotState & sl = *sp->slots[cur_slot_];
        for (size_t b = 0; b < sl.conv.size(); ++b)
            for (DevBuf<float> * d : {&sl.conv[b], &sl.ssm[b]}) {
                if (!d->n) continue;
                CUDA_CHECK(cudaMemcpyAsync(k.data.data() + off, d->p, d->n * 4, cudaMemcpyDeviceToHost, sp->st));
                off += d->n;
            }
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
    k.pos = p;
    k.mtp_cell = cs.mtp_pending_cell;
    k.mtp_R.clear();
    if (mtp_.loaded() && cs.mtp_pending_cell >= 0) {
        Stage & ms = *stages_[mtp_stage_];
        DeviceScope ds(ms.dev);
        k.mtp_R.resize(cfg_.E);
        CUDA_CHECK(cudaMemcpyAsync(k.mtp_R.data(), cs.mtp_pending_R.p, (size_t) cfg_.E * 4, cudaMemcpyDeviceToHost, ms.st));
        CUDA_CHECK(cudaStreamSynchronize(ms.st));
    }
    k.age = ++ckpt_age_;
}

int ChonkEngine::rollback(int max_pos) {
    ConvSlot & cs = *convs_[cur_slot_];
    int best = -1;
    for (int i = 0; i < (int) cs.ckpts.size(); ++i) {
        const auto & k = cs.ckpts[i];
        if (k.pos >= 0 && k.pos <= max_pos && k.pos <= (int) cs.history.size() && (best < 0 || k.pos > cs.ckpts[best].pos))
            best = i;
    }
    if (best < 0) return -1;
    if (mtp_.loaded()) mtp_.sync_async();
    const Ckpt & k = cs.ckpts[best];
    size_t off = 0;
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        SlotState & sl = *sp->slots[cur_slot_];
        for (size_t b = 0; b < sl.conv.size(); ++b)
            for (DevBuf<float> * d : {&sl.conv[b], &sl.ssm[b]}) {
                if (!d->n) continue;
                CUDA_CHECK(cudaMemcpyAsync(d->p, k.data.data() + off, d->n * 4, cudaMemcpyHostToDevice, sp->st));
                off += d->n;
            }
        if (kv_bnkv()) {
            for (size_t b = 0; b < sp->W.blocks.size(); ++b)
                if (sp->W.blocks[b].mixer == '*') bnkv_cache_reset(sl.bnkv[b], 1, sp->st);
        }
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
    const int p = k.pos;
    cs.history.resize(p);
    cs.pending_T = 0;
    cs.mtp_pending_cell = k.mtp_cell;
    if (mtp_.loaded() && k.mtp_cell >= 0 && (int) k.mtp_R.size() == cfg_.E) {
        Stage & ms = *stages_[mtp_stage_];
        DeviceScope ds(ms.dev);
        CUDA_CHECK(cudaMemcpyAsync(cs.mtp_pending_R.p, k.mtp_R.data(), (size_t) cfg_.E * 4, cudaMemcpyHostToDevice, ms.st));
        CUDA_CHECK(cudaStreamSynchronize(ms.st));
    }
    cs.ckpts[best].age = ++ckpt_age_;
    for (auto & c : cs.ckpts)
        if (c.pos > p) { c.pos = -1; c.mtp_cell = -1; }
    release_ctx(cur_slot_, p + kChonkWin);
    return p;
}

int ChonkEngine::reusable(const std::vector<int32_t> & prompt) const {
    const auto & cs = *convs_[cur_slot_];
    return reuse_of(cs.history, cs.ckpts, prompt);
}

bool ChonkEngine::can_fork() const { return fork_min_env(fork_min_) > 0; }

// ------------------------------------------------------------------------------------------------ parking & forking
void ChonkEngine::each_stage_ctx(size_t si, int slot, int cells, const std::function<void(void *, size_t)> & fn) const {
    if (cells <= 0) return;
    const Stage & s = *stages_[si];
    const SlotState & sl = *s.slots[slot];
    const bool use_bnkv = kv_bnkv();
    const bool use_zh = kv_bnkv_zh();
    const bool use_ultra = kv_bnkv_ultra();
    const size_t kv_k = use_bnkv ? ((size_t) cells * bnkv_mode_k_row_bytes(kv_mode(), 1, cfg_.head_dim))
                                 : chonk_cache_bytes(cells, cfg_.head_dim);
    const size_t kv_v = use_bnkv ? ((size_t) cells * bnkv_mode_v_row_bytes(kv_mode(), 1, cfg_.head_dim))
                                 : chonk_cache_bytes(cells, cfg_.head_dim);
    const size_t kv_kqh = use_zh ? ((size_t) cells * bnkv_mode_kqh_row_bytes(kv_mode(), 1, cfg_.head_dim)) : 0;
    const size_t kv_vqh = use_zh ? ((size_t) cells * bnkv_mode_vqh_row_bytes(kv_mode(), 1, cfg_.head_dim)) : 0;
    const size_t kv_sc = use_bnkv ? ((size_t) cells * sizeof(half)) : 0;
    const size_t kv_host = (use_bnkv && !use_zh && !use_ultra) ? ((size_t) cells * (size_t) cfg_.head_dim * sizeof(half)) : 0;
    const size_t kv_mu = use_bnkv ? ((size_t) (kv_bnkv_zh() ? 2 : 1) * cfg_.head_dim * sizeof(float)) : 0;
    const size_t ik = chonk_cache_bytes(cells, cfg_.idx_dim);
    const size_t u_q4_off = bnkv_align256_h((size_t) opt_.max_ctx * (cfg_.head_dim / 2));
    const size_t u_qh_off = bnkv_align256_h((size_t) opt_.max_ctx * bnkv_e8_mode_qh_bytes(324, cfg_.head_dim));
    const size_t u_q4_b = (size_t) cells * (cfg_.head_dim / 2);
    const size_t u_qh_b = (size_t) cells * bnkv_e8_mode_qh_bytes(324, cfg_.head_dim);
    for (size_t b = 0; b < s.W.blocks.size(); ++b) {
        if (s.W.blocks[b].mixer != '*') continue;
        fn(sl.kc[b].ptr(), kv_k);
        fn(sl.vc[b].ptr(), kv_v);
        if (use_bnkv) {
            if (use_zh) {
                fn(sl.kv_k_qh[b].ptr(), kv_kqh);
                fn(sl.kv_v_qh[b].ptr(), kv_vqh);
            }
            fn(sl.kv_k_sc[b].ptr(), kv_sc);
            fn(sl.kv_v_sc[b].ptr(), kv_sc);
            if (use_ultra) {
                uint8_t * hk = (uint8_t *) sl.bnkv_host_k[b];
                uint8_t * hv = (uint8_t *) sl.bnkv_host_v[b];
                fn(hk, u_q4_b); fn(hk + u_q4_off, u_qh_b); fn(hk + u_q4_off + u_qh_off, kv_sc);
                fn(hv, u_q4_b); fn(hv + u_q4_off, u_qh_b); fn(hv + u_q4_off + u_qh_off, kv_sc);
            } else if (!use_zh) {
                fn(sl.bnkv_host_k[b], kv_host);
                fn(sl.bnkv_host_v[b], kv_host);
            }
            fn(sl.bnkv_mu_k[b].p, kv_mu);
            fn(sl.bnkv_mu_v[b].p, kv_mu);
        }
        if (s.W.blocks[b].idx_wq.valid()) fn(sl.ikc[b].ptr(), ik);
    }
    if ((int) si == mtp_stage_ && mtp_.loaded()) mtp_.each_ctx_of(slot, cells, fn);
}

void ChonkEngine::each_stage_state(size_t si, int slot, const std::function<void(float *, size_t)> & fn) const {
    const SlotState & sl = *stages_[si]->slots[slot];
    for (size_t b = 0; b < sl.conv.size(); ++b) {
        if (sl.conv[b].n) fn(sl.conv[b].p, sl.conv[b].n);
        if (sl.ssm[b].n) fn(sl.ssm[b].p, sl.ssm[b].n);
    }
}

size_t ChonkEngine::stage_park_bytes(size_t si, int cells) const {
    size_t b = 0;
    each_stage_ctx(si, 0, cells, [&](void *, size_t n) { b += n; });
    each_stage_state(si, 0, [&](float *, size_t f) { b += f * 4; });
    return b;
}

size_t ChonkEngine::parked_bytes() const {
    size_t b = 0;
    for (const auto & p : parked_) b += p.bytes;
    return b;
}

size_t ChonkEngine::spare_bytes() const {
    size_t b = 0;
    for (const auto & s : spare_) b += s.cap;
    return b;
}

void ChonkEngine::trim_spares(size_t extra) {
    const size_t limit = (size_t) (opt_.park_gib * 1073741824.0);
    while (!spare_.empty() && parked_bytes() + spare_bytes() + extra > limit) {
        auto it = std::min_element(spare_.begin(), spare_.end(), [](const Pinned & a, const Pinned & b) { return a.cap < b.cap; });
        unpin_host(it->p, it->cap);
        spare_.erase(it);
    }
}

uint8_t * ChonkEngine::pinned_take(size_t bytes, size_t * cap) {
    if (bytes == 0) { *cap = 0; return nullptr; }
    size_t best = spare_.size();
    for (size_t i = 0; i < spare_.size(); ++i)
        if (spare_[i].cap >= bytes && (best == spare_.size() || spare_[i].cap < spare_[best].cap)) best = i;
    if (best < spare_.size()) {
        uint8_t * p = spare_[best].p;
        *cap = spare_[best].cap;
        spare_.erase(spare_.begin() + (long) best);
        return p;
    }
    const size_t step = 64ull << 20;
    *cap = (bytes + bytes / 4 + step - 1) / step * step;
    trim_spares(*cap);
    uint8_t * p = nullptr;
    while (!(p = (uint8_t *) pin_host(*cap))) {
        if (spare_.empty()) return nullptr;
        unpin_host(spare_.back().p, spare_.back().cap);
        spare_.pop_back();
    }
    return p;
}

void ChonkEngine::pinned_give(uint8_t * p, size_t cap) {
    if (!p || !cap) return;
    spare_.push_back({p, cap});
    trim_spares();
}

void ChonkEngine::drop_parked(size_t idx) {
    Parked & p = parked_[idx];
    for (const auto & b : p.stage_bufs) pinned_give(b.p, b.cap);
    parked_.erase(parked_.begin() + (long) idx);
}

void ChonkEngine::drop_parked_all() {
    while (!parked_.empty()) drop_parked(parked_.size() - 1);
}

uint64_t ChonkEngine::park_slot(int slot, uint64_t keep_id, bool move_ckpts) {
    if (mtp_.loaded()) mtp_.sync_async();
    ConvSlot & cs = *convs_.at(slot);
    const int n = (int) cs.history.size();
    if (n <= 0 || opt_.park_gib <= 0) return 0;
    const double t0 = now_ms();
    // One entry per conversation: supersede any older parked prefix of this history
    for (size_t i = parked_.size(); i-- > 0;) {
        const auto & h = parked_[i].history;
        if (parked_[i].used != keep_id && h.size() <= cs.history.size() &&
            std::equal(h.begin(), h.end(), cs.history.begin()))
            drop_parked(i);
    }
    size_t stage_total = 0;
    std::vector<size_t> sb(stages_.size(), 0);
    for (size_t si = 0; si < stages_.size(); ++si) {
        sb[si] = stage_park_bytes(si, n);
        stage_total += sb[si];
    }
    size_t ck_bytes = 0;
    for (const auto & k : cs.ckpts)
        if (k.pos >= 0) ck_bytes += k.data.size() * sizeof(float) + k.mtp_R.size() * sizeof(float);
    const size_t need_total = stage_total + ck_bytes;
    const size_t limit = (size_t) (opt_.park_gib * 1073741824.0);
    if (need_total > limit) return 0;
    while (parked_bytes() + need_total > limit) {
        size_t lru = parked_.size();
        for (size_t i = 0; i < parked_.size(); ++i)
            if (parked_[i].used != keep_id && (lru == parked_.size() || parked_[i].used < parked_[lru].used)) lru = i;
        if (lru == parked_.size()) return 0;
        drop_parked(lru);
        park_stats.evictions++;
    }
    Parked p;
    p.used = ++park_age_;
    p.history = cs.history;
    p.mtp_cell = cs.mtp_pending_cell;
    p.bytes = need_total;
    p.stage_bufs.resize(stages_.size());
    for (size_t si = 0; si < stages_.size(); ++si) {
        size_t cap = 0;
        uint8_t * ptr = pinned_take(sb[si], &cap);
        if (sb[si] > 0 && !ptr) {
            for (size_t j = 0; j < si; ++j)
                if (p.stage_bufs[j].p) unpin_host(p.stage_bufs[j].p, p.stage_bufs[j].cap);
            if (opt_.verbose) fprintf(stderr, "bnk: nemochonk: could not pin host RAM to park a conversation\n");
            return 0;
        }
        p.stage_bufs[si] = {ptr, cap};
    }
    // Launch D2H copies on all stages concurrently (each GPU uses its own PCIe link)
    for (size_t si = 0; si < stages_.size(); ++si) {
        Stage & s = *stages_[si];
        DeviceScope ds(s.dev);
        size_t off = 0;
        uint8_t * dst = p.stage_bufs[si].p;
        each_stage_ctx(si, slot, n, [&](void * d, size_t b) {
            CUDA_CHECK(cudaMemcpyAsync(dst + off, d, b, cudaMemcpyDefault, s.st));
            off += b;
        });
        each_stage_state(si, slot, [&](float * d, size_t f) {
            CUDA_CHECK(cudaMemcpyAsync(dst + off, d, f * 4, cudaMemcpyDeviceToHost, s.st));
            off += f * 4;
        });
    }
    if (mtp_.loaded() && cs.mtp_pending_cell >= 0) {
        Stage & ms = *stages_[mtp_stage_];
        DeviceScope ds(ms.dev);
        p.mtp_R.resize(cfg_.E);
        CUDA_CHECK(cudaMemcpyAsync(p.mtp_R.data(), cs.mtp_pending_R.p, (size_t) cfg_.E * 4, cudaMemcpyDeviceToHost, ms.st));
    }
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
    for (auto & k : cs.ckpts) {
        if (k.pos < 0) continue;
        if (move_ckpts) {
            p.ckpts.push_back(std::move(k));
            k = Ckpt{};
        } else {
            p.ckpts.push_back(k);
        }
    }
    const uint64_t id = p.used;
    parked_.push_back(std::move(p));
    const double dt = now_ms() - t0;
    park_stats.parks++;
    park_stats.park_ms += dt;
    if (opt_.verbose)
        fprintf(stderr, "bnk: nemochonk: parked a conversation of %d tokens (%.2f GiB) in %.0f ms; %zu parked, %.2f GiB\n",
                n, need_total / 1073741824.0, dt, parked_.size(), parked_bytes() / 1073741824.0);
    return id;
}

void ChonkEngine::restore_parked(uint64_t id) {
    if (mtp_.loaded()) mtp_.sync_async();
    const double t0 = now_ms();
    auto find_id = [&]() -> size_t {
        for (size_t i = 0; i < parked_.size(); ++i)
            if (parked_[i].used == id) return i;
        return parked_.size();
    };
    size_t idx = find_id();
    if (idx == parked_.size()) throw std::runtime_error("nemochonk restore: parked conversation not found");
    const int n = (int) parked_[idx].history.size();
    restoring_id_ = id;
    try {
        ensure_ctx(cur_slot_, n + kChonkWin);
    } catch (...) {
        restoring_id_ = 0;
        throw;
    }
    restoring_id_ = 0;
    idx = find_id();
    if (idx == parked_.size()) throw std::runtime_error("nemochonk restore: parked conversation evicted");
    Parked & p = parked_[idx];
    ConvSlot & cs = *convs_[cur_slot_];
    for (size_t si = 0; si < stages_.size(); ++si) {
        Stage & s = *stages_[si];
        DeviceScope ds(s.dev);
        size_t off = 0;
        const uint8_t * src = p.stage_bufs[si].p;
        each_stage_ctx(si, cur_slot_, n, [&](void * d, size_t b) {
            CUDA_CHECK(cudaMemcpyAsync(d, src + off, b, cudaMemcpyDefault, s.st));
            off += b;
        });
        each_stage_state(si, cur_slot_, [&](float * d, size_t f) {
            CUDA_CHECK(cudaMemcpyAsync(d, src + off, f * 4, cudaMemcpyHostToDevice, s.st));
            off += f * 4;
        });
        if (kv_bnkv()) {
            SlotState & sl = *s.slots[cur_slot_];
            const int frz = (n >= kBnkvMeanWarmup) ? 1 : 0;
            for (size_t b = 0; b < s.W.blocks.size(); ++b) {
                if (s.W.blocks[b].mixer != '*') continue;
                bnkv_cache_reset(sl.bnkv[b], 1, s.st);
                sl.bnkv_mean_frozen[b] = frz;
            }
        }
    }
    if (mtp_.loaded() && p.mtp_cell >= 0 && (int) p.mtp_R.size() == cfg_.E) {
        Stage & ms = *stages_[mtp_stage_];
        DeviceScope ds(ms.dev);
        CUDA_CHECK(cudaMemcpyAsync(cs.mtp_pending_R.p, p.mtp_R.data(), (size_t) cfg_.E * 4, cudaMemcpyHostToDevice, ms.st));
    }
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
    cs.history = std::move(p.history);
    cs.mtp_pending_cell = p.mtp_cell;
    cs.pending_T = 0;
    for (auto & k : cs.ckpts) k = Ckpt{};
    for (size_t i = 0; i < p.ckpts.size() && i < cs.ckpts.size(); ++i) {
        cs.ckpts[i] = std::move(p.ckpts[i]);
        cs.ckpts[i].age = ++ckpt_age_;
    }
    drop_parked(idx);
    if (cs.ctx_mapped > n + kChonkWin + 8192) release_ctx(cur_slot_, n + kChonkWin);
    const double dt = now_ms() - t0;
    park_stats.restores++;
    park_stats.restore_ms += dt;
    if (opt_.verbose)
        fprintf(stderr, "bnk: nemochonk: resumed a parked conversation of %d tokens in %.0f ms; %zu parked\n",
                n, dt, parked_.size());
}

void ChonkEngine::fork_parked(uint64_t id, int pos) {
    if (mtp_.loaded()) mtp_.sync_async();
    const double t0 = now_ms();
    auto find_id = [&]() -> size_t {
        for (size_t i = 0; i < parked_.size(); ++i)
            if (parked_[i].used == id) return i;
        return parked_.size();
    };
    restoring_id_ = id;
    try {
        ensure_ctx(cur_slot_, pos + kChonkWin);
    } catch (...) {
        restoring_id_ = 0;
        throw;
    }
    restoring_id_ = 0;
    const size_t idx = find_id();
    if (idx == parked_.size()) throw std::runtime_error("nemochonk fork: parked conversation not found");
    const Parked & p = parked_[idx];
    const Ckpt * c = nullptr;
    for (const auto & k : p.ckpts)
        if (k.pos == pos) { c = &k; break; }
    if (!c) throw std::runtime_error("nemochonk fork: parked conversation has no snapshot at " + std::to_string(pos));
    const int n_full = (int) p.history.size();
    ConvSlot & cs = *convs_[cur_slot_];
    size_t state_off = 0;
    for (size_t si = 0; si < stages_.size(); ++si) {
        Stage & s = *stages_[si];
        DeviceScope ds(s.dev);
        std::vector<size_t> full;
        each_stage_ctx(si, cur_slot_, n_full, [&](void *, size_t b) { full.push_back(b); });
        size_t off = 0, k = 0;
        const uint8_t * src = p.stage_bufs[si].p;
        each_stage_ctx(si, cur_slot_, pos, [&](void * d, size_t b) {
            CUDA_CHECK(cudaMemcpyAsync(d, src + off, b, cudaMemcpyDefault, s.st));
            off += full[k++];
        });
        each_stage_state(si, cur_slot_, [&](float * d, size_t f) {
            CUDA_CHECK(cudaMemcpyAsync(d, c->data.data() + state_off, f * 4, cudaMemcpyHostToDevice, s.st));
            state_off += f;
        });
        if (kv_bnkv()) {
            SlotState & sl = *s.slots[cur_slot_];
            const int frz = (n_full >= kBnkvMeanWarmup) ? 1 : 0;
            for (size_t b = 0; b < s.W.blocks.size(); ++b) {
                if (s.W.blocks[b].mixer != '*') continue;
                bnkv_cache_reset(sl.bnkv[b], 1, s.st);
                sl.bnkv_mean_frozen[b] = frz;
            }
        }
    }
    if (mtp_.loaded() && c->mtp_cell >= 0 && (int) c->mtp_R.size() == cfg_.E) {
        Stage & ms = *stages_[mtp_stage_];
        DeviceScope ds(ms.dev);
        CUDA_CHECK(cudaMemcpyAsync(cs.mtp_pending_R.p, c->mtp_R.data(), (size_t) cfg_.E * 4, cudaMemcpyHostToDevice, ms.st));
    }
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
    cs.history.assign(p.history.begin(), p.history.begin() + pos);
    cs.mtp_pending_cell = c->mtp_cell;
    cs.pending_T = 0;
    for (auto & k : cs.ckpts) k = Ckpt{};
    cs.ckpts[0] = *c;
    cs.ckpts[0].age = ++ckpt_age_;
    if (cs.ctx_mapped > pos + kChonkWin + 8192) release_ctx(cur_slot_, pos + kChonkWin);
    const double dt = now_ms() - t0;
    park_stats.forks++;
    park_stats.fork_ms += dt;
    if (opt_.verbose)
        fprintf(stderr, "bnk: nemochonk: forked a conversation from a parked one's first %d tokens in %.0f ms\n", pos, dt);
}

void ChonkEngine::fork_slot(int src, int pos) {
    if (mtp_.loaded()) mtp_.sync_async();
    const double t0 = now_ms();
    const ConvSlot & qs = *convs_.at(src);
    const Ckpt * c = nullptr;
    for (const auto & k : qs.ckpts)
        if (k.pos == pos) { c = &k; break; }
    if (!c) throw std::runtime_error("nemochonk fork: slot " + std::to_string(src) + " has no snapshot at " + std::to_string(pos));
    protect_slot_ = src;
    bool ok = true;
    try {
        ensure_ctx(cur_slot_, pos + kChonkWin);
    } catch (...) {
        ok = false;
        protect_slot_ = -1;
        const bool src_busy = std::find(busy_slots_.begin(), busy_slots_.end(), src) != busy_slots_.end();
        if (!src_busy && opt_.park_gib > 0) {
            // Too little free VRAM to hold both slots simultaneously: park src to RAM, free it, then fork from RAM
            const uint64_t pid = park_slot(src, 0, true);
            if (pid) {
                const int saved = cur_slot_;
                select(src);
                reset();
                select(saved);
                fork_parked(pid, pos);
                return;
            }
        }
        throw;
    }
    protect_slot_ = -1;
    (void) ok;
    ConvSlot & cs = *convs_[cur_slot_];
    size_t state_off = 0;
    for (size_t si = 0; si < stages_.size(); ++si) {
        Stage & s = *stages_[si];
        DeviceScope ds(s.dev);
        std::vector<void *> dst;
        each_stage_ctx(si, cur_slot_, pos, [&](void * d, size_t) { dst.push_back(d); });
        size_t k = 0;
        each_stage_ctx(si, src, pos, [&](void * sp, size_t b) {
            CUDA_CHECK(cudaMemcpyAsync(dst.at(k++), sp, b, cudaMemcpyDefault, s.st));
        });
        each_stage_state(si, cur_slot_, [&](float * d, size_t f) {
            CUDA_CHECK(cudaMemcpyAsync(d, c->data.data() + state_off, f * 4, cudaMemcpyHostToDevice, s.st));
            state_off += f;
        });
        if (kv_bnkv()) {
            SlotState & dst_sl = *s.slots[cur_slot_];
            SlotState & src_sl = *s.slots[src];
            for (size_t b = 0; b < s.W.blocks.size(); ++b) {
                if (s.W.blocks[b].mixer != '*') continue;
                bnkv_cache_reset(dst_sl.bnkv[b], 1, s.st);
                dst_sl.bnkv_mean_frozen[b] = src_sl.bnkv_mean_frozen[b];
            }
        }
    }
    if (mtp_.loaded() && c->mtp_cell >= 0 && (int) c->mtp_R.size() == cfg_.E) {
        Stage & ms = *stages_[mtp_stage_];
        DeviceScope ds(ms.dev);
        CUDA_CHECK(cudaMemcpyAsync(cs.mtp_pending_R.p, c->mtp_R.data(), (size_t) cfg_.E * 4, cudaMemcpyHostToDevice, ms.st));
    }
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
    }
    cs.history.assign(qs.history.begin(), qs.history.begin() + pos);
    cs.mtp_pending_cell = c->mtp_cell;
    cs.pending_T = 0;
    for (auto & k : cs.ckpts) k = Ckpt{};
    cs.ckpts[0] = *c;
    cs.ckpts[0].age = ++ckpt_age_;
    if (cs.ctx_mapped > pos + kChonkWin + 8192) release_ctx(cur_slot_, pos + kChonkWin);
    const double dt = now_ms() - t0;
    park_stats.forks++;
    park_stats.fork_ms += dt;
    if (opt_.verbose)
        fprintf(stderr, "bnk: nemochonk: forked a conversation from slot %d's first %d tokens in %.0f ms\n", src, pos, dt);
}

void ChonkEngine::select_conversation(const std::vector<int32_t> & prompt) {
    if (prompt.empty()) return;
    const ConvSlot & cur = *convs_[cur_slot_];
    const int fork_min = fork_min_env(fork_min_);
    const int live = reuse_of(cur.history, cur.ckpts, prompt);
    int bestp = -1, bestp_r = live;
    bool bestp_ext = false;
    if (opt_.park_gib > 0) {
        for (size_t i = 0; i < parked_.size(); ++i) {
            const int r = reuse_of(parked_[i].history, parked_[i].ckpts, prompt);
            if (r > bestp_r) {
                bestp = (int) i;
                bestp_r = r;
                bestp_ext = extends_history(parked_[i].history, prompt);
            }
        }
    }
    int bests = -1, bests_r = std::max(live, bestp_r);
    if (fork_min > 0) {
        for (int i = 0; i < (int) convs_.size(); ++i) {
            if (i == cur_slot_) continue;
            const ConvSlot & q = *convs_[i];
            if (q.history.empty() || extends_history(q.history, prompt)) continue;
            // Prefix K/V rows [0..r) and host GDP checkpoints are immutable even if slot i is busy decoding
            const int r = reuse_of(q.history, q.ckpts, prompt);
            if (r > bests_r) { bests = i; bests_r = r; }
        }
    }
    const bool fork_s = bests >= 0 && bests_r >= fork_min;
    const bool take_p = !fork_s && bestp >= 0 && (bestp_ext || (fork_min > 0 && bestp_r >= fork_min));
    const bool replace = fork_s || take_p;
    const uint64_t keep_id = take_p ? parked_[bestp].used : 0;
    const int lost = replace ? (int) cur.history.size() : ((int) cur.history.size() - live);
    if (lost > 0 && lost >= opt_.park_min && opt_.park_gib > 0) park_slot(cur_slot_, keep_id, replace);
    if (!replace) return;
    if (fork_s) fork_slot(bests, bests_r);
    else if (bestp_ext) restore_parked(keep_id);
    else fork_parked(keep_id, bestp_r);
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

void ChonkEngine::moe_offload_decode_start(Stage & s, int lb, int T, bool fp16_only, cudaStream_t ms) {
    const ChonkConfig & c = cfg_;
    const ChonkBlock & B = s.W.blocks[lb];
    gemv(B.router, nullptr, s.sc, c.E, T, s.rlog, c.n_exp, false, ms);
    gemv(B.lat_down, &s.act_sc, nullptr, 0, T, s.lat, c.L, false, ms);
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
    a.up_rb = B.exp_up.row_bytes;
    a.up_layout = B.exp_up.layout;
    a.down_rb = B.exp_down.row_bytes;
    a.down_layout = B.exp_down.layout;
    for (int i = 0; i < 5; ++i) { a.up_off[i] = B.exp_up.r_off[i]; a.down_off[i] = B.exp_down.r_off[i]; }
    a.lat_norm = B.lat_norm;
    a.eps = c.eps;
    a.out_aq = &s.act_sc;
    a.out_h = fp16_only ? s.act_sch.p : nullptr;
    a.ids = s.mids;
    a.w = s.mw;
    a.plan = s.mplan;
    a.q = s.mq;
    a.qd = s.mqd;
    a.y = s.my;
    a.out = nullptr;
    chonk_moe_offload_start(a, s.cache.vram_buf(lb), host_store_.blob_bytes(), host_store_.up_bytes(),
                            s.cache.d_slot_of(lb), s.cache.h_ids(), s.cache.h_w(), s.cache.h_lat(),
                            s.cache.ev_route(), ms);
}

void ChonkEngine::moe_offload_decode_finish(Stage & s, int lb, int T, bool fp16_only, float * out_u, cudaStream_t ms) {
    const ChonkConfig & c = cfg_;
    const ChonkBlock & B = s.W.blocks[lb];
    const int P = T * c.n_used;
    CUDA_CHECK(cudaEventSynchronize(s.cache.ev_route()));
    const int32_t * h_ids = s.cache.h_ids();
    const float * h_w = s.cache.h_w();
    s.cache.record_routing(lb, h_ids, P);

    std::vector<ChonkMissTask> misses;
    misses.reserve(P);
    for (int i = 0; i < P; ++i) {
        const int e = h_ids[i];
        if ((unsigned) e < (unsigned) c.n_exp && s.cache.slot_of(lb, e) < 0) {
            misses.push_back(ChonkMissTask{i / c.n_used, e, h_w[i]});
        }
    }
    times.routed += P;
    times.misses += (int64_t) misses.size();
    layer_routed[s.W.b0 + lb] += P;
    layer_misses[s.W.b0 + lb] += (int64_t) misses.size();

    const float * d_cpu_ptr = nullptr;
    if (!misses.empty()) {
        const double ct0 = now_ms();
        cpu_pool_.compute(host_store_, s.W.b0 + lb, misses, s.cache.h_lat(), s.cache.h_cpu_out(), T, c.L, c.F_exp, c.clamp);
        times.cpu_experts_ms += now_ms() - ct0;
        CUDA_CHECK(cudaMemcpyAsync(s.cache.d_cpu_out(), s.cache.h_cpu_out(), (size_t) T * c.L * sizeof(float),
                                   cudaMemcpyHostToDevice, ms));
        d_cpu_ptr = s.cache.d_cpu_out();
    }

    ChonkMoe a;
    a.T = T;
    a.k = c.n_used;
    a.n_exp = c.n_exp;
    a.L = c.L;
    a.F = c.F_exp;
    a.lat_norm = B.lat_norm;
    a.eps = c.eps;
    a.out_aq = &s.act_sc;
    a.out_h = fp16_only ? s.act_sch.p : nullptr;
    a.ids = s.mids;
    a.w = s.mw;
    a.plan = s.mplan;
    a.y = s.my;
    a.out = nullptr;
    chonk_moe_offload_combine(a, s.cache.d_slot_of(lb), d_cpu_ptr, ms);
    gemv(B.lat_up, &s.act_sc, nullptr, 0, T, out_u, c.E, false, ms);
}

void ChonkEngine::moe_offload_prefill(Stage & s, int lb, int T) {
    const ChonkConfig & c = cfg_;
    const ChonkBlock & B = s.W.blocks[lb];
    const int P = T * c.n_used;
    layer_routed[s.W.b0 + lb] += P;  // prefill misses run on the GPU from PCIe staging, not the CPU pool
    s.cache.wait_swaps(s.st);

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
    a.up_rb = B.exp_up.row_bytes;
    a.up_layout = B.exp_up.layout;
    a.down_rb = B.exp_down.row_bytes;
    a.down_layout = B.exp_down.layout;
    for (int i = 0; i < 5; ++i) { a.up_off[i] = B.exp_up.r_off[i]; a.down_off[i] = B.exp_down.r_off[i]; }
    a.lat_norm = B.lat_norm;
    a.eps = c.eps;
    a.out_aq = nullptr;
    a.out_h = s.gemm.xbuf();
    a.ids = s.mids;
    a.w = s.mw;
    a.xh = s.tc_xh;
    a.hh = s.tc_hh;
    a.dh = s.tc_dh;
    a.perm = s.mperm;
    a.inv = s.minv;
    a.max_blocks = s.tc_max_blocks;

    chonk_moe_tc_route(a, s.h_pf_ids.data(), s.st);
    CUDA_CHECK(cudaStreamSynchronize(s.st));
    const int32_t * ids = s.h_pf_ids.data();
    s.cache.record_routing(lb, ids, P);

    // Group pairs by expert on CPU
    std::vector<int> cnt(c.n_exp, 0), start(c.n_exp, 0), fill(c.n_exp, 0);
    for (int i = 0; i < P; ++i) {
        const int e = (unsigned) ids[i] < (unsigned) c.n_exp ? ids[i] : 0;
        cnt[e]++;
    }
    int off = 0;
    std::vector<int> hit_exps, miss_exps;
    hit_exps.reserve(c.n_exp);
    miss_exps.reserve(c.n_exp);
    for (int e = 0; e < c.n_exp; ++e) {
        start[e] = off;
        off += cnt[e];
        if (cnt[e] > 0) {
            if (s.cache.slot_of(lb, e) >= 0) hit_exps.push_back(e);
            else miss_exps.push_back(e);
        }
    }
    std::vector<int32_t> h_perm(P), h_inv(P);
    for (int i = 0; i < P; ++i) {
        const int e = (unsigned) ids[i] < (unsigned) c.n_exp ? ids[i] : 0;
        const int p = start[e] + fill[e]++;
        h_perm[p] = i / c.n_used;
        h_inv[i] = p;
    }
    CUDA_CHECK(cudaMemcpyAsync(s.mperm.p, h_perm.data(), (size_t) P * sizeof(int32_t), cudaMemcpyHostToDevice, s.st));
    CUDA_CHECK(cudaMemcpyAsync(s.minv.p, h_inv.data(), (size_t) P * sizeof(int32_t), cudaMemcpyHostToDevice, s.st));

    const bool wide_tile = P >= 28 * c.n_exp;
    const int Tile = wide_tile ? 64 : 32;
    const size_t blob_bytes = host_store_.blob_bytes();
    const size_t up_bytes = host_store_.up_bytes();
    const int stage_cap = s.cache.pf_stage_exps();
    const int n_miss_waves = ((int) miss_exps.size() + stage_cap - 1) / stage_cap;

    auto dma_wave = [&](int wi, int buf) {
        const int i0 = wi * stage_cap;
        const int i1 = std::min((int) miss_exps.size(), i0 + stage_cap);
        uint8_t * dst_base = s.cache.pf_stage(buf);
        for (int j = i0; j < i1; ++j) {
            CUDA_CHECK(cudaMemcpyAsync(dst_base + (size_t) (j - i0) * blob_bytes,
                                       host_store_.blob(s.W.b0 + lb, miss_exps[j]), blob_bytes,
                                       cudaMemcpyHostToDevice, s.cache.pf_copy_st()));
        }
        CUDA_CHECK(cudaEventRecord(s.cache.pf_ready(buf), s.cache.pf_copy_st()));
    };

    auto run_wave = [&](const std::vector<TcItem> & iu, const std::vector<TcItem> & id,
                        const std::vector<TcBlock> & bk, TcItem * d_iu, TcItem * d_id, TcBlock * d_bk) {
        if (bk.empty()) return;
        CUDA_CHECK(cudaMemcpyAsync(d_iu, iu.data(), iu.size() * sizeof(TcItem), cudaMemcpyHostToDevice, s.st));
        CUDA_CHECK(cudaMemcpyAsync(d_id, id.data(), id.size() * sizeof(TcItem), cudaMemcpyHostToDevice, s.st));
        CUDA_CHECK(cudaMemcpyAsync(d_bk, bk.data(), bk.size() * sizeof(TcBlock), cudaMemcpyHostToDevice, s.st));
        ChonkMoe aw = a;
        aw.items_up = d_iu;
        aw.items_dn = d_id;
        aw.blocks = d_bk;
        chonk_moe_tc_wave(aw, (int) bk.size(), wide_tile, s.st);
    };

    // Kick off first miss wave DMA concurrently while GPU computes resident VRAM hits!
    if (n_miss_waves > 0) dma_wave(0, 0);

    // Wave 0: all VRAM-resident hit experts
    if (!hit_exps.empty()) {
        std::vector<TcItem> iu, id;
        std::vector<TcBlock> bk;
        iu.reserve(hit_exps.size());
        id.reserve(hit_exps.size());
        const uint8_t * vbuf = s.cache.vram_buf(lb);
        for (int it = 0; it < (int) hit_exps.size(); ++it) {
            const int e = hit_exps[it];
            const int vslot = s.cache.slot_of(lb, e);
            const uint8_t * blob = vbuf + (size_t) vslot * blob_bytes;
            const int m = cnt[e], p0 = start[e];
            iu.push_back(TcItem{blob, p0, m, e});
            id.push_back(TcItem{blob + up_bytes, p0, m, e});
            for (int t0 = 0; t0 < m; t0 += Tile) bk.push_back(TcBlock{it, t0});
        }
        run_wave(iu, id, bk, s.tc_items_up.p, s.tc_items_dn.p, s.tc_blocks.p);
    }

    // Waves 1..N: double-buffered PCIe-streamed miss experts through V100 tensor cores!
    for (int wi = 0; wi < n_miss_waves; ++wi) {
        const int buf = wi & 1;
        CUDA_CHECK(cudaStreamWaitEvent(s.st, s.cache.pf_ready(buf), 0));
        if (wi + 1 < n_miss_waves) {
            const int nxt = buf ^ 1;
            if (wi >= 1) CUDA_CHECK(cudaStreamWaitEvent(s.cache.pf_copy_st(), s.cache.pf_done(nxt), 0));
            dma_wave(wi + 1, nxt);
        }
        const int i0 = wi * stage_cap;
        const int i1 = std::min((int) miss_exps.size(), i0 + stage_cap);
        const uint8_t * sbuf = s.cache.pf_stage(buf);
        std::vector<TcItem> iu, id;
        std::vector<TcBlock> bk;
        iu.reserve(i1 - i0);
        id.reserve(i1 - i0);
        for (int j = i0; j < i1; ++j) {
            const int it = j - i0;
            const int e = miss_exps[j];
            const uint8_t * blob = sbuf + (size_t) it * blob_bytes;
            const int m = cnt[e], p0 = start[e];
            iu.push_back(TcItem{blob, p0, m, e});
            id.push_back(TcItem{blob + up_bytes, p0, m, e});
            for (int t0 = 0; t0 < m; t0 += Tile) bk.push_back(TcBlock{it, t0});
        }
        run_wave(iu, id, bk, s.pf_items_up[buf].p, s.pf_items_dn[buf].p, s.pf_blocks[buf].p);
        CUDA_CHECK(cudaEventRecord(s.cache.pf_done(buf), s.st));
    }

    chonk_moe_tc_finish(a, s.st);
}

void ChonkEngine::offload_finish_swaps() {
    if (!offload_) return;
    for (auto & sp : stages_) sp->cache.finish_swaps(sp->st);
}

void ChonkEngine::offload_maybe_adapt() {
    if (!offload_ || opt_.adapt_every <= 0 || opt_.adapt_swaps <= 0) return;
    if (++adapt_step_ % opt_.adapt_every != 0) return;
    for (auto & sp : stages_) {
        DeviceScope ds(sp->dev);
        CUDA_CHECK(cudaStreamSynchronize(sp->st));
        sp->cache.start_swaps(host_store_, opt_.adapt_swaps, sp->st);
    }
}

// One block over T rows for a single slot `sl` at positions pos0..
void ChonkEngine::block(Stage & s, SlotState & sl, int bi, int T, int pos0, int buf, bool commit_all, bool graph_mode,
                        bool dsa_active, SlotState * gdp_override) {
    const ChonkConfig & c = cfg_;
    const ChonkBlock & B = s.W.blocks[bi - s.W.b0];
    const int lb = bi - s.W.b0, E = c.E;
    const bool dec = T <= kMaxGemvRows;
    cudaStream_t st = s.st;
    const int * d_pos_p = s.d_pos.p + buf;
    SlotState & gsl = gdp_override ? *gdp_override : sl;

    static const bool moe_side = env_int("BNK_CHONK_MOE_SIDE", 1) != 0;
    static const bool mma_can_fp16 = !(getenv("BNK_GEMV_MMA_MIN") &&
                                       (atoi(getenv("BNK_GEMV_MMA_MIN")) <= 0 || atoi(getenv("BNK_GEMV_MMA_MIN")) > 4));
    const bool fp16_only = dec && T >= 4 && mma_can_fp16;
    const bool overlap_moe = dec && B.ffn == 'E' && moe_side;
    float * h_out = (B.mixer == 'M' || (B.idx_wq.valid() && dsa_active)) ? s.h.p : nullptr;

    if (fp16_only) {
        s.act.T = T; s.act.cols = s.act.cols_pad = E; s.act.h = s.acth.p;
        s.act_sc.T = T; s.act_sc.cols = s.act_sc.cols_pad = E; s.act_sc.h = s.act_sch.p;
    }
    if (B.ffn == 'E') {
        chonk_wide(s.S_cur, T, E, s.pend_wr, s.pend_u, s.pend_u2,
                   B.attn_rd, B.attn_norm, h_out,
                   &B.sc_rd, B.sc_norm, s.sc, c.eps, st,
                   (dec && !fp16_only) ? &s.act : nullptr, (dec && !fp16_only) ? &s.act_sc : nullptr,
                   fp16_only ? s.acth.p : (dec ? nullptr : s.gemm.xbuf()),
                   fp16_only ? s.act_sch.p : (dec ? nullptr : s.xh_sc.p));
    } else {
        chonk_wide(s.S_cur, T, E, s.pend_wr, s.pend_u, s.pend_u2,
                   B.attn_rd, B.attn_norm, h_out,
                   nullptr, nullptr, nullptr, c.eps, st,
                   (dec && !fp16_only) ? &s.act : nullptr, nullptr,
                   fp16_only ? s.acth.p : (dec ? nullptr : s.gemm.xbuf()), nullptr);
    }
    s.pend_wr = nullptr;

    // Latent-Shortcut MoE reads s.sc / s.act_sc at the block start and has zero dependency on the mixer or shared expert:
    // launch the entire routed MoE branch on side stream s.sb immediately so it overlaps the entire mixer + shared expert!
    if (overlap_moe) {
        CUDA_CHECK(cudaEventRecord(s.ev_fork, st));
        CUDA_CHECK(cudaStreamWaitEvent(s.sb, s.ev_fork, 0));
        if (offload_) {
            moe_offload_decode_start(s, lb, T, fp16_only, s.sb);
        } else {
            gemv(B.router, nullptr, s.sc, E, T, s.rlog, c.n_exp, false, s.sb);
            gemv(B.lat_down, &s.act_sc, nullptr, 0, T, s.lat, c.L, false, s.sb);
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
            a.out_h = fp16_only ? s.act_sch.p : nullptr;
            a.ids = s.mids;
            a.w = s.mw;
            a.plan = s.mplan;
            a.q = s.mq;
            a.qd = s.mqd;
            a.y = s.my;
            a.out = nullptr;
            chonk_moe(a, s.sb);
            gemv(B.lat_up, &s.act_sc, nullptr, 0, T, s.u_moe, E, false, s.sb);
        }
    }

    if (B.mixer == 'M') {
        const int H = c.gdp_h, K = c.gdp_k, V = c.gdp_v, NH = c.gdp_nh, C = c.gdp_conv_ch(), OD = c.gdp_od();
        const int NZ = C + OD;
        if (dec) mm_q(s, B.qkvz, s.act, T, s.proj, NZ);
        else s.gemm.run_h(B.qkvz, s.gemm.xbuf(), E, T, s.proj, NZ);
        mm_f32(s, B.db, s.h, E, T, s.dbb, H * (1 + NH));
        chonk_conv_silu_l2norm(s.proj, NZ, gsl.conv[lb], commit_all ? nullptr : gsl.conv_win[lb].p, commit_all,
                               B.conv_w, s.cy, T, C, H + H * NH, K, 1e-6f, st);
        chonk_gdp_rec_fused(s.cy, C, s.dbb, H * (1 + NH), B.a_log, B.dt_bias, gsl.ssm[lb],
                            (commit_all || T <= 1) ? nullptr : gsl.ssm_hist[lb].p, s.o, T, H, K, V, NH, st,
                            (!dec && commit_all) ? (float *) s.tc_hh.p : nullptr);
        if (fp16_only) { s.act.T = T; s.act.cols = s.act.cols_pad = OD; s.act.h = s.acth.p; }
        chonk_gated_norm(s.o, s.proj.p + C, NZ, B.o_norm, nullptr, T, H, V, c.eps, st,
                         (dec && !fp16_only) ? &s.act : nullptr,
                         fp16_only ? s.acth.p : (dec ? nullptr : s.gemm.xbuf()));
        if (dec) mm_q(s, B.gdp_out, s.act, T, s.u, E);
        else s.gemm.run_h(B.gdp_out, s.gemm.xbuf(), OD, T, s.u, E);
    } else {
        const int QD = c.q_dim(), D = c.head_dim, IH = c.idx_heads, ID = c.idx_dim;
        const bool has_idx = B.idx_wq.valid();
        const int tail_w = 2 * D + (has_idx ? ID : 0);
        const int W_all = QD + tail_w;
        const bool use_bnkv = kv_bnkv();
        half * kc = use_bnkv ? sl.bnkv[lb].host_k : sl.kc[lb].as<half>();
        half * vc = use_bnkv ? sl.bnkv[lb].host_v : sl.vc[lb].as<half>();
        half * ikc = has_idx ? sl.ikc[lb].as<half>() : nullptr;
        if (dec) {
            GemvSplit sp;
            sp.r1 = QD;
            sp.y2 = s.proj.p;
            sp.ldy2 = tail_w;
            mm_q(s, B.qkv, s.act, T, s.q, QD, sp);
            if (use_bnkv) {
                if (ikc)
                    chonk_mqa_kv_ik_store(s.proj.p, tail_w, nullptr, nullptr, ikc, B.idx_k_norm, B.idx_k_norm_b,
                                          c.idx_eps, d_pos_p, pos0, T, D, ID, st);
                bnkv_store_kv(s.proj.p, s.proj.p + D, sl.bnkv[lb], T, 1, D, d_pos_p, pos0, st, tail_w, tail_w);
            } else {
                chonk_mqa_kv_ik_store(s.proj.p, tail_w, kc, vc, ikc, B.idx_k_norm, B.idx_k_norm_b, c.idx_eps,
                                      d_pos_p, pos0, T, D, ID, st);
            }
        } else {
            s.gemm.run_h(B.qkv, s.gemm.xbuf(), E, T, s.proj, W_all);
            if (use_bnkv) {
                if (ikc)
                    chonk_mqa_kv_ik_store(s.proj.p + QD, W_all, nullptr, nullptr, ikc, B.idx_k_norm, B.idx_k_norm_b,
                                          c.idx_eps, d_pos_p, pos0, T, D, ID, st);
                if (sl.bnkv[lb].needs_dequant_prefill() && !sl.bnkv_mean_frozen[lb] && pos0 == 0 && T >= kBnkvMeanWarmup) {
                    bnkv_freeze_from_f32(s.proj.p, s.proj.p + QD, s.proj.p + QD + D, sl.bnkv[lb], c.n_head, 1, D,
                                         kBnkvSinks, kBnkvMeanWarmup, st, W_all, W_all, W_all);
                    sl.bnkv_mean_frozen[lb] = 1;
                    sl.bnkv[lb].mu_frozen = true;
                }
                bnkv_store_kv(s.proj.p + QD, s.proj.p + QD + D, sl.bnkv[lb], T, 1, D, d_pos_p, pos0, st, W_all, W_all);
            } else {
                chonk_mqa_kv_ik_store(s.proj.p + QD, W_all, kc, vc, ikc, B.idx_k_norm, B.idx_k_norm_b, c.idx_eps,
                                      d_pos_p, pos0, T, D, ID, st);
            }
        }
        if (use_bnkv && !graph_mode && !sl.bnkv_mean_frozen[lb] && pos0 + T >= kBnkvMeanWarmup) {
            bnkv_freeze_mean_and_repack(sl.bnkv[lb], 1, D, kBnkvSinks, kBnkvMeanWarmup, pos0 + T, st);
            sl.bnkv_mean_frozen[lb] = 1;
            sl.bnkv[lb].mu_frozen = true;
        }
        if (use_bnkv && !dec && sl.bnkv[lb].zero_host() && sl.bnkv_mean_frozen[lb] && T >= 64) {
            bnkv_prefill_pin_salient(s.proj.p, s.proj.p + QD, s.proj.p + QD + D, sl.bnkv[lb], T, c.n_head, 1, D,
                                     pos0, 1.f / std::sqrt((float) D), false, s.bnkv_sc.sal_scratch, st, W_all, W_all, W_all);
        }
        if (use_bnkv && !dec && sl.bnkv[lb].needs_dequant_prefill()) {
            sl.bnkv[lb].pf_k = s.proj.p + QD; sl.bnkv[lb].pf_v = s.proj.p + QD + D;
            sl.bnkv[lb].pf_pos0 = pos0; sl.bnkv[lb].pf_n = T; sl.bnkv[lb].pf_ldk = W_all; sl.bnkv[lb].pf_ldv = W_all;
        }
        const float scale = 1.f / std::sqrt((float) D);
        bool ao_quantized = false;
        if (has_idx && dsa_active) {
            const int K = c.idx_topk;
            const float wscale = 1.f / std::sqrt((float) ID * IH);
            if (fp16_only) { s.act.T = T; s.act.cols = s.act.cols_pad = E; s.act.h = s.acth.p; }
            chonk_layernorm(s.h, E, B.idx_q_norm, B.idx_q_norm_b, nullptr, E, T, E, c.idx_eps, st,
                            (dec && !fp16_only) ? &s.act : nullptr,
                            fp16_only ? s.acth.p : (dec ? nullptr : s.gemm.xbuf()));
            if (dec) mm_q(s, B.idx_wq, s.act, T, s.iq, IH * ID);
            else s.gemm.run_h(B.idx_wq, s.gemm.xbuf(), E, T, s.iq, IH * ID);
            mm_f32(s, B.idx_wts, s.h, E, T, s.iw, IH);
            if (dec) {
                const int sp_n = T == 1 ? 64 : (T <= 4 ? 32 : kDsaSplits);
                chonk_dsa_select(s.iq, s.iw, wscale, ikc, T, IH, ID, pos0, K, s.iscore, opt_.max_ctx,
                                 s.isel, s.icnt, st, graph_mode ? d_pos_p : nullptr, opt_.max_ctx, s.dsa_topk_scratch.p);
                if (use_bnkv) {
                    bnkv_sparse_decode(s.q, sl.bnkv[lb], nullptr, s.isel, s.icnt, s.ao, T, c.n_head, 1, D, 1, K, false,
                                       d_pos_p, pos0, scale, s.bnkv_sc, st);
                } else {
                    if (fp16_only) { s.act.T = T; s.act.cols = s.act.cols_pad = QD; s.act.h = s.acth.p; }
                    chonk_sparse_attn(s.q, kc, vc, s.isel, s.icnt, K, T, c.n_head, D, scale, nullptr,
                                      s.sp_scratch, sp_n, st, QD, fp16_only ? nullptr : &s.act,
                                      fp16_only ? s.acth.p : nullptr, chonk_q8());
                    ao_quantized = true;
                }
            } else {
                const int active_ld = ((pos0 + T) + 31) & ~31;
                const int step_rows = std::max(1, std::min(T, (int) (s.iscore.n / (size_t) active_ld)));
                for (int r0 = 0; r0 < T; r0 += step_rows) {
                    const int n = std::min(step_rows, T - r0);
                    chonk_dsa_select_tc(s.gemm, s.iq.p + (size_t) r0 * IH * ID, s.iw.p + (size_t) r0 * IH, wscale,
                                        ikc, n, IH, ID, pos0 + r0, K, s.iscore, active_ld, s.gemm.xbuf(),
                                        s.hbuf.p, (int) s.hbuf.n, s.isel.p + (size_t) r0 * K, s.icnt.p + r0, st);
                }
                if (use_bnkv) {
                    chonk_sparse_attn_staged(s.proj, sl.bnkv_host_k[lb], sl.bnkv_host_v[lb], s.bnkv_pf_k, s.bnkv_pf_v,
                                             s.isel, s.icnt, s.bnkv_pf_sel, s.bnkv_pf_cnt, s.bnkv_pf_acc, K, pos0 + T, T,
                                             c.n_head, D, scale, nullptr, st, W_all, s.gemm.xbuf(), &sl.bnkv[lb]);
                } else {
                    chonk_sparse_attn(s.proj, kc, vc, s.isel, s.icnt, K, T, c.n_head, D, scale, nullptr,
                                      s.sp_scratch, 1, st, W_all, nullptr, s.gemm.xbuf(), chonk_q8());
                }
            }
        } else {
            if (dec && use_bnkv) {
                bnkv_attn_decode(s.q, sl.bnkv[lb], nullptr, s.ao, T, c.n_head, 1, D, d_pos_p, pos0, scale, s.bnkv_sc, st);
            } else {
                const half * kc_use = kc;
                const half * vc_use = vc;
                if (!dec && use_bnkv && pos0 + T <= kChonkBnkvStageToks) {
                    if (sl.bnkv[lb].needs_dequant_prefill()) {
                        bnkv_dequant_to_f16(sl.bnkv[lb], 1, D, 0, pos0 + T, s.bnkv_pf_k.p, s.bnkv_pf_v.p, st);
                    } else {
                        const size_t bytes = (size_t) (pos0 + T) * D * sizeof(half);
                        CUDA_CHECK(cudaMemcpyAsync(s.bnkv_pf_k.p, sl.bnkv_host_k[lb], bytes, cudaMemcpyHostToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(s.bnkv_pf_v.p, sl.bnkv_host_v[lb], bytes, cudaMemcpyHostToDevice, st));
                    }
                    kc_use = s.bnkv_pf_k.p;
                    vc_use = s.bnkv_pf_v.p;
                }
                const bool ok = dec
                                    ? attention_decode_tc(s.q, kc, vc, nullptr, s.ao, T, c.n_head, 1, D, d_pos_p, scale,
                                                          s.attn_scratch, st)
                                    : attention_prefill_tc(s.proj, kc_use, vc_use, nullptr, nullptr, T, c.n_head, 1, D,
                                                           pos0, scale, st, W_all, s.gemm.xbuf());
                if (!ok) throw std::runtime_error("nemochonk: attention kernel unsupported");
            }
        }
        if (use_bnkv) { sl.bnkv[lb].pf_k = nullptr; sl.bnkv[lb].pf_v = nullptr; sl.bnkv[lb].pf_n = 0; }
        if (dec) {
            if (!ao_quantized) {
                if (fp16_only) {
                    s.act.T = T; s.act.cols = s.act.cols_pad = QD; s.act.h = s.acth.p;
                    f32_to_f16(s.ao, s.acth.p, (int64_t) T * QD, st);
                } else {
                    quantize_act(s.ao, QD, T, QD, s.act, st);
                }
            }
            mm_q(s, B.attn_out, s.act, T, s.u, E);
        } else {
            s.gemm.run_h(B.attn_out, s.gemm.xbuf(), QD, T, s.u, E);
        }
    }

    if (!B.ffn) {
        s.pend_wr = &B.attn_wr;
        s.pend_u = s.u;
        s.pend_u2 = nullptr;
        return;
    }

    if (fp16_only) { s.act.T = T; s.act.cols = s.act.cols_pad = E; s.act.h = s.acth.p; }
    chonk_wide(s.S_cur, T, E, &B.attn_wr, s.u, nullptr, B.ffn_rd, B.ffn_norm, nullptr,
               nullptr, nullptr, nullptr, c.eps, st,
               (dec && !fp16_only) ? &s.act : nullptr, nullptr,
               fp16_only ? s.acth.p : (dec ? nullptr : s.gemm.xbuf()), nullptr);

    if (B.ffn == '-') {
        if (dec) {
            mm_q(s, B.up, s.act, T, s.hbuf, c.F_dense);
            if (fp16_only) { s.act.T = T; s.act.cols = s.act.cols_pad = c.F_dense; s.act.h = s.acth.p; }
            chonk_relu2c_out(s.hbuf, c.F_dense, T, c.F_dense, c.clamp, fp16_only ? nullptr : &s.act,
                             fp16_only ? s.acth.p : nullptr, st);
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

    if (dec) {
        gemv(B.sh_up, &s.act, nullptr, 0, T, s.hbuf, c.F_shared, false, st);
        if (fp16_only) { s.act.T = T; s.act.cols = s.act.cols_pad = c.F_shared; s.act.h = s.acth.p; }
        chonk_relu2c_out(s.hbuf, c.F_shared, T, c.F_shared, c.clamp, fp16_only ? nullptr : &s.act,
                         fp16_only ? s.acth.p : nullptr, st);
        gemv(B.sh_down, &s.act, nullptr, 0, T, s.u2, E, false, st);

        if (overlap_moe) {
            if (offload_) moe_offload_decode_finish(s, lb, T, fp16_only, s.u_moe, s.sb);
            CUDA_CHECK(cudaEventRecord(s.ev_join, s.sb));
            CUDA_CHECK(cudaStreamWaitEvent(st, s.ev_join, 0));
            s.pend_wr = &B.ffn_wr;
            s.pend_u = s.u_moe;
            s.pend_u2 = s.u2;
            return;
        }

        if (offload_) {
            moe_offload_decode_start(s, lb, T, fp16_only, st);
            moe_offload_decode_finish(s, lb, T, fp16_only, s.u, st);
        } else {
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
            a.out_h = fp16_only ? s.act_sch.p : nullptr;
            a.ids = s.mids;
            a.w = s.mw;
            a.plan = s.mplan;
            a.q = s.mq;
            a.qd = s.mqd;
            a.y = s.my;
            a.out = nullptr;
            chonk_moe(a, st);
            mm_q(s, B.lat_up, s.act_sc, T, s.u, E);
        }
    } else {
        s.gemm.run_h(B.sh_up, s.gemm.xbuf(), E, T, s.hbuf, c.F_shared);
        chonk_relu2c_out(s.hbuf, c.F_shared, T, c.F_shared, c.clamp, nullptr, s.gemm.xbuf(), st);
        s.gemm.run_h(B.sh_down, s.gemm.xbuf(), c.F_shared, T, s.u2, E);

        mm_f32(s, B.router, s.sc, E, T, s.rlog, c.n_exp);
        s.gemm.run_h(B.lat_down, s.xh_sc, E, T, s.lat, c.L);

        if (offload_) {
            moe_offload_prefill(s, lb, T);
        } else {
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
        }

        s.gemm.run_h(B.lat_up, s.gemm.xbuf(), c.L, T, s.u, E);
    }

    s.pend_wr = &B.ffn_wr;
    s.pend_u = s.u;
    s.pend_u2 = s.u2;
}

// Multi-slot batched decode block over T_tot <= kChonkWin rows spanning multiple conversation slots.
// All dense/MoE/projection GEMVs run batched across all T_tot rows; only stateful GDP/MQA ops loop per span.
void ChonkEngine::block_batch(Stage & s, int bi, const std::vector<WinSpan> & spans, int T_tot) {
    const ChonkConfig & c = cfg_;
    const ChonkBlock & B = s.W.blocks[bi - s.W.b0];
    const int lb = bi - s.W.b0, E = c.E;
    cudaStream_t st = s.st;

    static const bool moe_side = env_int("BNK_CHONK_MOE_SIDE", 1) != 0;
    static const bool mma_can_fp16 = !(getenv("BNK_GEMV_MMA_MIN") &&
                                       (atoi(getenv("BNK_GEMV_MMA_MIN")) <= 0 || atoi(getenv("BNK_GEMV_MMA_MIN")) > 4));
    const bool fp16_only = T_tot >= 4 && mma_can_fp16;
    const bool overlap_moe = B.ffn == 'E' && moe_side;
    s.act.h = T_tot >= 4 ? s.acth.p : nullptr;
    s.act_sc.h = T_tot >= 4 ? s.act_sch.p : nullptr;
    if (fp16_only) {
        s.act.T = T_tot; s.act.cols = s.act.cols_pad = E;
        s.act_sc.T = T_tot; s.act_sc.cols = s.act_sc.cols_pad = E;
    }
    if (B.ffn == 'E') {
        chonk_wide(s.S_cur, T_tot, E, s.pend_wr, s.pend_u, s.pend_u2,
                   B.attn_rd, B.attn_norm, s.h,
                   &B.sc_rd, B.sc_norm, s.sc, c.eps, st,
                   fp16_only ? nullptr : &s.act, fp16_only ? nullptr : &s.act_sc,
                   fp16_only ? s.acth.p : nullptr, fp16_only ? s.act_sch.p : nullptr);
    } else {
        chonk_wide(s.S_cur, T_tot, E, s.pend_wr, s.pend_u, s.pend_u2,
                   B.attn_rd, B.attn_norm, s.h,
                   nullptr, nullptr, nullptr, c.eps, st,
                   fp16_only ? nullptr : &s.act, nullptr,
                   fp16_only ? s.acth.p : nullptr, nullptr);
    }
    s.pend_wr = nullptr;

    if (overlap_moe) {
        CUDA_CHECK(cudaEventRecord(s.ev_fork, st));
        CUDA_CHECK(cudaStreamWaitEvent(s.sb, s.ev_fork, 0));
        if (offload_) {
            moe_offload_decode_start(s, lb, T_tot, fp16_only, s.sb);
        } else {
            gemv(B.router, nullptr, s.sc, E, T_tot, s.rlog, c.n_exp, false, s.sb);
            gemv(B.lat_down, &s.act_sc, nullptr, 0, T_tot, s.lat, c.L, false, s.sb);
            ChonkMoe a;
            a.logits = s.rlog;
            a.bias = B.exp_bias;
            a.w_scale = c.w_scale;
            a.T = T_tot;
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
            a.out_h = fp16_only ? s.act_sch.p : nullptr;
            a.ids = s.mids;
            a.w = s.mw;
            a.plan = s.mplan;
            a.q = s.mq;
            a.qd = s.mqd;
            a.y = s.my;
            a.out = nullptr;
            chonk_moe(a, s.sb);
            gemv(B.lat_up, &s.act_sc, nullptr, 0, T_tot, s.u_moe, E, false, s.sb);
        }
    }

    if (B.mixer == 'M') {
        const int H = c.gdp_h, K = c.gdp_k, V = c.gdp_v, NH = c.gdp_nh, C = c.gdp_conv_ch(), OD = c.gdp_od();
        const int NZ = C + OD, DBW = H * (1 + NH);
        mm_q(s, B.qkvz, s.act, T_tot, s.proj, NZ);
        mm_f32(s, B.db, s.h, E, T_tot, s.dbb, DBW);
        for (const WinSpan & w : spans) {
            SlotState & sl = *s.slots[w.slot];
            chonk_conv_silu_l2norm(s.proj.p + (size_t) w.r0 * NZ, NZ, sl.conv[lb],
                                   w.commit_all ? nullptr : sl.conv_win[lb].p, w.commit_all,
                                   B.conv_w, s.cy.p + (size_t) w.r0 * C, w.T, C, H + H * NH, K, 1e-6f, st);
            chonk_gdp_rec_fused(s.cy.p + (size_t) w.r0 * C, C, s.dbb.p + (size_t) w.r0 * DBW, DBW,
                                B.a_log, B.dt_bias, sl.ssm[lb],
                                (w.commit_all || w.T <= 1) ? nullptr : sl.ssm_hist[lb].p,
                                s.o.p + (size_t) w.r0 * OD, w.T, H, K, V, NH, st);
        }
        if (fp16_only) { s.act.T = T_tot; s.act.cols = s.act.cols_pad = OD; s.act.h = s.acth.p; }
        chonk_gated_norm(s.o, s.proj.p + C, NZ, B.o_norm, nullptr, T_tot, H, V, c.eps, st,
                         fp16_only ? nullptr : &s.act, fp16_only ? s.acth.p : nullptr);
        mm_q(s, B.gdp_out, s.act, T_tot, s.u, E);
    } else {
        const int QD = c.q_dim(), D = c.head_dim, IH = c.idx_heads, ID = c.idx_dim;
        const bool has_idx = B.idx_wq.valid();
        const int tail_w = 2 * D + (has_idx ? ID : 0);
        GemvSplit sp;
        sp.r1 = QD;
        sp.y2 = s.proj.p;
        sp.ldy2 = tail_w;
        mm_q(s, B.qkv, s.act, T_tot, s.q, QD, sp);
        const float scale = 1.f / std::sqrt((float) D);
        const float wscale = 1.f / std::sqrt((float) ID * IH);
        const bool use_bnkv = kv_bnkv();
        for (size_t wi = 0; wi < spans.size(); ++wi) {
            const WinSpan & w = spans[wi];
            SlotState & sl = *s.slots[w.slot];
            half * kc = use_bnkv ? sl.bnkv[lb].host_k : sl.kc[lb].as<half>();
            half * vc = use_bnkv ? sl.bnkv[lb].host_v : sl.vc[lb].as<half>();
            half * ikc = has_idx ? sl.ikc[lb].as<half>() : nullptr;
            if (use_bnkv) {
                if (ikc)
                    chonk_mqa_kv_ik_store(s.proj.p + (size_t) w.r0 * tail_w, tail_w, nullptr, nullptr, ikc,
                                          B.idx_k_norm, B.idx_k_norm_b, c.idx_eps, nullptr, w.pos0, w.T, D, ID, st);
                bnkv_store_kv(s.proj.p + (size_t) w.r0 * tail_w, s.proj.p + (size_t) w.r0 * tail_w + D, sl.bnkv[lb],
                              w.T, 1, D, nullptr, w.pos0, st, tail_w, tail_w);
                if (!sl.bnkv_mean_frozen[lb] && w.pos0 + w.T >= kBnkvMeanWarmup) {
                    bnkv_freeze_mean_and_repack(sl.bnkv[lb], 1, D, kBnkvSinks, kBnkvMeanWarmup, w.pos0 + w.T, st);
                    sl.bnkv_mean_frozen[lb] = 1;
                }
            } else {
                chonk_mqa_kv_ik_store(s.proj.p + (size_t) w.r0 * tail_w, tail_w, kc, vc, ikc, B.idx_k_norm,
                                      B.idx_k_norm_b, c.idx_eps, nullptr, w.pos0, w.T, D, ID, st);
            }
            if (has_idx && w.dsa_active) {
                s.act.h = w.T >= 4 ? s.acth.p : nullptr;
                chonk_layernorm(s.h.p + (size_t) w.r0 * E, E, B.idx_q_norm, B.idx_q_norm_b, nullptr, E, w.T, E,
                                c.idx_eps, st, &s.act);
                mm_q(s, B.idx_wq, s.act, w.T, s.iq, IH * ID);
                mm_f32(s, B.idx_wts, s.h.p + (size_t) w.r0 * E, E, w.T, s.iw, IH);
                chonk_dsa_select(s.iq, s.iw, wscale, ikc, w.T, IH, ID, w.pos0, c.idx_topk, s.iscore, opt_.max_ctx,
                                 s.isel, s.icnt, st, nullptr, opt_.max_ctx, s.dsa_topk_scratch.p);
                if (use_bnkv) {
                    bnkv_sparse_decode(s.q.p + (size_t) w.r0 * QD, sl.bnkv[lb], nullptr, s.isel, s.icnt,
                                       s.ao.p + (size_t) w.r0 * QD, w.T, c.n_head, 1, D, 1, c.idx_topk, false, nullptr,
                                       w.pos0, scale, s.bnkv_sc, st);
                } else {
                    const int sp_n = w.T == 1 ? 64 : (w.T <= 4 ? 32 : kDsaSplits);
                    chonk_sparse_attn(s.q.p + (size_t) w.r0 * QD, kc, vc, s.isel, s.icnt, c.idx_topk, w.T, c.n_head, D,
                                      scale, s.ao.p + (size_t) w.r0 * QD, s.sp_scratch, sp_n, st, QD, nullptr, nullptr, chonk_q8());
                }
            } else {
                if (use_bnkv) {
                    bnkv_attn_decode(s.q.p + (size_t) w.r0 * QD, sl.bnkv[lb], nullptr, s.ao.p + (size_t) w.r0 * QD,
                                     w.T, c.n_head, 1, D, s.d_pos_batch.p + wi, w.pos0, scale, s.bnkv_sc, st);
                } else {
                    const bool ok = attention_decode_tc(s.q.p + (size_t) w.r0 * QD, kc, vc, nullptr,
                                                        s.ao.p + (size_t) w.r0 * QD, w.T, c.n_head, 1, D,
                                                        s.d_pos_batch.p + wi, scale, s.attn_scratch, st);
                    if (!ok) throw std::runtime_error("nemochonk: attention kernel unsupported");
                }
            }
        }
        s.act.h = T_tot >= 4 ? s.acth.p : nullptr;
        if (fp16_only) {
            s.act.T = T_tot; s.act.cols = s.act.cols_pad = QD;
            f32_to_f16(s.ao, s.acth.p, (int64_t) T_tot * QD, st);
        } else {
            quantize_act(s.ao, QD, T_tot, QD, s.act, st);
        }
        mm_q(s, B.attn_out, s.act, T_tot, s.u, E);
    }

    if (!B.ffn) {
        s.pend_wr = &B.attn_wr;
        s.pend_u = s.u;
        s.pend_u2 = nullptr;
        return;
    }

    if (fp16_only) { s.act.T = T_tot; s.act.cols = s.act.cols_pad = E; s.act.h = s.acth.p; }
    chonk_wide(s.S_cur, T_tot, E, &B.attn_wr, s.u, nullptr, B.ffn_rd, B.ffn_norm, nullptr,
               nullptr, nullptr, nullptr, c.eps, st, fp16_only ? nullptr : &s.act, nullptr,
               fp16_only ? s.acth.p : nullptr, nullptr);

    if (B.ffn == '-') {
        mm_q(s, B.up, s.act, T_tot, s.hbuf, c.F_dense);
        if (fp16_only) { s.act.T = T_tot; s.act.cols = s.act.cols_pad = c.F_dense; s.act.h = s.acth.p; }
        chonk_relu2c_out(s.hbuf, c.F_dense, T_tot, c.F_dense, c.clamp, fp16_only ? nullptr : &s.act,
                         fp16_only ? s.acth.p : nullptr, st);
        mm_q(s, B.down, s.act, T_tot, s.u2, E);
        s.pend_wr = &B.ffn_wr;
        s.pend_u = s.u2;
        s.pend_u2 = nullptr;
        return;
    }

    gemv(B.sh_up, &s.act, nullptr, 0, T_tot, s.hbuf, c.F_shared, false, st);
    if (fp16_only) { s.act.T = T_tot; s.act.cols = s.act.cols_pad = c.F_shared; s.act.h = s.acth.p; }
    chonk_relu2c_out(s.hbuf, c.F_shared, T_tot, c.F_shared, c.clamp, fp16_only ? nullptr : &s.act,
                     fp16_only ? s.acth.p : nullptr, st);
    gemv(B.sh_down, &s.act, nullptr, 0, T_tot, s.u2, E, false, st);

    if (overlap_moe) {
        if (offload_) moe_offload_decode_finish(s, lb, T_tot, fp16_only, s.u_moe, s.sb);
        CUDA_CHECK(cudaEventRecord(s.ev_join, s.sb));
        CUDA_CHECK(cudaStreamWaitEvent(st, s.ev_join, 0));
        s.pend_wr = &B.ffn_wr;
        s.pend_u = s.u_moe;
        s.pend_u2 = s.u2;
        return;
    }

    if (offload_) {
        moe_offload_decode_start(s, lb, T_tot, fp16_only, st);
        moe_offload_decode_finish(s, lb, T_tot, fp16_only, s.u, st);
    } else {
        mm_f32(s, B.router, s.sc, E, T_tot, s.rlog, c.n_exp);
        mm_q(s, B.lat_down, s.act_sc, T_tot, s.lat, c.L);
        ChonkMoe a;
        a.logits = s.rlog;
        a.bias = B.exp_bias;
        a.w_scale = c.w_scale;
        a.T = T_tot;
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
        mm_q(s, B.lat_up, s.act_sc, T_tot, s.u, E);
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
        static const bool mma_can_fp16 = !(getenv("BNK_GEMV_MMA_MIN") &&
                                           (atoi(getenv("BNK_GEMV_MMA_MIN")) <= 0 || atoi(getenv("BNK_GEMV_MMA_MIN")) > 4));
        const bool fp16_only = T >= 4 && mma_can_fp16;
        float * out_norm = (mtp_.loaded() && !mtp_.raw_mix_input()) ? s.res_out.p : nullptr;
        float * out_raw = (mtp_.loaded() && mtp_.raw_mix_input()) ? s.res_out.p : nullptr;
        if (fp16_only) { s.act.T = T; s.act.cols = s.act.cols_pad = E; s.act.h = s.acth.p; }
        chonk_wide(s.S_cur, T, E, s.pend_wr, s.pend_u, s.pend_u2, s.W.out_rd, s.W.output_norm, out_norm,
                   nullptr, nullptr, out_raw, c.eps, s.st, fp16_only ? nullptr : &s.act, nullptr,
                   fp16_only ? s.acth.p : nullptr, nullptr);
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

void ChonkEngine::enqueue_stage(size_t si, int slot, int T, int pos0, int buf, bool with_head, bool commit_all,
                                bool imgs, bool graph_mode, bool dsa_active, bool feed_mtp, bool wait_prev,
                                bool push_next, bool copy_done, bool save_emb, SlotState * gdp_override) {
    const ChonkConfig & c = cfg_;
    Stage & s = *stages_[si];
    SlotState & sl = *s.slots[slot];
    DeviceScope ds(s.dev);
    s.S_cur = s.S_buf[buf].p;
    if (T <= kMaxGemvRows) {
        s.act.h = T >= 4 ? s.acth.p : nullptr;
        s.act_sc.h = T >= 4 ? s.act_sch.p : nullptr;
    }
    if (si == 0) {
        CUDA_CHECK(cudaMemcpyAsync(s.d_pos.p + buf, h_tok_[buf] + chunk_, 4, cudaMemcpyHostToDevice, s.st));
        CUDA_CHECK(cudaMemcpyAsync(s.tok.p, h_tok_[buf], (size_t) T * 4, cudaMemcpyHostToDevice, s.st));
        float * emb_dst = (save_emb && s.emb_buf[buf].p) ? s.emb_buf[buf].p : s.x.p;
        dequant_gather(s.W.tok_embd, s.tok, T, emb_dst, s.st);
        if (imgs) images_->put_rows(seq_, pos0, T, emb_dst, s.st);
        chonk_wide_init(emb_dst, s.S_cur, T, c.E, s.st);
    } else if (copy_done) {
        CUDA_CHECK(cudaStreamWaitEvent(s.st, s.copied[buf], 0));
    } else if (wait_prev) {
        Stage & p = *stages_[si - 1];
        CUDA_CHECK(cudaStreamWaitEvent(s.st, p.done[buf], 0));
        if (!graph_mode) {
            CUDA_CHECK(cudaMemcpyAsync(s.d_pos.p + buf, h_tok_[buf] + chunk_, 4, cudaMemcpyHostToDevice, s.st));
            CUDA_CHECK(cudaMemcpyAsync(s.S_cur, p.S_buf[buf].p, (size_t) T * kChonkStreams * c.E * 4,
                                       cudaMemcpyDeviceToDevice, s.st));
            if (save_emb && s.emb_buf[buf].p && stages_[0]->emb_buf[buf].p)
                CUDA_CHECK(cudaMemcpyAsync(s.emb_buf[buf].p, stages_[0]->emb_buf[buf].p, (size_t) T * c.E * 4,
                                           cudaMemcpyDeviceToDevice, s.st));
            CUDA_CHECK(cudaEventRecord(s.copied[buf], s.st));
        }
    }
    for (int b = s.W.b0; b < s.W.b1; ++b) {
        block(s, sl, b, T, pos0, buf, commit_all, graph_mode, dsa_active, gdp_override);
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
        if (graph_mode || push_next) {
            Stage & nx = *stages_[si + 1];
            CUDA_CHECK(cudaMemcpyAsync(nx.S_buf[buf].p, s.S_cur, (size_t) T * kChonkStreams * c.E * 4,
                                       cudaMemcpyDeviceToDevice, s.st));
            CUDA_CHECK(cudaMemcpyAsync(nx.d_pos.p + buf, s.d_pos.p + buf, 4, cudaMemcpyDeviceToDevice, s.st));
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
        if (mtp_stage_ == 0 && stages_.size() > 1) {
            // MTP lives on GPU 0: DMA R_rows to GPU 0's R_buf[buf] so GPU 0 runs feed_prefill locally!
            CUDA_CHECK(cudaMemcpyAsync(stages_[0]->R_buf[buf].p, R_rows, (size_t) T * c.E * 4,
                                       cudaMemcpyDeviceToDevice, s.st));
        } else {
            ConvSlot & cs = *convs_[slot];
            mtp_.select(slot);
            const float * prev_R = (cs.mtp_pending_cell >= 0 && cs.mtp_pending_cell == pos0 - 1) ? cs.mtp_pending_R.p : nullptr;
            ChonkMtp::PrefillScratch psc{s.tok.p, s.h.p, s.u.p, s.proj.p};
            const float * emb_dev = (save_emb && s.emb_buf[buf].p) ? s.emb_buf[buf].p : nullptr;
            mtp_.feed_prefill(prev_R, R_rows, h_tok_[buf], T, pos0, s.gemm, psc, s.st, emb_dev);
            CUDA_CHECK(cudaMemcpyAsync(cs.mtp_pending_R.p, R_rows + (size_t) (T - 1) * c.E, (size_t) c.E * 4,
                                       cudaMemcpyDeviceToDevice, s.st));
            cs.mtp_pending_cell = pos0 + T - 1;
        }
    }
}

void ChonkEngine::stage_res_to_mtp(int T) {
    if (!mtp_.loaded() || mtp_stage_ != 0 || stages_.size() <= 1 || T <= 0) return;
    Stage & last = *stages_.back();
    Stage & s0 = *stages_[0];
    DeviceScope ds(last.dev);
    CUDA_CHECK(cudaMemcpyAsync(s0.res_stage.p, last.res_out.p, (size_t) T * cfg_.E * 4,
                               cudaMemcpyDeviceToDevice, last.st));
    CUDA_CHECK(cudaStreamSynchronize(last.st));
}

void ChonkEngine::feed_mtp_prefill_chunk(int slot, int buf, int n, int pos0) {
    if (!mtp_.loaded() || n <= 0) return;
    Stage & s0 = *stages_[0];
    DeviceScope ds0(s0.dev);
    ConvSlot & cs = *convs_[slot];
    mtp_.select(slot);
    const float * R_rows = s0.R_buf[buf].p;
    const float * prev_R = (cs.mtp_pending_cell >= 0 && cs.mtp_pending_cell == pos0 - 1) ? cs.mtp_pending_R.p : nullptr;
    ChonkMtp::PrefillScratch psc{s0.tok.p, s0.h.p, s0.u.p, s0.proj.p};
    const float * emb_dev = s0.emb_buf[buf].p;
    mtp_.feed_prefill(prev_R, R_rows, h_tok_[buf], n, pos0, s0.gemm, psc, s0.st, emb_dev);
    CUDA_CHECK(cudaMemcpyAsync(cs.mtp_pending_R.p, R_rows + (size_t) (n - 1) * cfg_.E, (size_t) cfg_.E * 4,
                               cudaMemcpyDeviceToDevice, s0.st));
    cs.mtp_pending_cell = pos0 + n - 1;
}

void ChonkEngine::enqueue_stage_batch(size_t si, const std::vector<WinSpan> & spans, int T_tot, int buf, bool with_head,
                                      bool wait_prev, bool push_next) {
    const ChonkConfig & c = cfg_;
    Stage & s = *stages_[si];
    DeviceScope ds(s.dev);
    s.S_cur = s.S_buf[buf].p;
    s.act.h = T_tot >= 4 ? s.acth.p : nullptr;
    s.act_sc.h = T_tot >= 4 ? s.act_sch.p : nullptr;
    for (size_t i = 0; i < spans.size(); ++i) h_pos_batch_[buf & 1][i] = spans[i].pos0;
    CUDA_CHECK(cudaMemcpyAsync(s.d_pos_batch.p, h_pos_batch_[buf & 1], spans.size() * 4, cudaMemcpyHostToDevice, s.st));
    if (si == 0) {
        CUDA_CHECK(cudaMemcpyAsync(s.tok.p, h_tok_[buf], (size_t) T_tot * 4, cudaMemcpyHostToDevice, s.st));
        dequant_gather(s.W.tok_embd, s.tok, T_tot, s.x, s.st);
        chonk_wide_init(s.x, s.S_cur, T_tot, c.E, s.st);
    } else if (wait_prev) {
        Stage & p = *stages_[si - 1];
        CUDA_CHECK(cudaStreamWaitEvent(s.st, p.done[buf], 0));
        CUDA_CHECK(cudaMemcpyAsync(s.S_cur, p.S_buf[buf].p, (size_t) T_tot * kChonkStreams * c.E * 4,
                                   cudaMemcpyDeviceToDevice, s.st));
    }
    for (int b = s.W.b0; b < s.W.b1; ++b) block_batch(s, b, spans, T_tot);
    if (si + 1 < stages_.size()) {
        flush_write(s, T_tot);
        if (push_next) {
            Stage & nx = *stages_[si + 1];
            CUDA_CHECK(cudaMemcpyAsync(nx.S_buf[buf].p, s.S_cur, (size_t) T_tot * kChonkStreams * c.E * 4,
                                       cudaMemcpyDeviceToDevice, s.st));
        }
        CUDA_CHECK(cudaEventRecord(s.done[buf], s.st));
    } else if (with_head && has_head_) {
        head(s, T_tot, 0, false);
    } else {
        flush_write(s, T_tot);
    }
}

void ChonkEngine::run(const int32_t * tokens, int T, bool with_head, bool commit_all, bool feed_mtp) {
    if (mtp_.loaded()) mtp_.sync_async();
    const ChonkConfig & c = cfg_;
    const int slot = cur_slot_;
    ConvSlot & cs = *convs_[slot];
    const int pos0 = (int) cs.history.size();
    if (T < 1 || T > chunk_) throw std::runtime_error("nemochonk: window out of range");
    if (pos0 + T > opt_.max_ctx) throw std::runtime_error("nemochonk: context full");
    ensure_ctx(slot, pos0 + T + kChonkWin);
    bool imgs = false;
    for (int t = 0; t < T; ++t) {
        imgs |= is_image_id(tokens[t]);
        h_tok_[0][t] = is_image_id(tokens[t]) ? 0 : tokens[t];
    }
    if (imgs) {
        if (!images()) throw std::runtime_error("nemochonk: an image in the prompt, but no vision encoder (mmproj)");
        seq_.assign(cs.history.begin(), cs.history.end());
        seq_.insert(seq_.end(), tokens, tokens + T);
    }
    h_tok_[0][chunk_] = pos0;
    cs.row0 = 0;
    const bool dsa_active = pos0 + T > c.idx_topk;
    const bool use_graph = graphs_on_ && T <= kChonkWin && with_head && !imgs && !dump_streams && !logits_hook && !feed_mtp;
    if (use_graph) freeze_bnkv_means(slot, pos0);
    const double t0 = now_ms();
    if (use_graph) {
        cudaGraphExec_t & g = cs.graphs[T][dsa_active ? 1 : 0][commit_all ? 1 : 0];
        Stage & s0 = *stages_[0];
        DeviceScope ds0(s0.dev);
        if (!g) {
            cudaGraph_t gr;
            CUDA_CHECK(cudaStreamBeginCapture(s0.st, cudaStreamCaptureModeThreadLocal));
            for (size_t si = 0; si < stages_.size(); ++si)
                enqueue_stage(si, slot, T, pos0, 0, true, commit_all, false, true, dsa_active, false, true, true);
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
        stage_res_to_mtp(logits_rows_);
    } else {
        const bool mtp_emb = feed_mtp && mtp_.loaded() && stages_.size() > 1 && stages_[0]->emb_buf[0].p != nullptr;
        for (size_t si = 0; si < stages_.size(); ++si)
            enqueue_stage(si, slot, T, pos0, 0, with_head, commit_all, imgs, false, dsa_active, feed_mtp, true, false,
                          false, mtp_emb);
        Stage & last = *stages_.back();
        {
            DeviceScope ds(last.dev);
            CUDA_CHECK(cudaStreamSynchronize(last.st));
        }
        if (feed_mtp && mtp_.loaded() && mtp_stage_ == 0 && stages_.size() > 1) {
            feed_mtp_prefill_chunk(slot, 0, T, pos0);
            Stage & s0 = *stages_[0];
            DeviceScope ds0(s0.dev);
            CUDA_CHECK(cudaStreamSynchronize(s0.st));
        }
        if (with_head && T <= kChonkWin) stage_res_to_mtp(logits_rows_);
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
    cs.history.insert(cs.history.end(), tokens, tokens + T);
}

void ChonkEngine::prefill(const std::vector<int32_t> & tokens) {
    const int slot = cur_slot_;
    ConvSlot & cs_slot = *convs_[slot];
    if (cs_slot.pending_T) throw std::runtime_error("nemochonk: prefill with a verify window pending");
    if (tokens.empty()) return;
    const int base_pos = (int) cs_slot.history.size();
    const size_t total = tokens.size();
    if (base_pos + (int) total > opt_.max_ctx) throw std::runtime_error("nemochonk: context full");
    ensure_ctx(slot, base_pos + (int) total + kChonkWin);

    if (images()) {
        DeviceScope d0(stages_[0]->dev);
        images_->encode_all(tokens.data(), (int) tokens.size());
    }
    const double t0 = now_ms();
    if (dump_streams) streams_dump.clear();

    static const bool pipe_on = env_int("BNK_CHONK_PIPE", 1) != 0;
    static const int pipe_min = env_int("BNK_CHONK_PIPE_MIN", 1024);
    // When another slot is concurrently active, serve.cpp interleaves decode rounds inside on_prefill_progress:
    // use synchronous per-chunk prefill so S_buf and GPU streams never collide with interleaved rounds.
    const bool interleave = on_prefill_progress && std::any_of(busy_slots_.begin(), busy_slots_.end(),
                                                               [slot](int other) { return other != slot; });

    if (pipe_on && !offload_ && stages_.size() >= 2 && !interleave && !dump_streams && !logits_hook &&
        total >= (size_t) std::max(pipe_min, 2 * kChonkWin + 2)) {
        const size_t nst = stages_.size();
        const int nbuf = nbufs_;
        int cs = chunk_;
        if ((int) total < (int) nst * chunk_) {
            const int parts = std::max((int) nst, (int) total / std::max(pipe_min, 256));
            cs = std::min(chunk_, std::max(kChonkWin + 1, (((int) total + parts - 1) / parts + 7) & ~7));
        }
        Stage & s0 = *stages_[0], & slast = *stages_.back();
        const bool any_imgs = std::any_of(tokens.begin(), tokens.end(), is_image_id);
        if (any_imgs) {
            if (!images()) throw std::runtime_error("nemochonk: an image in the prompt, but no vision encoder (mmproj)");
            seq_.assign(cs_slot.history.begin(), cs_slot.history.end());
            seq_.insert(seq_.end(), tokens.begin(), tokens.end());
        }
        const bool mtp_gpu0 = mtp_.loaded() && mtp_stage_ == 0;
        const bool mtp_emb = mtp_.loaded() && s0.emb_buf[0].p != nullptr && (mtp_gpu0 || slast.emb_buf[0].p != nullptr);
        int c_idx = 0;
        size_t slot_end[kChonkMaxBufs] = {};
        int pm_n[kChonkMaxBufs] = {}, pm_pos[kChonkMaxBufs] = {};
        int first_cs = cs;
        if (total >= (size_t) ((int) nst * cs) && cs >= 1024) {
            const int rem = (int) (total % (size_t) cs);
            if (rem >= 256 && rem <= 1024) first_cs = (rem + 7) & ~7;
            else first_cs = 512;
        }
        for (size_t i = 0; i < total; ++c_idx) {
            int cur_cs = (c_idx == 0) ? first_cs : cs;
            const size_t left = total - i;
            if (c_idx > 0 && left > (size_t) cs && left - (size_t) cs < 256) cur_cs = (((int) ((left + 1) / 2)) + 7) & ~7;
            const int n = (int) std::min<size_t>(cur_cs, left);
            const bool last_chunk = (i + n >= total);
            const int pos0 = base_pos + (int) i;
            const int buf = c_idx % nbuf;
            const bool dsa_active = pos0 + n > cfg_.idx_topk;
            if (c_idx >= nbuf) {
                DeviceScope dsl(slast.dev);
                CUDA_CHECK(cudaEventSynchronize(slast.chunk_done[buf]));
                if (on_prefill_progress) on_prefill_progress(slot_end[buf], total);
                // When MTP lives on GPU 0, feed chunk c_idx-nbuf locally on GPU 0 before reusing buf!
                if (mtp_gpu0 && pm_n[buf] > 0) {
                    feed_mtp_prefill_chunk(slot, buf, pm_n[buf], pm_pos[buf]);
                    pm_n[buf] = 0;
                }
            }
            bool chunk_imgs = false;
            for (int t = 0; t < n; ++t) {
                const int32_t tk = tokens[i + t];
                chunk_imgs |= is_image_id(tk);
                h_tok_[buf][t] = is_image_id(tk) ? 0 : tk;
            }
            h_tok_[buf][chunk_] = pos0;
            if (c_idx >= nbuf) {
                DeviceScope ds0(s0.dev);
                CUDA_CHECK(cudaStreamWaitEvent(s0.st, stages_[1]->copied[buf], 0));
            }
            enqueue_stage(0, slot, n, pos0, buf, false, true, chunk_imgs, false, dsa_active, false, true, false, false,
                          mtp_emb);
            // Dedicated P2P DMA copy stream on every downstream stage: overlaps S_cur transfer with compute across all N GPUs!
            for (size_t si = 1; si < nst; ++si) {
                Stage & sp = *stages_[si - 1];
                Stage & sc = *stages_[si];
                const bool is_last = (si + 1 == nst);
                {
                    DeviceScope dsc(sc.dev);
                    CUDA_CHECK(cudaStreamWaitEvent(sc.copy_st, sp.done[buf], 0));
                    if (c_idx >= nbuf) {
                        CUDA_CHECK(cudaStreamWaitEvent(sc.copy_st, sc.chunk_done[buf], 0));
                        if (!is_last) CUDA_CHECK(cudaStreamWaitEvent(sc.copy_st, stages_[si + 1]->copied[buf], 0));
                    }
                    CUDA_CHECK(cudaMemcpyAsync(sc.d_pos.p + buf, h_tok_[buf] + chunk_, 4, cudaMemcpyHostToDevice, sc.copy_st));
                    CUDA_CHECK(cudaMemcpyAsync(sc.S_buf[buf].p, sp.S_buf[buf].p, (size_t) n * kChonkStreams * cfg_.E * 4,
                                               cudaMemcpyDeviceToDevice, sc.copy_st));
                    if (is_last && mtp_emb && !mtp_gpu0)
                        CUDA_CHECK(cudaMemcpyAsync(sc.emb_buf[buf].p, s0.emb_buf[buf].p, (size_t) n * cfg_.E * 4,
                                                   cudaMemcpyDeviceToDevice, sc.copy_st));
                    CUDA_CHECK(cudaEventRecord(sc.copied[buf], sc.copy_st));
                }
                enqueue_stage(si, slot, n, pos0, buf, is_last && last_chunk, true, false, false, dsa_active,
                              is_last && mtp_.loaded(), false, false, true, is_last && mtp_emb && !mtp_gpu0);
                {
                    DeviceScope dsc(sc.dev);
                    CUDA_CHECK(cudaEventRecord(sc.chunk_done[buf], sc.st));
                }
            }
            slot_end[buf] = i + n;
            pm_n[buf] = n;
            pm_pos[buf] = pos0;
            i += n;
        }
        {
            DeviceScope dsl(slast.dev);
            CUDA_CHECK(cudaStreamSynchronize(slast.st));
        }
        if (mtp_gpu0) {
            for (int k = std::max(0, c_idx - nbuf); k < c_idx; ++k) {
                const int b = k % nbuf;
                if (pm_n[b] > 0) {
                    feed_mtp_prefill_chunk(slot, b, pm_n[b], pm_pos[b]);
                    pm_n[b] = 0;
                }
            }
            DeviceScope ds0(s0.dev);
            CUDA_CHECK(cudaStreamSynchronize(s0.st));
        }
        if (on_prefill_progress) on_prefill_progress(total, total);
        const double dt = now_ms() - t0;
        stages_[0]->prompt_ms += dt;
        stages_[0]->prompt_tokens += (int64_t) total;
        last_T = logits_rows_;
        cs_slot.row0 = 0;
        cs_slot.history.insert(cs_slot.history.end(), tokens.begin(), tokens.end());
        times.total_ms += dt;
        return;
    }

    // Synchronous chunk-by-chunk path (interleaved multi-slot prefill / 1 or 3+ GPUs / short prompt / tests)
    for (size_t i = 0; i < total; i += chunk_) {
        select(slot);
        const int n = (int) std::min<size_t>(chunk_, total - i);
        const bool need_head = (i + n >= total) || (bool) logits_hook;
        run(tokens.data() + i, n, need_head, true, mtp_.loaded());
        if (on_prefill_progress) on_prefill_progress(i + n, total);
    }
    times.total_ms += now_ms() - t0;
}

void ChonkEngine::forward(const int32_t * tokens, int T, bool commit_all) {
    ConvSlot & cs = *convs_[cur_slot_];
    if (cs.pending_T) throw std::runtime_error("nemochonk: forward with a verify window pending");
    if (T > kChonkWin) throw std::runtime_error("nemochonk: windows of at most 16 rows");
    offload_finish_swaps();
    const double t0 = now_ms();
    if (dump_streams) streams_dump.clear();
    run(tokens, T, true, commit_all);
    if (!commit_all) cs.pending_T = T;
    offload_maybe_adapt();
    times.total_ms += now_ms() - t0;
    times.calls++;
}

void ChonkEngine::forward_batch(const std::vector<BatchWin> & wins) {
    if (wins.empty()) return;
    offload_finish_swaps();
    if (wins.size() == 1) {
        select(wins[0].slot);
        forward(wins[0].tokens, wins[0].T, wins[0].commit_all);
        return;
    }
    if (mtp_.loaded()) mtp_.sync_async();
    const double t0 = now_ms();
    std::vector<WinSpan> spans;
    int T_tot = 0;
    for (const auto & w : wins) {
        ConvSlot & cs = *convs_.at(w.slot);
        if (cs.pending_T) throw std::runtime_error("nemochonk: forward_batch with a verify window pending");
        const int pos0 = (int) cs.history.size();
        if (pos0 + w.T > opt_.max_ctx) throw std::runtime_error("nemochonk: context full");
        ensure_ctx(w.slot, pos0 + w.T + kChonkWin);
        for (int t = 0; t < w.T; ++t) h_tok_[0][T_tot + t] = is_image_id(w.tokens[t]) ? 0 : w.tokens[t];
        cs.row0 = T_tot;
        spans.push_back(WinSpan{w.slot, T_tot, w.T, pos0, w.commit_all, pos0 + w.T > cfg_.idx_topk});
        T_tot += w.T;
    }
    if (T_tot < 1 || T_tot > kChonkWin) throw std::runtime_error("nemochonk: forward_batch exceeds kChonkWin rows");
    for (size_t si = 0; si < stages_.size(); ++si)
        enqueue_stage_batch(si, spans, T_tot, 0, true, true, false);
    {
        Stage & last = *stages_.back();
        DeviceScope ds(last.dev);
        CUDA_CHECK(cudaStreamSynchronize(last.st));
    }
    stage_res_to_mtp(logits_rows_);
    const double dt = now_ms() - t0;
    for (auto & sp : stages_) sp->forwards++;
    stages_[0]->gpu_ms += dt;
    times.total_ms += dt;
    times.calls++;
    last_T = logits_rows_;
    for (const auto & w : wins) {
        ConvSlot & cs = *convs_[w.slot];
        cs.history.insert(cs.history.end(), w.tokens, w.tokens + w.T);
        if (!w.commit_all) cs.pending_T = w.T;
    }
    offload_maybe_adapt();
}

void ChonkEngine::launch_tail_stages(const std::vector<WinSpan> & sp1, int T1, int lane, bool wait_s0_event,
                                     bool & used_graph) {
    used_graph = false;
    Stage & s1 = *stages_[1];
    if (sp1.size() == 1 && graphs_on_ && !dump_streams) {
        used_graph = true;
        DeviceScope ds1(s1.dev);
        if (wait_s0_event) CUDA_CHECK(cudaStreamWaitEvent(s1.st, stages_[0]->done[lane], 0));
        const WinSpan & w = sp1[0];
        ConvSlot & cs = *convs_[w.slot];
        cudaGraphExec_t & g = cs.s1_graphs[lane][w.T][w.dsa_active ? 1 : 0][w.commit_all ? 1 : 0];
        if (!g) {
            cudaGraph_t gr;
            CUDA_CHECK(cudaStreamBeginCapture(s1.st, cudaStreamCaptureModeThreadLocal));
            for (size_t si = 1; si < stages_.size(); ++si)
                enqueue_stage(si, w.slot, w.T, w.pos0, lane, si + 1 == stages_.size(), w.commit_all, false, true,
                              w.dsa_active, false, si > 1, si + 1 < stages_.size());
            if (stages_.size() > 2) {
                Stage & last = *stages_.back();
                {
                    DeviceScope dsl(last.dev);
                    CUDA_CHECK(cudaEventRecord(last.done[lane], last.st));
                }
                CUDA_CHECK(cudaStreamWaitEvent(s1.st, last.done[lane], 0));
            }
            CUDA_CHECK(cudaStreamEndCapture(s1.st, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&g, gr, 0));
            cudaGraphDestroy(gr);
            ++graph_captures_;
        }
        CUDA_CHECK(cudaGraphLaunch(g, s1.st));
        logits_rows_ = has_head_ ? w.T : 0;
    } else if (sp1.size() == 1) {
        const WinSpan & w = sp1[0];
        h_tok_[lane][chunk_] = w.pos0;
        if (wait_s0_event) {
            DeviceScope ds1(s1.dev);
            CUDA_CHECK(cudaStreamWaitEvent(s1.st, stages_[0]->done[lane], 0));
        }
        for (size_t si = 1; si < stages_.size(); ++si)
            enqueue_stage(si, w.slot, w.T, w.pos0, lane, si + 1 == stages_.size(), w.commit_all, false, false,
                          w.dsa_active, false, si > 1, false);
    } else {
        if (wait_s0_event) {
            DeviceScope ds1(s1.dev);
            CUDA_CHECK(cudaStreamWaitEvent(s1.st, stages_[0]->done[lane], 0));
        }
        for (size_t si = 1; si < stages_.size(); ++si)
            enqueue_stage_batch(si, sp1, T1, lane, si + 1 == stages_.size(), si > 1, false);
    }
}

void ChonkEngine::sync_tail_stages(bool used_graph) {
    if (used_graph) {
        DeviceScope ds1(stages_[1]->dev);
        CUDA_CHECK(cudaStreamSynchronize(stages_[1]->st));
    } else {
        Stage & last = *stages_.back();
        DeviceScope dsl(last.dev);
        CUDA_CHECK(cudaStreamSynchronize(last.st));
    }
    for (size_t si = 1; si < stages_.size(); ++si) stages_[si]->forwards++;
}

// Two-lane pipelined decode on 2+ GPUs: GPU 0 runs `first` (stage 0 -> S_buf[first_lane]) concurrently with
// GPUs 1..N-1 running `second` (S_buf[second_lane] -> stages 1..N-1 + head). For 2 concurrent slots (1 slot per lane),
// Stage 0 and the tail stages execute per-stage CUDA graphs in parallel!
void ChonkEngine::forward_pipe(const std::vector<BatchWin> & first, int first_lane,
                               const std::vector<BatchWin> & second, int second_lane) {
    if (stages_.size() < 2) throw std::runtime_error("nemochonk: forward_pipe needs a multi-GPU pipeline");
    if (!first.empty() && !second.empty() && first_lane == second_lane)
        throw std::runtime_error("nemochonk: forward_pipe needs distinct lanes");
    for (const auto & a : first)
        for (const auto & b : second)
            if (a.slot == b.slot) throw std::runtime_error("nemochonk: slot in both pipeline lanes");
    if (mtp_.loaded()) mtp_.sync_async();
    offload_finish_swaps();
    const double t0 = now_ms();

    Stage & s0 = *stages_[0];

    // Prepare first lane (GPU 0)
    std::vector<WinSpan> sp0;
    int T0 = 0;
    for (const auto & w : first) {
        ConvSlot & cs = *convs_.at(w.slot);
        if (cs.pending_T) throw std::runtime_error("nemochonk: forward_pipe first with verify pending");
        const int pos0 = (int) cs.history.size();
        if (pos0 + w.T > opt_.max_ctx) throw std::runtime_error("nemochonk: context full");
        ensure_ctx(w.slot, pos0 + w.T + kChonkWin);
        for (int t = 0; t < w.T; ++t) h_tok_[first_lane][T0 + t] = is_image_id(w.tokens[t]) ? 0 : w.tokens[t];
        cs.pipe_pos0 = pos0;
        sp0.push_back(WinSpan{w.slot, T0, w.T, pos0, w.commit_all, pos0 + w.T > cfg_.idx_topk});
        T0 += w.T;
    }
    if (T0 > kChonkWin) throw std::runtime_error("nemochonk: forward_pipe first exceeds kChonkWin");
    if (first.size() == 1) h_tok_[first_lane][chunk_] = sp0[0].pos0;

    // Prepare second lane (GPUs 1..N-1: S_buf[second_lane] and d_pos[second_lane] were pushed on the prior step!)
    std::vector<WinSpan> sp1;
    int T1 = 0;
    for (const auto & w : second) {
        ConvSlot & cs = *convs_.at(w.slot);
        const int pos0 = cs.pipe_pos0;
        cs.row0 = T1;
        sp1.push_back(WinSpan{w.slot, T1, w.T, pos0, w.commit_all, pos0 + w.T > cfg_.idx_topk});
        T1 += w.T;
    }
    if (T1 > kChonkWin) throw std::runtime_error("nemochonk: forward_pipe second exceeds kChonkWin");

    // Launch Stage 0 on GPU 0 (asynchronously!)
    if (!first.empty()) {
        if (first.size() == 1 && graphs_on_ && !dump_streams) freeze_bnkv_means(sp0[0].slot, sp0[0].pos0);
        DeviceScope ds0(s0.dev);
        if (first.size() == 1 && graphs_on_ && !dump_streams) {
            const WinSpan & w = sp0[0];
            ConvSlot & cs = *convs_[w.slot];
            cudaGraphExec_t & g = cs.s0_graphs[first_lane][w.T][w.dsa_active ? 1 : 0][w.commit_all ? 1 : 0];
            if (!g) {
                cudaGraph_t gr;
                CUDA_CHECK(cudaStreamBeginCapture(s0.st, cudaStreamCaptureModeThreadLocal));
                enqueue_stage(0, w.slot, w.T, w.pos0, first_lane, false, w.commit_all, false, true, w.dsa_active,
                              false, false, true);
                CUDA_CHECK(cudaStreamEndCapture(s0.st, &gr));
                CUDA_CHECK(cudaGraphInstantiate(&g, gr, 0));
                cudaGraphDestroy(gr);
                ++graph_captures_;
            }
            CUDA_CHECK(cudaGraphLaunch(g, s0.st));
        } else if (first.size() == 1) {
            const WinSpan & w = sp0[0];
            enqueue_stage(0, w.slot, w.T, w.pos0, first_lane, false, w.commit_all, false, false, w.dsa_active,
                          false, false, true);
        } else {
            enqueue_stage_batch(0, sp0, T0, first_lane, false, false, true);
        }
    }

    // Launch tail stages 1..N-1 CONCURRENTLY with GPU 0!
    bool tail_graphed = false;
    if (!second.empty()) launch_tail_stages(sp1, T1, second_lane, false, tail_graphed);

    // Synchronize GPU 0 and tail stages
    if (!first.empty()) {
        if (first.size() == 1 && graphs_on_ && !dump_streams) freeze_bnkv_means(sp0[0].slot, sp0[0].pos0);
        DeviceScope ds0(s0.dev);
        CUDA_CHECK(cudaStreamSynchronize(s0.st));
        s0.forwards++;
    }
    if (!second.empty()) {
        sync_tail_stages(tail_graphed);
        last_T = logits_rows_;
        for (const auto & w : second) {
            ConvSlot & cs = *convs_[w.slot];
            cs.history.insert(cs.history.end(), w.tokens, w.tokens + w.T);
            if (!w.commit_all) cs.pending_T = w.T;
        }
        stage_res_to_mtp(logits_rows_);
    }
    offload_maybe_adapt();
    const double dt = now_ms() - t0;
    s0.gpu_ms += dt;
    times.total_ms += dt;
    times.calls++;
}

// Overlapped two-lane pipelined decode with GPU 0 MTP: launches tail stages 1..N-1 on `second` IMMEDIATELY, runs
// `build_first()` (GPU 0 MTP drafting of the prior lane from s0.res_stage + window assembly) concurrently with
// tail stages, then launches Stage 0 on `first` (GPU 0) and syncs all stages before staging new residuals!
void ChonkEngine::forward_pipe_overlap(const std::function<std::vector<BatchWin>()> & build_first, int first_lane,
                                       const std::vector<BatchWin> & second, int second_lane) {
    if (offload_ || !mtp_overlaps_stage1() || second.empty()) {
        auto first = build_first ? build_first() : std::vector<BatchWin>{};
        forward_pipe(first, first_lane, second, second_lane);
        return;
    }
    if (first_lane == second_lane) throw std::runtime_error("nemochonk: forward_pipe_overlap needs distinct lanes");
    if (mtp_.loaded()) mtp_.sync_async();
    const double t0 = now_ms();

    Stage & s0 = *stages_[0];

    // Pre-reserve elastic KV/IK for all active slots BEFORE launching tail stages so cuMemMap never races GPUs 1..N-1!
    for (int sl = 0; sl < (int) convs_.size(); ++sl) {
        const int need = std::min(opt_.max_ctx, (int) convs_[sl]->history.size() + 2 * kChonkWin);
        if (need > convs_[sl]->ctx_mapped) ensure_ctx(sl, need);
    }

    // 1. Prepare & launch tail stages 1..N-1 on `second` IMMEDIATELY!
    std::vector<WinSpan> sp1;
    int T1 = 0;
    for (const auto & w : second) {
        ConvSlot & cs = *convs_.at(w.slot);
        const int pos0 = cs.pipe_pos0;
        cs.row0 = T1;
        sp1.push_back(WinSpan{w.slot, T1, w.T, pos0, w.commit_all, pos0 + w.T > cfg_.idx_topk});
        T1 += w.T;
    }
    if (T1 > kChonkWin) throw std::runtime_error("nemochonk: forward_pipe_overlap second exceeds kChonkWin");
    bool tail_graphed = false;
    launch_tail_stages(sp1, T1, second_lane, false, tail_graphed);

    // 2. CONCURRENTLY with tail stages: run GPU 0 MTP drafting + assemble `first` windows!
    std::vector<BatchWin> first = build_first ? build_first() : std::vector<BatchWin>{};
    if (mtp_.loaded()) mtp_.sync_async();

    // 3. Prepare & launch Stage 0 on `first` (GPU 0) while tail stages finish!
    std::vector<WinSpan> sp0;
    int T0 = 0;
    for (const auto & w : first) {
        ConvSlot & cs = *convs_.at(w.slot);
        if (cs.pending_T) throw std::runtime_error("nemochonk: forward_pipe_overlap first with verify pending");
        const int pos0 = (int) cs.history.size();
        if (pos0 + w.T > opt_.max_ctx) throw std::runtime_error("nemochonk: context full");
        for (int t = 0; t < w.T; ++t) h_tok_[first_lane][T0 + t] = is_image_id(w.tokens[t]) ? 0 : w.tokens[t];
        cs.pipe_pos0 = pos0;
        sp0.push_back(WinSpan{w.slot, T0, w.T, pos0, w.commit_all, pos0 + w.T > cfg_.idx_topk});
        T0 += w.T;
    }
    if (T0 > kChonkWin) throw std::runtime_error("nemochonk: forward_pipe_overlap first exceeds kChonkWin");
    if (first.size() == 1) h_tok_[first_lane][chunk_] = sp0[0].pos0;
    if (!first.empty()) {
        if (first.size() == 1 && graphs_on_ && !dump_streams) freeze_bnkv_means(sp0[0].slot, sp0[0].pos0);
        DeviceScope ds0(s0.dev);
        if (first.size() == 1 && graphs_on_ && !dump_streams) {
            const WinSpan & w = sp0[0];
            ConvSlot & cs = *convs_[w.slot];
            cudaGraphExec_t & g = cs.s0_graphs[first_lane][w.T][w.dsa_active ? 1 : 0][w.commit_all ? 1 : 0];
            if (!g) {
                cudaGraph_t gr;
                CUDA_CHECK(cudaStreamBeginCapture(s0.st, cudaStreamCaptureModeThreadLocal));
                enqueue_stage(0, w.slot, w.T, w.pos0, first_lane, false, w.commit_all, false, true, w.dsa_active,
                              false, false, true);
                CUDA_CHECK(cudaStreamEndCapture(s0.st, &gr));
                CUDA_CHECK(cudaGraphInstantiate(&g, gr, 0));
                cudaGraphDestroy(gr);
                ++graph_captures_;
            }
            CUDA_CHECK(cudaGraphLaunch(g, s0.st));
        } else if (first.size() == 1) {
            const WinSpan & w = sp0[0];
            enqueue_stage(0, w.slot, w.T, w.pos0, first_lane, false, w.commit_all, false, false, w.dsa_active,
                          false, false, true);
        } else {
            enqueue_stage_batch(0, sp0, T0, first_lane, false, false, true);
        }
    }

    // 4. Sync GPU 0 & tail stages, then stage `second`'s residuals (12-192 KB) onto GPU 0 for next round's overlapped draft!
    if (!first.empty()) {
        if (first.size() == 1 && graphs_on_ && !dump_streams) freeze_bnkv_means(sp0[0].slot, sp0[0].pos0);
        DeviceScope ds0(s0.dev);
        CUDA_CHECK(cudaStreamSynchronize(s0.st));
        s0.forwards++;
    }
    sync_tail_stages(tail_graphed);
    last_T = logits_rows_;
    for (const auto & w : second) {
        ConvSlot & cs = *convs_[w.slot];
        cs.history.insert(cs.history.end(), w.tokens, w.tokens + w.T);
        if (!w.commit_all) cs.pending_T = w.T;
    }
    stage_res_to_mtp(logits_rows_);
    const double dt = now_ms() - t0;
    s0.gpu_ms += dt;
    times.total_ms += dt;
    times.calls++;
}

// Single-slot multi-GPU lookahead pipelining: GPU 0 speculatively runs the next window `W'` into its shared GDP shadow
// (s0.spec_state) concurrently while GPUs 1..N-1 finish verifying `W`! On HIT (`spec_confirm`), shadow promotes into real
// Stage 0 state (~75 us D2D, zero host sync); on MISS (`spec_discard`), real Stage 0 state is untouched.
bool ChonkEngine::lookahead_ok() const {
    return !offload_ && stages_.size() >= 2 && dev0_distinct() && stages_[0]->spec_state != nullptr &&
           mtp_.loaded() && !dump_streams && !logits_hook;
}

void ChonkEngine::forward_lookahead(const BatchWin & win, int lane, const std::function<int(std::vector<int32_t> &)> & chain,
                                    bool stage0_done) {
    if (!lookahead_ok()) throw std::runtime_error("nemochonk lookahead: not supported");
    if (win.slot != cur_slot_) select(win.slot);
    ConvSlot & cs = *convs_[win.slot];
    if (cs.spec_T) throw std::runtime_error("nemochonk lookahead: speculative window already pending");
    if (!stage0_done && cs.pending_T) throw std::runtime_error("nemochonk lookahead: verify window already pending");
    const int T = win.T;
    if (T < 1 || T > kChonkWin) throw std::runtime_error("nemochonk lookahead: window out of range");
    if (mtp_.loaded()) mtp_.sync_async();

    Stage & s0 = *stages_[0];
    const int P = stage0_done ? ((int) cs.history.size() - T) : (int) cs.history.size();
    if (P + T > opt_.max_ctx) throw std::runtime_error("nemochonk lookahead: context full");
    // Reserve elastic KV/IK ahead of tail stages launch so concurrent GPU 0 speculation never touches VMM while tail runs
    ensure_ctx(win.slot, std::min(opt_.max_ctx, P + T + 2 * kChonkWin));
    if (graphs_on_) freeze_bnkv_means(win.slot, (int) cs.history.size(), P);

    const bool dsa_active = P + T > cfg_.idx_topk;
    const double t0 = now_ms();
    cs.row0 = 0;

    // 1. Launch Stage 0 on W if not already pre-computed by the prior round's speculation
    if (!stage0_done) {
        for (int t = 0; t < T; ++t) h_tok_[lane][t] = is_image_id(win.tokens[t]) ? 0 : win.tokens[t];
        h_tok_[lane][chunk_] = P;
        DeviceScope ds0(s0.dev);
        if (graphs_on_) {
            cudaGraphExec_t & g = cs.s0_graphs[lane][T][dsa_active ? 1 : 0][win.commit_all ? 1 : 0];
            if (!g) {
                cudaGraph_t gr;
                CUDA_CHECK(cudaStreamBeginCapture(s0.st, cudaStreamCaptureModeThreadLocal));
                enqueue_stage(0, win.slot, T, P, lane, false, win.commit_all, false, true, dsa_active, false, true, true);
                CUDA_CHECK(cudaStreamEndCapture(s0.st, &gr));
                CUDA_CHECK(cudaGraphInstantiate(&g, gr, 0));
                cudaGraphDestroy(gr);
                ++graph_captures_;
            }
            CUDA_CHECK(cudaGraphLaunch(g, s0.st));
        } else {
            enqueue_stage(0, win.slot, T, P, lane, false, win.commit_all, false, false, dsa_active, false, true, true);
        }
        CUDA_CHECK(cudaEventRecord(s0.done[lane], s0.st));
        cs.history.insert(cs.history.end(), win.tokens, win.tokens + T);
        if (!win.commit_all) cs.pending_T = T;
        s0.forwards++;
    }

    // 2. Launch tail stages 1..N-1 on W asynchronously (waits on s0.done[lane]!)
    bool tail_graphed = false;
    std::vector<WinSpan> sp1 = {WinSpan{win.slot, 0, T, P, win.commit_all, dsa_active}};
    launch_tail_stages(sp1, T, lane, true, tail_graphed);

    // 3. Concurrently while tail stages verify W: ask chain() for speculative next window W' and run it on GPU 0!
    std::vector<int32_t> spec;
    const int nspec = chain ? chain(spec) : 0;
    if (nspec > 0 && nspec <= kChonkWin && P + T + nspec + kChonkWin <= opt_.max_ctx) {
        spec.resize(nspec);
        const int slane = 1 - lane;
        const int spec_pos0 = P + T;
        const bool spec_dsa = spec_pos0 + nspec > cfg_.idx_topk;
        for (int t = 0; t < nspec; ++t) h_tok_[slane][t] = is_image_id(spec[t]) ? 0 : spec[t];
        h_tok_[slane][chunk_] = spec_pos0;
        DeviceScope ds0(s0.dev);
        SlotState & sl = *s0.slots[win.slot];
        SlotState & sh = *s0.spec_state;
        // Prepare Stage 0 shadow GDP state at P + T without mutating real sl
        for (size_t b = 0; b < sl.conv.size(); ++b) {
            if (!sl.conv[b].n) continue;
            CUDA_CHECK(cudaMemcpyAsync(sh.conv[b].p, sl.conv[b].p, sl.conv[b].n * 4, cudaMemcpyDeviceToDevice, s0.st));
            CUDA_CHECK(cudaMemcpyAsync(sh.ssm[b].p, sl.ssm[b].p, sl.ssm[b].n * 4, cudaMemcpyDeviceToDevice, s0.st));
        }
        if (!win.commit_all && s0.n_gdp > 0)
            chonk_conv_advance_multi(sl.d_conv_win_ptrs.p, sh.d_conv_ptrs.p, s0.n_gdp, T, cfg_.gdp_conv_ch(), s0.st);
        if (graphs_on_) {
            cudaGraphExec_t & g = cs.spec_graphs[slane][nspec][spec_dsa ? 1 : 0];
            if (!g) {
                cudaGraph_t gr;
                CUDA_CHECK(cudaStreamBeginCapture(s0.st, cudaStreamCaptureModeThreadLocal));
                enqueue_stage(0, win.slot, nspec, spec_pos0, slane, false, false, false, true, spec_dsa, false, true, true,
                              false, false, s0.spec_state.get());
                CUDA_CHECK(cudaStreamEndCapture(s0.st, &gr));
                CUDA_CHECK(cudaGraphInstantiate(&g, gr, 0));
                cudaGraphDestroy(gr);
                ++graph_captures_;
            }
            CUDA_CHECK(cudaGraphLaunch(g, s0.st));
        } else {
            enqueue_stage(0, win.slot, nspec, spec_pos0, slane, false, false, false, false, spec_dsa, false, true, true,
                          false, false, s0.spec_state.get());
        }
        CUDA_CHECK(cudaEventRecord(s0.done[slane], s0.st));
        cs.history.insert(cs.history.end(), spec.begin(), spec.end());
        cs.spec_T = nspec;
        cs.spec_lane = slane;
        s0.forwards++;
    }

    // 4. Synchronize ONLY tail stages so CPU can verify logits while GPU 0 finishes the tail of W'!
    sync_tail_stages(tail_graphed);
    last_T = logits_rows_;
    stage_res_to_mtp(logits_rows_);
    const double dt = now_ms() - t0;
    s0.gpu_ms += dt;
    times.total_ms += dt;
    times.calls++;
}

void ChonkEngine::spec_confirm() {
    ConvSlot & cs = *convs_[cur_slot_];
    if (!cs.spec_T) throw std::runtime_error("nemochonk lookahead: nothing to confirm");
    const int T_prev = cs.pending_T;
    const int spec_T = cs.spec_T;
    Stage & s0 = *stages_[0];
    // 1. On GPU 0 (asynchronously on s0.st after W' finishes): save pre_ssm at P+T_prev (for spec_abort),
    //    then promote shadow (conv/ssm/conv_win/ssm_hist) to real slot state!
    {
        DeviceScope ds0(s0.dev);
        SlotState & sl = *s0.slots[cur_slot_];
        SlotState & sh = *s0.spec_state;
        const size_t ns = (size_t) cfg_.gdp_h * cfg_.gdp_k * cfg_.gdp_v;
        const size_t C = (size_t) cfg_.gdp_conv_ch();
        for (size_t b = 0; b < sl.conv.size(); ++b) {
            if (!sl.conv[b].n) continue;
            CUDA_CHECK(cudaMemcpyAsync(s0.pre_ssm[b].p, sl.ssm[b].p, ns * 4, cudaMemcpyDeviceToDevice, s0.st));
            CUDA_CHECK(cudaMemcpyAsync(sl.conv[b].p, sh.conv[b].p, sl.conv[b].n * 4, cudaMemcpyDeviceToDevice, s0.st));
            CUDA_CHECK(cudaMemcpyAsync(sl.ssm[b].p, sh.ssm[b].p, ns * 4, cudaMemcpyDeviceToDevice, s0.st));
            CUDA_CHECK(cudaMemcpyAsync(sl.conv_win[b].p, sh.conv_win[b].p, (size_t) spec_T * C * 4,
                                       cudaMemcpyDeviceToDevice, s0.st));
            if (spec_T > 1)
                CUDA_CHECK(cudaMemcpyAsync(sl.ssm_hist[b].p, sh.ssm_hist[b].p, (size_t) (spec_T - 1) * ns * 4,
                                           cudaMemcpyDeviceToDevice, s0.st));
        }
    }
    // 2. On tail stages 1..N-1: commit each stage's verified window T_prev in full (ssm is already at P + T_prev!)
    if (T_prev > 0) {
        for (size_t si = 1; si < stages_.size(); ++si) {
            Stage & st = *stages_[si];
            if (st.n_gdp <= 0) continue;
            DeviceScope dst(st.dev);
            SlotState & slt = *st.slots[cur_slot_];
            chonk_conv_advance_multi(slt.d_conv_win_ptrs.p, slt.d_conv_ptrs.p, st.n_gdp, T_prev, cfg_.gdp_conv_ch(), st.st);
        }
    }
    cs.pending_T = spec_T;
    cs.spec_T = 0;
    cs.spec_lane = -1;
}

void ChonkEngine::spec_discard() {
    ConvSlot & cs = *convs_[cur_slot_];
    if (!cs.spec_T) return;
    Stage & s0 = *stages_[0];
    {
        DeviceScope ds0(s0.dev);
        CUDA_CHECK(cudaStreamSynchronize(s0.st));
    }
    cs.history.resize(cs.history.size() - cs.spec_T);
    cs.spec_T = 0;
    cs.spec_lane = -1;
}

void ChonkEngine::spec_abort() {
    spec_discard();
    ConvSlot & cs = *convs_[cur_slot_];
    if (!cs.pending_T || stages_.size() < 2 || !stages_[0]->spec_state) return;
    Stage & s0 = *stages_[0];
    {
        DeviceScope ds0(s0.dev);
        SlotState & sl = *s0.slots[cur_slot_];
        for (size_t b = 0; b < sl.ssm.size(); ++b) {
            if (!sl.ssm[b].n) continue;
            CUDA_CHECK(cudaMemcpyAsync(sl.ssm[b].p, s0.pre_ssm[b].p, sl.ssm[b].n * 4, cudaMemcpyDeviceToDevice, s0.st));
        }
        CUDA_CHECK(cudaStreamSynchronize(s0.st));
    }
    cs.history.resize(cs.history.size() - cs.pending_T);
    cs.pending_T = 0;
}

// Zero-replay commit for cur_slot_: advance all GDP conv states by `cnt` rows from win_in (1 launch/stage),
// and when cnt < T restore all GDP ssm states directly from snapshot `cnt - 1` (1 launch/stage).
void ChonkEngine::commit(int cnt) {
    ConvSlot & cs = *convs_[cur_slot_];
    if (cs.pending_T == 0) throw std::runtime_error("commit: no verify window pending");
    if (cnt < 1 || cnt > cs.pending_T) throw std::runtime_error("commit: count out of range");
    const int T = cs.pending_T;
    cs.pending_T = 0;
    const size_t ssm_elems = (size_t) cfg_.gdp_h * cfg_.gdp_k * cfg_.gdp_v;
    const int C = cfg_.gdp_conv_ch();
    for (size_t si = 0; si < stages_.size(); ++si) {
        Stage & sp = *stages_[si];
        if (sp.n_gdp <= 0) continue;
        SlotState & sl = *sp.slots[cur_slot_];
        DeviceScope ds(sp.dev);
        chonk_conv_advance_multi(sl.d_conv_win_ptrs.p, sl.d_conv_ptrs.p, sp.n_gdp, cnt, C, sp.st);
        if (cnt < T)
            chonk_ssm_restore_multi(sl.d_ssm_hist_ptrs.p, sl.d_ssm_ptrs.p, sp.n_gdp, cnt - 1, ssm_elems, sp.st);
        if (si > 0) {
            CUDA_CHECK(cudaEventRecord(sp.done[1], sp.st));
            DeviceScope ds0(stages_[0]->dev);
            CUDA_CHECK(cudaStreamWaitEvent(stages_[0]->st, sp.done[1], 0));
        }
    }
    cs.history.resize(cs.history.size() - (T - cnt));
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
    CUDA_CHECK(cudaMemcpyAsync(h_argmax_, s.argmax_dev.p, (size_t) T * 4, cudaMemcpyDeviceToHost, s.st));
    CUDA_CHECK(cudaStreamSynchronize(s.st));
    memcpy(out, h_argmax_, (size_t) T * 4);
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
    CUDA_CHECK(cudaMemcpyAsync(h_topk_ids_, s.topk_ids.p, (size_t) T * K * 4, cudaMemcpyDeviceToHost, s.st));
    CUDA_CHECK(cudaMemcpyAsync(h_topk_vals_, s.topk_vals.p, (size_t) T * K * 4, cudaMemcpyDeviceToHost, s.st));
    if (z) {
        if (!s.topk_z.p) s.topk_z.alloc(kChonkWin);
        row_expsum(s.logits.p + (size_t) row0 * V, T, V, temp, s.topk_z.p, s.st);
        CUDA_CHECK(cudaMemcpyAsync(h_topk_z_, s.topk_z.p, (size_t) T * sizeof(double), cudaMemcpyDeviceToHost, s.st));
    }
    CUDA_CHECK(cudaStreamSynchronize(s.st));
    memcpy(ids, h_topk_ids_, (size_t) T * K * 4);
    memcpy(vals, h_topk_vals_, (size_t) T * K * 4);
    if (z) memcpy(z, h_topk_z_, (size_t) T * sizeof(double));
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
