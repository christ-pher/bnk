#include "deepseek/ds_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <sys/mman.h>
#include <unistd.h>

#include "ggml-cpu.h"
#include "ggml.h"
#include "kernels/ops.h"

namespace bnk {

static const float * F(const QMat & m) { return (const float *) m.data; }

static void sync_debug(const char * what, int dev, int which = 3) {
    static const int on = env_int("BNK_DS_SYNC_DEBUG", 0);   // 1: after the forward, 2: around the exchange, 3: both
    if (!(on & which)) return;
    const cudaError_t e = cudaDeviceSynchronize(), l = cudaGetLastError();
    if (e != cudaSuccess || l != cudaSuccess)
        throw std::runtime_error(std::string("sync debug: ") + what + " on GPU " + std::to_string(dev) + ": " + cudaGetErrorString(e != cudaSuccess ? e : l));
}


// BNK_DS_TRACE="0,1": in eager mode, the rms of every row of a buffer after each stage of those layers
static bool trace_layer(int il) {
    static const std::string v = getenv("BNK_DS_TRACE") ? getenv("BNK_DS_TRACE") : "";
    if (v.empty()) return false;
    const std::string s = std::to_string(il);
    for (size_t a = 0; a < v.size();) {
        size_t b = v.find(',', a);
        if (b == std::string::npos) b = v.size();
        if (v.substr(a, b - a) == s) return true;
        a = b + 1;
    }
    return false;
}
static void trace(cudaStream_t st, int il, const char * what, const float * dev, int T, int64_t n, int64_t ld = -1) {
    if (!trace_layer(il)) return;
    if (ld < 0) ld = n;
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> h((size_t) T * ld);
    CUDA_CHECK(cudaMemcpy(h.data(), dev, h.size() * 4, cudaMemcpyDeviceToHost));
    fprintf(stderr, "trace L%d %-12s T=%d rms:", il, what, T);
    for (int t = 0; t < T; ++t) {
        double s = 0;
        for (int64_t i = 0; i < n; ++i) s += (double) h[(size_t) t * ld + i] * h[(size_t) t * ld + i];
        fprintf(stderr, " %.4g", sqrt(s / n));
    }
    fprintf(stderr, "\n");
}

// ------------------------------------------------------------------------------------------------ stages
std::vector<int> DsEngine::devices() const {
    std::vector<int> d{dev_};
    if (next_) for (int x : next_->devices()) d.push_back(x);
    return d;
}

StageInfo DsEngine::stage_info(int i) const {
    const DsEngine * s = stage(i);
    return StageInfo{s->dev_, s->l0_, s->l1_, s->cache_.resident(), s->cache_.bytes(), s->gpu_ms_, s->gpu_forwards_, s->pf_ms_,
                     s->pf_tokens_};
}

int DsEngine::cache_slots(int il) const {
    return cache_.owns(il) ? cache_.slots(il) : next_ ? next_->cache_slots(il) : 0;
}

size_t DsEngine::kv_bytes_mapped() const {
    size_t b = 0;
    for (const auto & q : seqs_) {
        for (const auto & e : q->ckv_buf) b += e.mapped();
        for (const auto & e : q->ckv_qh_buf) b += e.mapped();
        for (const auto & e : q->ckv_sc_buf) b += e.mapped();
        for (const auto & e : q->ikc_buf) b += e.mapped();
        for (const auto & r : q->ring) b += r.n * sizeof(half);
    }
    return b + (next_ ? next_->kv_bytes_mapped() : 0);
}

DsEngine::~DsEngine() {
    pf_worker_.reset();
    for (int i = 0; i < 2; ++i) pf_.eg_pre_worker[i].reset();
    if (pf_.eg_rows_slot[1]) cudaFreeHost(pf_.eg_rows_slot[1]);
    if (!first()) {
        for (float * b : pf_xfer_in_) if (b) cudaFreeHost(b);
        for (uint32_t * b : pf_cand_in_) if (b) cudaFreeHost(b);
        for (int32_t * b : pf_cand_ids_in_) if (b) cudaFreeHost(b);
        if (!p2p_prev_) {
            for (int l = 0; l < kLanes; ++l) {
                for (uint8_t * b : kv_xfer_in_[l]) if (b) cudaFreeHost(b);
                if (cand_xfer_in_[l]) cudaFreeHost(cand_xfer_in_[l]);
                if (cand_ids_xfer_in_[l]) cudaFreeHost(cand_ids_xfer_in_[l]);
            }
        }
    }
    for (auto & kv : fwd_graphs_) if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
    for (auto & q : seqs_) {
        for (half * h : q->ckc_host) if (h) cudaFreeHost(h);
        for (auto & k : q->ckpts) if (k.host) cudaFreeHost(k.host);
        for (auto & l : q->commit_graphs) for (auto & w : l) for (auto & r : w) for (auto g : r) if (g) cudaGraphExecDestroy(g);
    }
    if (mail_) cudaFreeHost(mail_);
    if (peer_.st) cudaStreamDestroy(peer_.st);
    if (peer_.h_hits) cudaFreeHost(peer_.h_hits);
    if (peer_.h_out) cudaFreeHost(peer_.h_out);
    if (st_aux_) cudaStreamDestroy(st_aux_);
    if (ev_aux0_) cudaEventDestroy(ev_aux0_);
    if (ev_aux1_) cudaEventDestroy(ev_aux1_);
    if (h_par_base_) cudaFreeHost(h_par_base_);
    if (d_par_base_) cudaFree(d_par_base_);
    if (h_tok_) cudaFreeHost(h_tok_);
    if (h_ablit_scales_) cudaFreeHost(h_ablit_scales_);
    if (d_ablit_scales_) cudaFree(d_ablit_scales_);
    for (auto p : h_eg_rows_) cudaFreeHost(p);
    for (int i = 0; i < 2; ++i) {
        if (pf_.lent_copied[i]) cudaEventDestroy(pf_.lent_copied[i]);
        if (pf_.lent_pin[i]) cudaFreeHost(pf_.lent_pin[i]);
    }
    if (pf_.ev_ep_xg) cudaEventDestroy(pf_.ev_ep_xg);
    if (pf_.ev_ep_done) cudaEventDestroy(pf_.ev_ep_done);
    if (!first()) for (float * b : xfer_in_) if (b) cudaFreeHost(b);
}

bool DsEngine::has_kv_src(int ks) const {
    if (std::find(kv_local_srcs_.begin(), kv_local_srcs_.end(), ks) != kv_local_srcs_.end()) return true;
    return is_pf_only(ks) && model_.ds.is_kv_src(ks);
}

bool DsEngine::map_has_kv_src(int ks) const {
    if (std::find(kv_local_srcs_.begin(), kv_local_srcs_.end(), ks) != kv_local_srcs_.end()) return true;
    return help_map_active() && is_pf_only(ks) && model_.ds.is_kv_src(ks);
}

void DsEngine::load(const std::string & path, const EngineOptions & opt) {
    kv_set_mode(opt.kv_mode_eff());
    ggml_cpu_init();   // the CPU experts' vec_dot kernels read ggml's fp16 table: without this they return zeros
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
        if (d < 0 || d >= count) throw std::runtime_error("no CUDA device " + std::to_string(d));
    // the layer split: --split, else balanced across GPUs at index/KV source boundaries. On 2 GPUs this lands on
    // layer 20 (is_kv_src); on 3 GPUs the effective layer count (+2 for the last stage's LM head / DSpark) lands on
    // 14 and 28 (14 / 14 / 12 layers -> uniform ~2.05 GiB/layer expert cache across all 3 cards).
    std::vector<int> bounds{0};
    if (gpus.size() > 1) {
        if (!opt.split.empty()) {
            if (opt.split.size() != gpus.size() - 1) throw std::runtime_error("--split: one layer per stage after the first");
            for (int b : opt.split) bounds.push_back(b);
        } else {
            GgufModel g;
            g.open(path);
            const DsConfig c = load_ds_config(g);
            const int head_extra = gpus.size() >= 3 && c.n_layer >= 20 ? 2 : 0;
            const int eff_layers = c.n_layer + head_extra;
            for (size_t k = 1; k < gpus.size(); ++k) {
                const int target = (int) ((int64_t) eff_layers * k / gpus.size());
                const int lo = bounds.back() + 1;
                const int hi = c.n_layer - (int) (gpus.size() - k);
                int best = -1, best_d = 1 << 30;
                bool best_kv = false;
                for (int il = lo; il <= hi; ++il) {
                    if (!(c.ratio[il] == 0 || c.is_idx_src(il))) continue;
                    const int d = std::abs(il - target);
                    const bool kv = c.is_kv_src(il);
                    if (d < best_d || (d == best_d && kv && !best_kv)) {
                        best = il;
                        best_d = d;
                        best_kv = kv;
                    }
                }
                if (best < 0) best = std::clamp(target, lo, hi);
                bounds.push_back(best);
            }
        }
    }
    bounds.push_back(-1);
    // Parse BNK_DS_PF_HELP: single int for 2 GPUs (e.g. "14") or comma-separated handoff layers for 3 GPUs
    // (e.g. "8,14" -> GPU 0 runs 0-7, GPU 1 helps 8-13, GPU 2 helps 14-20 so all 3 GPUs & PCIe links run skipped groups!).
    std::vector<int> help_cuts;
    if (const char * he = getenv("BNK_DS_PF_HELP"); he && *he) {
        for (const char * p = he; *p;) {
            const int v = atoi(p);
            if (v > 0) help_cuts.push_back(v);
            while (*p && *p != ',') ++p;
            if (*p == ',') ++p;
        }
    }
    // Enable all-pairs bidirectional P2P + register VMM peer access BEFORE load_stage() so every ElasticBuf
    // (pf_.stage_b, pf_.arena_b, ckv_buf, ikc_buf, layer_buf_) grants CU_MEM_ACCESS_FLAGS_PROT_READWRITE to all
    // peer GPUs from birth (enables 3-GPU Expert-Parallel EP3 prefill across 0<->1, 1<->2, AND 0<->2!).
    static const bool allow_p2p = !getenv("BNK_NO_P2P") || atoi(getenv("BNK_NO_P2P")) == 0;
    std::vector<bool> p2p_link(gpus.size(), false);
    bool all_pairs_p2p = gpus.size() >= 2;
    if (allow_p2p && gpus.size() >= 2) {
        for (size_t i = 0; i < gpus.size(); ++i) {
            for (size_t j = i + 1; j < gpus.size(); ++j) {
                const int a = gpus[i], b = gpus[j];
                if (a == b) continue;
                int can_ab = 0, can_ba = 0;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_ab, a, b));
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_ba, b, a));
                bool ok = false;
                if (can_ab && can_ba) {
                    ok = true;
                    {
                        DeviceScope da(a);
                        cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
                        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); ok = false; }
                    }
                    if (ok) {
                        DeviceScope db(b);
                        cudaError_t e = cudaDeviceEnablePeerAccess(a, 0);
                        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); ok = false; }
                    }
                    if (ok) {
                        vmem_register_peer(a, b);
                        vmem_register_peer(b, a);
                    }
                }
                if (j == i + 1) p2p_link[j] = ok;
                if (!ok) all_pairs_p2p = false;
            }
        }
    } else {
        all_pairs_p2p = false;
    }
    all_p2p_ = all_pairs_p2p;
    DsEngine * s = this, * prev = nullptr;
    for (size_t k = 0; k < gpus.size(); ++k) {
        s->head_ = this;
        s->prev_ = prev;
        s->dev_ = gpus[k];
        s->l0_ = bounds[k];
        s->l1_ = bounds[k + 1];
        s->last_ = k + 1 == gpus.size();
        if (gpus.size() >= 2 && help_cuts.size() == 1 && k == 1 && help_cuts[0] < s->l0_) {
            s->pl0_ = help_cuts[0];
            s->pl1_ = s->l0_;
            prev->hand_ = help_cuts[0];
        } else if (gpus.size() >= 3 && help_cuts.size() >= 2) {
            if (k == 1 && help_cuts[0] < s->l0_) {
                s->pl0_ = help_cuts[0];
                s->pl1_ = s->l0_;
                prev->hand_ = help_cuts[0];
            } else if (k == 2 && help_cuts[1] > help_cuts[0] && help_cuts[1] < s->l0_) {
                s->pl0_ = help_cuts[1];
                // Cap Stage 2's prompt-only layers to skip_layer + 1 (e.g. 14..20 = 7 layers, not 14..27 = 14 layers!)
                s->pl1_ = std::min(s->l0_, 21);
                prev->hand_ = help_cuts[1];
            }
        }
        if (opt.verbose && gpus.size() > 1)
            fprintf(stderr, "bnk: stage %zu of %zu: GPU %d, layers %d-%s\n", k + 1, gpus.size(), s->dev_, s->l0_,
                    s->l1_ < 0 ? "end" : std::to_string(s->l1_ - 1).c_str());
        s->load_stage(path, opt);
        if (prev) {
            const bool p2p = p2p_link[k];
            prev->p2p_next_ = p2p;
            s->p2p_prev_ = p2p;
            if (p2p) {
                DeviceScope ds2(s->dev_);
                for (int l = 0; l < kLanes; ++l) {
                    s->xfer_dev_in_[l].alloc(s->xfer_floats());
                    prev->xfer_out_[l] = s->xfer_dev_in_[l].p;
                }
                if (opt.verbose)
                    fprintf(stderr, "bnk: direct GPU %d <-> GPU %d P2P enabled (including VMM)\n", prev->dev_, s->dev_);
            } else {
                for (int l = 0; l < kLanes; ++l) prev->xfer_out_[l] = s->xfer_in_[l];
            }
        }
        if (k + 1 < gpus.size()) {
            prev = s;
            s->next_ = std::make_unique<DsEngine>();
            s = s->next_.get();
        }
    }
    // Wire remote compressed-KV & candidate-mask transfers across stages (backward from last stage so multi-hop
    // relays work for arbitrary N stages).
    {
        std::vector<DsEngine *> chain;
        for (DsEngine * st = this; st; st = st->next_.get()) chain.push_back(st);
        const DsConfig & dc = model_.ds;
        for (int idx = (int) chain.size() - 2; idx >= 0; --idx) {
            DsEngine * cur_st = chain[idx];
            DsEngine * nxt_st = chain[idx + 1];
            cur_st->kv_push_srcs_ = nxt_st->remote_kv_srcs_;
            for (int ks : cur_st->kv_push_srcs_) {
                if (!cur_st->owns(ks) &&
                    std::find(cur_st->remote_kv_srcs_.begin(), cur_st->remote_kv_srcs_.end(), ks) == cur_st->remote_kv_srcs_.end()) {
                    throw std::runtime_error("remote KV relay: stage " + std::to_string(idx) + " missing mirror for layer " +
                                             std::to_string(ks));
                }
            }
            if (nxt_st->need_cand_in_) {
                cur_st->send_cand_out_ = true;
                if (dc.cand_src >= 0 && !cur_st->owns(dc.cand_src) && !cur_st->need_cand_in_)
                    throw std::runtime_error("remote candidate relay: stage " + std::to_string(idx) + " missing candidate mask");
            }
        }
        const DsKvXferLayout lay = ds_kv_xfer_layout(dc.head_dim, dc.idx_dim, kv_mode());
        for (size_t idx = 0; idx < chain.size(); ++idx) {
            DsEngine * st = chain[idx];
            st->kv_xfer_lay_ = lay;
            DeviceScope dss(st->dev_);
            if (!st->remote_kv_srcs_.empty() || !st->kv_push_srcs_.empty())
                st->kv_stage_.alloc((size_t) kMaxWindow * lay.row_bytes);
            if (!st->first()) {
                DsEngine * p = chain[idx - 1];
                for (int l = 0; l < kLanes; ++l) {
                    st->kv_xfer_in_[l].assign(st->remote_kv_srcs_.size(), nullptr);
                    if (st->p2p_prev_) {
                        st->kv_xfer_dev_in_[l].resize(st->remote_kv_srcs_.size());
                        for (size_t j = 0; j < st->remote_kv_srcs_.size(); ++j) {
                            st->kv_xfer_dev_in_[l][j].alloc((size_t) kMaxWindow * lay.row_bytes);
                            st->kv_xfer_in_[l][j] = st->kv_xfer_dev_in_[l][j].p;
                        }
                        if (st->need_cand_in_ && st->n_blocks_max_ > 0) {
                            st->cand_xfer_dev_in_[l].alloc((size_t) kMaxWindow * ds_candidate_words(st->n_blocks_max_));
                            st->cand_xfer_in_[l] = st->cand_xfer_dev_in_[l].p;
                            if (dc.cand_blocks > 0) {
                                st->cand_ids_xfer_dev_in_[l].alloc((size_t) kMaxWindow * (dc.cand_blocks + 1));
                                st->cand_ids_xfer_in_[l] = st->cand_ids_xfer_dev_in_[l].p;
                            }
                        }
                    } else {
                        for (size_t j = 0; j < st->remote_kv_srcs_.size(); ++j)
                            CUDA_CHECK(cudaHostAlloc((void **) &st->kv_xfer_in_[l][j], (size_t) kMaxWindow * lay.row_bytes,
                                                     cudaHostAllocPortable));
                        if (st->need_cand_in_ && st->n_blocks_max_ > 0) {
                            CUDA_CHECK(cudaHostAlloc((void **) &st->cand_xfer_in_[l],
                                                     (size_t) kMaxWindow * ds_candidate_words(st->n_blocks_max_) * sizeof(uint32_t),
                                                     cudaHostAllocPortable));
                            if (dc.cand_blocks > 0)
                                CUDA_CHECK(cudaHostAlloc((void **) &st->cand_ids_xfer_in_[l],
                                                         (size_t) kMaxWindow * (dc.cand_blocks + 1) * sizeof(int32_t),
                                                         cudaHostAllocPortable));
                        }
                    }
                    p->kv_xfer_out_[l] = st->kv_xfer_in_[l];
                    p->cand_xfer_out_[l] = st->cand_xfer_in_[l];
                    p->cand_ids_xfer_out_[l] = st->cand_ids_xfer_in_[l];
                }
            }
        }
    }
    if (!opt.mmproj.empty()) load_vision(opt);
    // Expert placement (docs/DEEPSEEK.md): every stage's cache is filled from the file first (the ranking and its
    // free VRAM decide the residents), then the host arena takes only the experts no cache holds.
    const Config & c = model_.cfg;
    store_->layout(model_.ev);
    Ranking rank = load_ranking(opt.profile, c.n_layer, c.n_expert);
    bool warm = false;
    if (rank.empty() && !opt.counts_out.empty()) rank = warm_ranking(opt.counts_out, c.n_layer, c.n_expert, &warm);
    const std::string & cpath = !opt.profile.empty() ? opt.profile : opt.counts_out;
    const std::vector<uint32_t> init_counts = cpath.empty() ? std::vector<uint32_t>{} : load_counts(cpath, c.n_layer, c.n_expert);
    if (opt.verbose) fprintf(stderr, "bnk: expert ranking: %s\n", rank.empty() ? "none (uniform)" : warm ? "the last run's resident set, then the counts" : "loaded");
    // Before the caches take the free VRAM: the DSpark drafter's weights and buffers (on the last stage's GPU) and the
    // exchange's settings (its staging is held back in init_cache), so the budgets account for them (a 67K-token
    // prompt ran out of VRAM for its compressed KV when the drafter came after the budget)
    if (!opt.mtp.empty() && opt.mtp != "builtin") {   // the DSpark drafter, on the stage that holds the head and the target layers
        DsEngine * last = this;
        while (last->next_) last = last->next_.get();
        DeviceScope dsl(last->dev_);
        last->spark_ = std::make_unique<DsSpark>();
        last->spark_->load(opt.mtp, last->model_, *cpu_, (int) seqs_.size(), opt.cpu_threads, last->st_, opt.verbose);
        const int nt = last->spark_->n_targets();
        last->tgt_.alloc((size_t) kDsRing * nt * c.n_embd);
        last->tgt_index_.assign(c.n_layer, -1);
        for (int k = 0; k < nt; ++k) {
            const int il = last->spark_->target_layers()[k];
            if (!last->owns(il)) throw std::runtime_error("dspark: target layer " + std::to_string(il) + " is not on the stage with the head");
            last->tgt_index_[il] = k;
        }
        last->spark_->bind(last->tgt_.p, kDsRing, last->rope_win_.p, model_.tok_embd);
    }
    // the adaptive exchange: resident experts follow the routing while serving (docs/DEEPSEEK.md); the store keeps
    // spare blobs for the experts on their way out of VRAM. On 3+ GPUs with full-duplex dual copy engines and
    // inter-stage overlapped fwd_end(), 4 swaps every 2 rows are 100% hidden in the 18-35 ms inter-stage idle window!
    const int def_adapt = (gpus.size() >= 3) ? std::min(opt.adapt_every, 2) : opt.adapt_every;
    const int def_swaps = (gpus.size() >= 3) ? std::min(opt.adapt_swaps, 4) : std::min(opt.adapt_swaps, 8);
    const int adapt_every = env_int("BNK_DS_ADAPT", def_adapt), adapt_swaps = env_int("BNK_DS_ADAPT_SWAPS", def_swaps);
    const int spare = adapt_every > 0 && adapt_swaps > 0 ? 2 : 0;
    for (DsEngine * st = this; st; st = st->next_.get()) {
        st->adapt_every_ = spare ? adapt_every : 0;
        st->adapt_swaps_ = spare ? adapt_swaps : 0;
    }
    std::vector<char> skip((size_t) c.n_layer * c.n_expert, 0);
    int resident = 0;
    {
        std::vector<DsEngine *> sts;
        for (DsEngine * st = this; st; st = st->next_.get()) sts.push_back(st);
        const bool par_init = sts.size() > 1 && env_int("BNK_DS_PAR_CACHE_INIT", 1) != 0;
        if (par_init) {
            std::exception_ptr ep;
            std::mutex ep_mu;
            std::vector<std::thread> th;
            for (DsEngine * st : sts) {
                th.emplace_back([&, st]() {
                    try {
                        st->init_cache(rank);
                        if (!init_counts.empty()) st->cache_.seed_counts(init_counts);
                        DeviceScope d2(st->dev_);
                        st->cache_.release_init_stage();
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(ep_mu);
                        if (!ep) ep = std::current_exception();
                    }
                });
            }
            for (auto & t : th) t.join();
            if (ep) std::rethrow_exception(ep);
        } else {
            for (DsEngine * st : sts) {
                st->init_cache(rank);
                if (!init_counts.empty()) st->cache_.seed_counts(init_counts);
                DeviceScope d2(st->dev_);
                st->cache_.release_init_stage();
            }
        }
        for (DsEngine * st : sts)
            for (int il = st->l0_; il < st->l1_; ++il)
                for (int e : st->cache_.slot_experts(il)) { skip[(size_t) il * c.n_expert + e] = 1; ++resident; }
    }
    // Evict the ~80-95 GiB of shard pages cached during ExpertCache::init() BEFORE allocating pinned lent pools
    // and ExpertStore::build() (~194 GiB MADV_HUGEPAGE host RAM) to prevent Linux THP compaction stalls!
    for (DsEngine * st = this; st; st = st->next_.get()) st->model_.gguf.drop_page_cache();
    // Pre-allocate and pin elastic prefill / prompt-helper LentSet host pools ONCE at startup (when host RAM has
    // ample headroom) so lend/restore run at full 12.5 GB/s DMA (~150-280 ms vs 2-3 s) and pf_moe/pf_prefetch
    // stream lent experts directly with zero bounce memcpy and zero runtime cudaHostAlloc stalls!
    if (env_int("BNK_DS_LENT_PIN", 1) != 0 && pf_max_ > 0) {
        size_t store_est = 0;
        for (int il = 0; il < c.n_layer; ++il) {
            int rem = 0;
            for (int e = 0; e < c.n_expert; ++e) rem += !skip[(size_t) il * c.n_expert + e];
            store_est += (size_t) (rem + spare) * store_->blob_bytes(il);
        }
        size_t need_pin = 0;
        std::vector<std::pair<ExpertCache::LentSet *, size_t>> plans;
        for (DsEngine * st = this; st; st = st->next_.get()) {
            if (st->pf_elastic_) {
                const size_t pf_need = vmem_round(st->pf_.arena_max_bytes + 2 * st->pf_stage_target_ + (128ull << 20));
                plans.push_back({&st->pf_lent_, pf_need});
                need_pin += pf_need;
            }
            if (st->help_elastic_ && st->pl0_ >= 0) {
                const size_t h_need = vmem_round(st->model_.prompt_layer_bytes() + (256ull << 20));
                plans.push_back({&st->help_lent_, h_need});
                need_pin += h_need;
            }
        }
        size_t mem_avail = 0;
        if (FILE * fm = fopen("/proc/meminfo", "r")) {
            char line[256];
            while (fgets(line, sizeof(line), fm)) {
                unsigned long long kb = 0;
                if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { mem_avail = (size_t) kb * 1024; break; }
            }
            fclose(fm);
        }
        const bool can_pin = !plans.empty() && mem_avail > store_est + need_pin + (12ull << 30);
        if (can_pin) {
            const double tp0 = now_ms();
            size_t pinned_b = 0;
            for (auto & [ls, sz] : plans)
                if (ls->prealloc(sz, true) && ls->pinned) pinned_b += ls->cap;
            if (opt.verbose && pinned_b > 0)
                fprintf(stderr, "bnk: pre-pinned %.2f GiB elastic prefill/helper lend pools in %.2f s\n",
                        pinned_b / 1073741824.0, (now_ms() - tp0) / 1000.0);
        }
    }
    store_->build(model_.ev, std::min(opt.cpu_threads, 16), opt.verbose, &skip, spare);
    if (opt.verbose && spare)
        fprintf(stderr, "bnk: expert cache: adaptive exchange every %d forwards, up to %d in flight a stage (BNK_DS_ADAPT=0 off)\n",
                adapt_every, adapt_swaps);
    // pinned one worker a physical core (the container on all 48 CPUs: decode 19-20 -> 21.8 tok/s, the CPU experts
    // 30-33 -> 26.5 ms a token); BNK_CPU_PIN=0 leaves the placement to the scheduler
    cpu_->init(model_.ev, *store_, opt.cpu_threads, true);
    for (DsEngine * st = this; st; st = st->next_.get()) st->pull_init();
    cpu_->set_chunks(8);
    {
        const double share = env_double("BNK_DS_HOST_SHARE", 0.0);
        const int min_u = env_int("BNK_DS_HOST_MIN", 3);
        if (share > 0 && !store_->dev_base()) {
            if (opt.verbose) fprintf(stderr, "bnk: host share off: the expert store is not page-locked and mapped\n");
        } else if (share > 0) {
            for (DsEngine * st = this; st; st = st->next_.get()) {   // every stage (they share the head's store)
                st->host_share256_ = (int) (share * 256 + 0.5);
                st->host_min_u_ = min_u;
            }
            if (opt.verbose)
                fprintf(stderr, "bnk: host share: the GPUs compute %.0f%% of a layer's missed experts (from %d misses) from host memory\n",
                        share * 100, min_u);
        }
    }
    if (env_int("BNK_DS_LOOKUP", 1) != 0) lookup_drafter_ = std::make_unique<LookupOnlyDrafter>();
    if (pf_max_ > 0 && next_) {   // zero-buffer direct P2P when available, else double-buffered pinned host fallback
        static const bool pf_p2p = env_int("BNK_DS_PF_P2P", 1) != 0;
        for (DsEngine * prev_st = this, * st = next_.get(); st; prev_st = st, st = st->next_.get()) {
            DeviceScope ds2(st->dev_);
            const size_t xbytes = (size_t) pf_group_ * (c.hc * model_.ds.n_embd + model_.ds.hc) * 4;
            if (pf_p2p && st->p2p_prev_) {
                st->pf_p2p_ = true;
            } else {
                for (int b = 0; b < 2; ++b) {
                    CUDA_CHECK(cudaHostAlloc((void **) &st->pf_xfer_in_[b], xbytes, cudaHostAllocPortable));
                    prev_st->pf_xfer_out_[b] = st->pf_xfer_in_[b];
                }
            }
            for (int b = 0; b < 2; ++b) {
                if (st->need_cand_in_ && st->n_blocks_max_ > 0) {
                    CUDA_CHECK(cudaHostAlloc((void **) &st->pf_cand_in_[b],
                                             (size_t) pf_group_ * ds_candidate_words(st->n_blocks_max_) * sizeof(uint32_t),
                                             cudaHostAllocPortable));
                    prev_st->pf_cand_out_[b] = st->pf_cand_in_[b];
                    if (model_.ds.cand_blocks > 0) {
                        CUDA_CHECK(cudaHostAlloc((void **) &st->pf_cand_ids_in_[b],
                                                 (size_t) pf_group_ * (model_.ds.cand_blocks + 1) * sizeof(int32_t),
                                                 cudaHostAllocPortable));
                        prev_st->pf_cand_ids_out_[b] = st->pf_cand_ids_in_[b];
                    }
                }
            }
        }
    }
    // the prompt path's prefetch order: each layer's non-resident experts, hottest first (the ranking, then the rest).
    // Include helper layers (pf_owns) so GPU 1 & GPU 2 prefetch their first helper layer during attention too!
    for (DsEngine * st = this; st; st = st->next_.get()) {
        st->pf_rank_.assign(c.n_layer, {});
        std::vector<char> seen((size_t) c.n_layer * c.n_expert, 0);
        for (const auto & le : rank)
            if (st->pf_owns(le.first) && (!st->owns(le.first) || st->cache_.slot_of(le.first, le.second) < 0)) {
                st->pf_rank_[le.first].push_back(le.second);
                seen[(size_t) le.first * c.n_expert + le.second] = 1;
            }
        for (int il = 0; il < c.n_layer; ++il) {
            if (!st->pf_owns(il)) continue;
            for (int e = 0; e < c.n_expert; ++e)
                if (!seen[(size_t) il * c.n_expert + e] && (!st->owns(il) || st->cache_.slot_of(il, e) < 0))
                    st->pf_rank_[il].push_back(e);
        }
    }
    if (opt.verbose)
        fprintf(stderr, "bnk: experts: %d of %d resident in VRAM (no host copy), %d in RAM\n", resident, c.n_layer * c.n_expert,
                store_->kept());
    CUDA_CHECK(cudaSetDevice(dev_));
    model_path_ = path;
    disk_init();
    if (!opt.ablit.empty()) load_ablit(opt.ablit);
}

void DsEngine::load_stage(const std::string & path, const EngineOptions & opt) {
    opt_ = opt;
    // fewer new tokens than this go through decode windows instead of the prompt path (BNK_PREFILL_MIN)
    opt_.prefill_min = env_int("BNK_PREFILL_MIN", opt_.prefill_min);
    const bool head = head_ == this;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (cudaSetDeviceFlags(cudaDeviceMapHost) != cudaSuccess) cudaGetLastError();
    // the forward's stream at the highest priority: the PCIe lane's pull kernels (st_pull_, the lowest) yield to it
    int prio_lo = 0, prio_hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&st_, cudaStreamNonBlocking, prio_hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&st_aux_, cudaStreamNonBlocking, prio_hi));
    CUDA_CHECK(cudaStreamCreateWithFlags(&st_commit_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_verified_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_committed_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_aux0_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_aux1_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_out_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreate(&ev_t0_));
    CUDA_CHECK(cudaEventCreate(&ev_t1_));
    model_.load(path, opt.ple_gguf, opt.verbose, l0_, l1_, first(), last_, pl0_, pl1_);
    if (l1_ < 0) l1_ = model_.ds.n_layer;
    const DsConfig & c = model_.ds;
    if (pl0_ >= 0 && pl1_ < 0) pl1_ = l0_;
    if (pl0_ >= 0 && pl1_ > l0_) pl1_ = l0_;
    // Validate index-source boundary and record local + remote KV sources and remote candidate mask dependencies.
    if (l0_ < l1_ && c.ratio[l0_] > 0 && !c.is_idx_src(l0_))
        throw std::runtime_error("deepseek41: stage boundary at layer " + std::to_string(l0_) +
                                 " is not an index source (split at an index_source_layer_id)");
    remote_kv_srcs_.clear();
    kv_local_srcs_.clear();
    need_cand_in_ = false;
    for (int il = l0_; il < l1_; ++il) {
        if (c.is_kv_src(il)) kv_local_srcs_.push_back(il);
        if (c.ratio[il] > 0) {
            const int ks = c.kv_src[il];
            if (ks >= 0 && ks < l0_ && std::find(remote_kv_srcs_.begin(), remote_kv_srcs_.end(), ks) == remote_kv_srcs_.end()) {
                remote_kv_srcs_.push_back(ks);
                kv_local_srcs_.push_back(ks);
            }
            if (c.cand_src >= 0 && c.cand_src < l0_ && c.is_idx_src(il) && il > c.cand_src) need_cand_in_ = true;
        }
    }
    std::sort(remote_kv_srcs_.begin(), remote_kv_srcs_.end());
    std::sort(kv_local_srcs_.begin(), kv_local_srcs_.end());
    if (opt.verbose && !remote_kv_srcs_.empty()) {
        fprintf(stderr, "bnk: layers %d-%d: mirroring remote KV source(s)", l0_, l1_ - 1);
        for (int ks : remote_kv_srcs_) fprintf(stderr, " %d", ks);
        if (need_cand_in_) fprintf(stderr, " + candidate mask from layer %d", c.cand_src);
        fprintf(stderr, "\n");
    }
    if (pl0_ >= 0) {   // the helper's layers start at a kv source and every one of them reads its sources among them
        bool ok = c.is_kv_src(pl0_) && c.is_idx_src(pl0_);
        for (int il = pl0_; il < pl1_; ++il)
            ok &= c.ratio[il] == 0 || (c.kv_src[il] >= pl0_ && c.topk_src[il] >= pl0_);
        if (!ok) throw std::runtime_error("BNK_DS_PF_HELP=" + std::to_string(pl0_) + ": not a kv / index source boundary (8, 14)");
        help_elastic_ = env_int("BNK_DS_PF_HELP_ELASTIC", 1) != 0;
        if (help_elastic_) {
            const size_t b = model_.park_prompt_layers();
            help_on_ = false;
            if (opt.verbose)
                fprintf(stderr, "bnk: GPU %d layers %d-%d: also on this GPU for long prompts' skipped groups, their %.2f GiB of dense weights "
                                "in pinned RAM between them (borrowed VRAM while they run)\n", dev_, pl0_, pl1_ - 1, b / 1073741824.0);
        } else if (opt.verbose)
            fprintf(stderr, "bnk: GPU %d layers %d-%d: also on this GPU for long prompts' skipped groups (%.2f GiB of dense weights in all)\n",
                    dev_, pl0_, pl1_ - 1, model_.vram_dense_bytes / 1073741824.0);
    }
    // the GPU kernels' SwiGLU clamp is a __device__ symbol: set on every stage's device (it was set on the head's only,
    // so the second GPU's shared experts and resident experts ran unclamped: found by the DSpark drafter's reference)
    moe_set_swiglu_limit(c.swiglu_limit);
    moe_tc_set_swiglu_limit(c.swiglu_limit);
    quantize_set_swiglu_limit(c.swiglu_limit);
    if (head) {
        layer_routed.assign(c.n_layer, 0);
        layer_misses.assign(c.n_layer, 0);
        cpu_experts_set_swiglu_limit(c.swiglu_limit);
        if (kMaxWindow > 8) throw std::runtime_error("kDsRing assumes decode windows of at most 8 rows");
    } else {
        store_ = &head_->own_store_;
        cpu_ = &head_->own_cpu_;
    }
    // rotary tables
    {
        const auto w = ds_rope_inv_freq(c.n_rot, c.rope_base, 1.f, 0, c.yarn_beta_fast, c.yarn_beta_slow);
        const auto cm = ds_rope_inv_freq(c.n_rot, c.comp_rope_base, c.yarn_factor, c.yarn_orig, c.yarn_beta_fast, c.yarn_beta_slow);
        rope_win_.alloc(w.size());
        rope_comp_.alloc(cm.size());
        CUDA_CHECK(cudaMemcpy(rope_win_.p, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(rope_comp_.p, cm.data(), cm.size() * 4, cudaMemcpyHostToDevice));
    }
    const int W = kMaxWindow, E = c.n_embd, HC = c.hc_dim(), H = c.n_head, D = c.head_dim;
    x_.alloc(W * E); res_.alloc(W * HC); mixed_.alloc(W * E); xn_.alloc(W * E); out_.alloc(W * E);
    pre_a_.alloc(W * c.hc); pre_b_.alloc(W * c.hc); attn_pre_.alloc(W * c.hc); post_.alloc(W * c.hc); comb_.alloc(W * c.hc * c.hc);
    mix_scratch_.alloc(kDsMixScratch);   // (its counters must start at zero)
    CUDA_CHECK(cudaMemset(mix_scratch_.p, 0, kDsMixScratch * sizeof(float)));
    qr_.alloc(W * c.q_lora); qrn_.alloc(W * c.q_lora); q_.alloc((size_t) W * H * D); kvr_.alloc(W * D);
    attn_o_.alloc((size_t) W * H * D); oa_.alloc((size_t) W * c.o_groups * c.o_lora);
    int max_ratio = 1;
    for (int il = 0; il < c.n_layer; ++il) max_ratio = std::max(max_ratio, c.ratio[il]);
    lds_ = std::max<int64_t>((int64_t) opt.max_ctx + kMaxWindow, (int64_t) c.cand_blocks * c.cand_bs);
    n_blocks_max_ = c.cand_bs > 0 ? (int) ((lds_ + c.cand_bs - 1) / c.cand_bs) : 0;
    iq_.alloc((size_t) W * c.idx_heads * c.idx_dim); iw_.alloc(W * c.idx_heads);
    scores_.alloc((size_t) W * lds_);
    idx_.alloc((size_t) W * c.idx_topk);
    if (n_blocks_max_) { cand_scratch_.alloc((size_t) W * n_blocks_max_); cand_.alloc((size_t) W * ds_candidate_words(n_blocks_max_)); }
    if (c.cand_src >= 0 && c.cand_blocks > 0) {
        cand_ids_.alloc((size_t) W * c.cand_blocks);
        cand_cnt_.alloc((size_t) W);
    }
    if (!c.engram_layers.empty()) {
        eg_emb_.alloc((size_t) W * c.eg_cols() * c.eg_dim);
        eg_kv_.alloc((size_t) W * (c.hc + 1) * E);
    }
    rlogits_.alloc(W * c.n_expert); rw_.alloc(W * c.n_used); rids_.alloc(W * c.n_used);
    sg_.alloc(W * c.n_ff); su_.alloc(W * c.n_ff); shared_out_.alloc(W * E); moe_out_.alloc(W * E);
    ones_.alloc(W);
    {
        std::vector<float> one(W, 1.f);
        CUDA_CHECK(cudaMemcpy(ones_.p, one.data(), W * 4, cudaMemcpyHostToDevice));
    }
    if (last_) logits_.alloc((size_t) W * c.n_vocab);
    argmax_dev_.alloc(W);
    const int64_t maxcols = std::max<int64_t>({(int64_t) E, (int64_t) c.q_lora, (int64_t) H * D, (int64_t) c.o_groups * c.o_lora,
                                               (int64_t) c.n_ff, (int64_t) c.eg_cols() * c.eg_dim});
    actq_.alloc(W * maxcols); actd_.alloc(W * maxcols / 32); acts_.alloc(W * maxcols / 16); acth_.alloc(W * maxcols);
    act_.q = actq_; act_.d = actd_; act_.s = acts_; act_.h = acth_;
    actq2_.alloc(W * maxcols); actd2_.alloc(W * maxcols / 32); acts2_.alloc(W * maxcols / 16); acth2_.alloc(W * maxcols);
    act2_.q = actq2_; act2_.d = actd2_; act2_.s = acts2_; act2_.h = acth2_;
    for (int l = 0; l < kLanes; ++l) {
        ckv_raw_[l].resize(c.n_layer);
        sc_raw_[l].resize(c.n_layer);
        for (int il = l0_; il < l1_; ++il)
            if (c.is_kv_src(il)) {
                ckv_raw_[l][il].alloc((size_t) W * D);
                if (c.ratio[il] > 1) sc_raw_[l][il].alloc((size_t) W * D);
            }
        if (first() && last_) break;   // one lane without a pipeline
    }
    // MoE scratch and mailboxes
    const int Fx = c.n_ff;
    hits_buf_.alloc(sizeof(HitList));
    gu_buf_.alloc((size_t) kMaxRouted * W * 2 * Fx);
    hq_buf_.alloc((size_t) kMaxRouted * W * Fx);
    hd_buf_.alloc((size_t) kMaxRouted * W * Fx / 32);
    part_buf_.alloc((size_t) kMaxRouted * W * E);
    counts_.alloc((size_t) c.n_layer * c.n_expert);
    moes_.hits = (HitList *) hits_buf_.p;
    moes_.gu = gu_buf_; moes_.hq = hq_buf_; moes_.hd = hd_buf_; moes_.part = part_buf_; moes_.counts = counts_;
    if (opt.gpus.size() >= 2 && env_int("BNK_DS_PEER_MISS", 0) != 0) peer_miss_init();
    mail_stride_ = MoeMsg::bytes(E);
    CUDA_CHECK(cudaHostAlloc((void **) &mail_, mail_stride_ * c.n_layer, cudaHostAllocMapped));
    memset(mail_, 0, mail_stride_ * c.n_layer);
    CUDA_CHECK(cudaHostAlloc((void **) &h_par_base_, kLanes * kMaxSlots * sizeof(WinParams), cudaHostAllocMapped));
    CUDA_CHECK(cudaMalloc(&d_par_base_, kLanes * kMaxSlots * sizeof(WinParams)));
    h_par_ = h_par_base_;
    d_par_ = d_par_base_;
    CUDA_CHECK(cudaHostAlloc((void **) &h_tok_, W * 4, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_ablit_scales_, W * sizeof(float), cudaHostAllocMapped));
    memset(h_ablit_scales_, 0, W * sizeof(float));
    CUDA_CHECK(cudaMalloc(&d_ablit_scales_, W * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ablit_scales_, 0, W * sizeof(float)));
    if (!first())
        for (float *& b : xfer_in_) CUDA_CHECK(cudaHostAlloc((void **) &b, xfer_floats() * 4, cudaHostAllocPortable));
    h_eg_rows_.assign(c.engram_layers.size(), nullptr);
    for (size_t e = 0; e < c.engram_layers.size(); ++e)
        if (owns(c.engram_layers[e]))
            CUDA_CHECK(cudaHostAlloc((void **) &h_eg_rows_[e], (size_t) W * c.eg_cols() * model_.engram_tab[e]->row_bytes(),
                                     cudaHostAllocMapped));
    // the VRAM budget: measured BEFORE elastic prefill buffers so elastic mode gives +~2.9 GiB/GPU (~500 extra
    // resident experts across 3 GPUs!) to ExpertCache during decode and lends/restores on demand for prompts!
    pf_max_ = std::max(0, std::min(opt.prefill_chunk, opt.prefill_chunk_max));
    const bool multi3 = (head_->stages() >= 3 || opt.gpus.size() >= 3);
    la_on_ = !last_ && (opt.gpus.size() >= 2 || head_->stages() >= 2) && (env_int("BNK_DS_LA", 1) != 0);
    pf_elastic_ = pf_max_ > 0 && (env_int("BNK_DS_PF_ELASTIC", multi3 ? 1 : 0) != 0);
    pf_on_ = !pf_elastic_;
    size_t free_b, total_b;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const size_t reserve = (size_t) (opt.vram_reserve_gib * 1073741824.0);
    budget_.set_limit(free_b > reserve ? free_b - reserve : 0);
    budget_.set_reserve(reserve);
    budget_.reclaim = [this](size_t need) { return reclaim_vram_here(need); };
    if (pf_max_ > 0) {   // BNK_DS_PF_CHUNKS chunks run layer-major as one group (its MoE buffers grow with it)
        // With elastic prefill buffers (0 GiB during decode!), reserve up to G=10 (20,480 tok/group) so 128K-256K
        // prompts cut PCIe expert streaming by ~38% while shorter prompts (<= 52K) dynamically acquire only G=1..7.
        const int def_chunks = pf_elastic_ && multi3 ? 10 : 4;
        const int G = std::max(1, std::min(64, env_int("BNK_DS_PF_CHUNKS", def_chunks)));
        pf_group_ = pf_max_ * G;
        prefill_alloc(pf_max_, G);
        // Re-sync budget after fixed small prefill allocations (gemm_ workspace, items, pos, tok, d_par)
        budget_.sync();
        // the expert staging arena: elastic, 16 MiB bulk pieces to trade handles with ExpertCache via VramBudget pool
        const DsConfig & cc = model_.ds;
        size_t worst = 0;
        for (int il = 0; il < cc.n_layer; ++il) {
            if (!pf_owns(il)) continue;
            const LayerWeights & Lw = model_.ev.layers[il];
            worst = std::max(worst, (size_t) cc.n_expert * ((Lw.gate_bytes + Lw.up_bytes + Lw.down_bytes + 63) / 64 * 64));
        }
        const int def_stage_mib = multi3 ? 384 : 1024;
        const size_t small = std::min(worst, vmem_round((size_t) env_int("BNK_DS_STAGE_MIB", def_stage_mib) << 20));
        pf_stage_target_ = small;
        for (int i = 0; i < 2; ++i) {
            pf_.stage_b[i].reserve(worst, &budget_, "expert staging", false, vmem_bulk_piece());
            if (!pf_elastic_) pf_.stage_b[i].ensure(small);
            pf_.stage[i] = pf_.stage_b[i].as<uint8_t>();
        }
        pf_.stage_bytes = pf_elastic_ ? 0 : small;
    }
    if (help_elastic_) help_arena_.reserve(vmem_round(std::max<size_t>(model_.prompt_layer_bytes(), 1)), &budget_, "prompt helper weights", false, vmem_bulk_piece());
    seqs_.clear();
    for (int i = 0; i < std::max(1, opt.slots); ++i) {
        seqs_.push_back(std::make_unique<Seq>());
        alloc_seq(*seqs_.back());
    }
    cur_ = seqs_[0].get();
    cur_->used = true;
    ensure_ctx_here(std::min(opt.max_ctx, kCtxBaseline));
    reset_here();
    const size_t ck = snap_bytes();
    for (auto & q : seqs_)
        while ((int) q->ckpts.size() < kMaxCheckpoints) {
            q->ckpts.emplace_back();
            CUDA_CHECK(cudaHostAlloc((void **) &q->ckpts.back().host, std::max<size_t>(ck, 64), cudaHostAllocPortable));
        }
    if (opt.verbose) {
        size_t ctx_full = 0;
        const size_t qh_row_b = ds_bnkv_qh_row_bytes(kv_mode(), D);
        const size_t ckv_row_b = kv_bnkv() ? ((size_t) (D / 2) + qh_row_b + 2 * sizeof(half))
                                           : ((size_t) D * sizeof(half));
        for (int il : kv_local_srcs_)
            ctx_full += (size_t) (opt.max_ctx / c.ratio[il] + kMaxWindow) * (ckv_row_b + (size_t) c.idx_dim * sizeof(half));
        fprintf(stderr, "bnk: layers %d-%d: context %d: %.1f MiB of compressed KV%s per slot when full (mapped as used), "
                        "%.1f MiB of window rings, %d CPU expert threads%s\n",
                l0_, l1_ - 1, opt.max_ctx, ctx_full / 1048576.0,
                kv_bnkv5() ? " (bnkv5 zero-host E8-45)" : kv_bnkv6() ? " (bnkv6 zero-host E8-64)" : (kv_bnkv() ? " (bnkv)" : ""),
                (double) (l1_ - l0_) * kDsRing * D * sizeof(half) / 1048576.0,
                opt.cpu_threads, seqs_.size() > 1 ? (", " + std::to_string(seqs_.size()) + " conversation slots").c_str() : "");
    }
}

// This stage's expert cache: everything the budget has left after the context's full extent for every slot and
// a reserve for the graphs. Filled straight from the file (the store is not built yet).
void DsEngine::init_cache(const Ranking & rank) {
    DeviceScope ds(dev_);
    const DsConfig & c = model_.ds;
    const bool use_bnkv = kv_bnkv();
    const bool use_zh = kv_bnkv_zh();
    const size_t qh_row_b = ds_bnkv_qh_row_bytes(kv_mode(), c.head_dim);
    size_t ctx_full = 0;
    for (int il = 0; il < c.n_layer; ++il) {   // (an elastic helper's mirror borrows at read time)
        const bool inc = (std::find(kv_local_srcs_.begin(), kv_local_srcs_.end(), il) != kv_local_srcs_.end()) ||
                         (!help_elastic_ && is_pf_only(il) && c.is_kv_src(il));
        if (inc) {
            const size_t rows = (size_t) (opt_.max_ctx / c.ratio[il] + kMaxWindow);
            ctx_full += use_bnkv
                            ? (vmem_round(rows * (c.head_dim / 2)) +
                               (use_zh ? vmem_round(rows * qh_row_b) : 0) +
                               vmem_round(rows * 2 * sizeof(half)))
                            : vmem_round(rows * c.head_dim * sizeof(half));
            ctx_full += vmem_round(rows * c.idx_dim * sizeof(half));
        }
    }
    ctx_full *= seqs_.size();
    size_t mapped = 0;
    for (auto & q : seqs_) {
        for (auto & e : q->ckv_buf) mapped += e.mapped();
        for (auto & e : q->ckv_qh_buf) mapped += e.mapped();
        for (auto & e : q->ckv_sc_buf) mapped += e.mapped();
        for (auto & e : q->ikc_buf) mapped += e.mapped();
    }
    int n_r2 = 0;
    for (int il = l0_; il < l1_; ++il)
        if (c.ratio[il] > 1) ++n_r2;
    const size_t commit_graphs = n_r2 > 0 ? (size_t) seqs_.size() * kMaxWindow * kMaxWindow * (256ull << 10) : 0;
    // Right-size graph holdback: 2-slot decode typically captures 8-16 graphs (~150-250 MiB, vs 832 MiB worst-case);
    // override with BNK_DS_GRAPH_HOLD_MIB. Active graph cache is capped to this budget and evicted on demand by
    // budget_.reclaim so graphs can never starve compressed KV allocations on long prompts.
    const int graph_hold_mib = env_int("BNK_DS_GRAPH_HOLD_MIB", 320);
    const size_t graphs = graph_hold_mib > 0 ? ((size_t) graph_hold_mib << 20)
                                             : ((size_t) kMaxFwdGraphs * kGraphBytesEst + commit_graphs);
    ctx_full_bytes_ = ctx_full;
    graph_hold_bytes_ = graphs;
    // the PCIe lane's staging slots (pull_init, after the cache): P slots a layer plus P blobs in flight
    size_t lane = 0;
    if (const int P = std::min(8, env_int("BNK_DS_PULL", 0)); P > 0 && l1_ - l0_ >= 2) {
        size_t mb = 0;
        for (int il = l0_; il < l1_; ++il) {
            lane += (size_t) P * ExpertCache::slot_bytes(model_.ev, il);
            mb = std::max(mb, store_->blob_bytes(il));
        }
        lane += (size_t) P * mb;
    }
    // the exchange's swap staging (skipped when every owned layer is already R-layout in host RAM -> zero-repack DMA)
    bool all_rlay_stage = true;
    for (int il = l0_; il < l1_; ++il) if (!store_->is_rlay(il)) { all_rlay_stage = false; break; }
    const size_t xchg = (adapt_every_ > 0 && !all_rlay_stage)
                        ? (size_t) std::max(1, adapt_swaps_) * store_->max_blob_bytes() + (64u << 20)
                        : 0;
    // an elastic helper holds nothing back from the cache: a long read borrows its weights and mirror from the
    // context's headroom (~0.9-1.0 GiB at 19-84K, which fitted) and runs without the helper when that is short.
    // BNK_DS_PF_HELP_HOLD=1 keeps the weights' VRAM out of the cache instead (always room; GPU 1's cache 0.84 GiB
    // smaller)
    static const bool hold_w = env_int("BNK_DS_PF_HELP_HOLD", 0) != 0;
    const size_t helpw = help_elastic_ && hold_w ? vmem_round(model_.prompt_layer_bytes()) : 0;
    const size_t hold = (ctx_full > mapped ? ctx_full - mapped : 0) + graphs + lane + xchg + helpw;
    budget_.sync();   // the limit from what the GPU really has free now (the drafter's weights were allocated outside the budget)
    const size_t avail = budget_.free();
    size_t budget = avail > hold ? avail - hold : 0;
    double cap = opt_.expert_cache_gib;
    if (!opt_.stage_cache_gib.empty()) {
        int my = 0;
        for (const DsEngine * s = head_; s && s != this; s = s->next_.get()) ++my;
        if (my < (int) opt_.stage_cache_gib.size()) cap = opt_.stage_cache_gib[my];
    }
    if (cap >= 0) budget = std::min(budget, (size_t) (cap * 1073741824.0));
    if (opt_.verbose)
        fprintf(stderr, "bnk: layers %d-%d: expert cache budget %.2f GiB (%.2f free, %.2f held for the context, graphs, the exchange's staging and the PCIe lane)\n",
                l0_, l1_ - 1, budget / 1073741824.0, avail / 1073741824.0, hold / 1073741824.0);
    cache_.init(model_.ev, *store_, budget, rank, st_, opt_.verbose, &budget_, l0_, l1_, nullptr);
}

// ------------------------------------------------------------------------------------------------ slots
void DsEngine::alloc_seq(Seq & q) {
    const DsConfig & c = model_.ds;
    const bool use_bnkv = kv_bnkv();
    const bool use_zh = kv_bnkv_zh();
    const size_t qh_row_b = ds_bnkv_qh_row_bytes(kv_mode(), c.head_dim);
    q.ring.resize(c.n_layer);
    q.ckv_buf = std::vector<ElasticBuf>(c.n_layer);
    q.ckv_qh_buf = std::vector<ElasticBuf>(c.n_layer);
    q.ckv_sc_buf = std::vector<ElasticBuf>(c.n_layer);
    q.ikc_buf = std::vector<ElasticBuf>(c.n_layer);
    q.ckc.resize(c.n_layer);
    q.ikc.resize(c.n_layer);
    q.ckc_q4.resize(c.n_layer);
    q.ckc_qh.resize(c.n_layer);
    q.ckc_sc.resize(c.n_layer);
    q.ckc_host.assign(c.n_layer, nullptr);
    q.ckc_host_dev.assign(c.n_layer, nullptr);
    q.ckc_cache.resize(c.n_layer);
    q.ckc_cache_tag.resize(c.n_layer);
    q.ckc_cache_stamp.resize(c.n_layer);
    q.st_kv.resize(c.n_layer);
    q.st_sc.resize(c.n_layer);
    if (la_on_ && !last_) {
        q.ring_shadow.resize(c.n_layer);
        q.st_kv_shadow.resize(c.n_layer);
        q.st_sc_shadow.resize(c.n_layer);
    }
    if (!bnkv_part_o_.p) {
        const int splits = use_bnkv ? kDsBnkvMaxSplits : 10;
        bnkv_part_o_.alloc((size_t) splits * kMaxWindow * c.n_head * c.head_dim);
        bnkv_part_ml_.alloc((size_t) splits * kMaxWindow * c.n_head * 2);
    }
    if (use_bnkv && !use_zh && !bnkv_miss_tok_.p) {
        bnkv_miss_tok_.alloc(kDsBnkvMissCap);
        bnkv_miss_cnt_.alloc(1);
        bnkv_miss_bits_.alloc(kDsBnkvMissBitWords);
        bnkv_step_ctr_.alloc(1);
        bnkv_s_hist_.alloc((size_t) kMaxWindow * c.n_head * 512);
        CUDA_CHECK(cudaMemsetAsync(bnkv_miss_cnt_.p, 0, sizeof(int32_t), st_));
        CUDA_CHECK(cudaMemsetAsync(bnkv_miss_bits_.p, 0, kDsBnkvMissBitWords * sizeof(uint32_t), st_));
        CUDA_CHECK(cudaMemsetAsync(bnkv_step_ctr_.p, 0, sizeof(uint32_t), st_));
    }
    for (int il = 0; il < c.n_layer; ++il) {
        if (pf_owns(il)) q.ring[il].alloc((size_t) kDsRing * c.head_dim);
        if (la_on_ && !last_ && owns(il)) q.ring_shadow[il].alloc((size_t) kDsRing * c.head_dim);
    }
    for (int il = 0; il < c.n_layer; ++il) {
        if (!has_kv_src(il)) continue;
        const size_t rows = (size_t) opt_.max_ctx / c.ratio[il] + kMaxWindow;
        if (use_bnkv) {
            q.ckv_buf[il].reserve(rows * (c.head_dim / 2), &budget_, "compressed KV bnkv q4");
            q.ckv_sc_buf[il].reserve(rows * 2 * sizeof(half), &budget_, "compressed KV bnkv sc");
            q.ckc_q4[il].view(q.ckv_buf[il].as<uint8_t>(), rows * (c.head_dim / 2));
            q.ckc_sc[il].view(q.ckv_sc_buf[il].as<half>(), rows * 2);
            if (use_zh) {
                q.ckv_qh_buf[il].reserve(rows * qh_row_b, &budget_, "compressed KV bnkv qh");
                q.ckc_qh[il].view(q.ckv_qh_buf[il].as<uint8_t>(), rows * qh_row_b);
            } else {
                q.ckc_cache[il].alloc((size_t) kDsBnkvCacheCap * c.head_dim);
                q.ckc_cache_tag[il].alloc(kDsBnkvCacheCap);
                q.ckc_cache_stamp[il].alloc(kDsBnkvCacheCap);
                ds_bnkv_cache_reset(DsBnkvCache{q.ckc_cache[il].p, q.ckc_cache_tag[il].p, q.ckc_cache_stamp[il].p,
                                                bnkv_miss_tok_.p, bnkv_miss_cnt_.p, bnkv_miss_bits_.p, bnkv_step_ctr_.p}, st_);
                CUDA_CHECK(cudaHostAlloc((void **) &q.ckc_host[il], rows * c.head_dim * sizeof(half),
                                         cudaHostAllocMapped | cudaHostAllocPortable));
                CUDA_CHECK(cudaHostGetDevicePointer(&q.ckc_host_dev[il], q.ckc_host[il], 0));
            }
        } else {
            q.ckv_buf[il].reserve(rows * c.head_dim * sizeof(half), &budget_, "compressed KV");
            q.ckc[il].view(q.ckv_buf[il].as<half>(), rows * c.head_dim);
        }
        q.ikc_buf[il].reserve(rows * c.idx_dim * sizeof(half), &budget_, "index keys");
        q.ikc[il].view(q.ikc_buf[il].as<half>(), rows * c.idx_dim);
        if (c.ratio[il] > 1 && pf_owns(il)) {
            q.st_kv[il].alloc((size_t) (c.ratio[il] - 1) * c.head_dim);
            q.st_sc[il].alloc((size_t) (c.ratio[il] - 1) * c.head_dim);
            if (la_on_ && !last_ && owns(il)) {
                q.st_kv_shadow[il].alloc((size_t) (c.ratio[il] - 1) * c.head_dim);
                q.st_sc_shadow[il].alloc((size_t) (c.ratio[il] - 1) * c.head_dim);
            }
        }
    }
}

size_t DsEngine::snap_bytes() {
    size_t n = 0;
    each_snap([&](void *, size_t b) { n += b; });
    return n;
}

size_t DsEngine::state_floats() {
    size_t n = 0;
    each_state([&](float *, size_t k) { n += k; });
    return n;
}

void DsEngine::use(Seq * q) { cur_ = q; }

int DsEngine::current_slot() const {
    for (size_t i = 0; i < seqs_.size(); ++i) if (seqs_[i].get() == cur_) return (int) i;
    return 0;
}

void DsEngine::select(int slot) {
    for (DsEngine * s = this; s; s = s->next_.get()) s->select_here(slot);
}

void DsEngine::select_here(int slot) {
    DeviceScope ds(dev_);
    if (slot < 0 || slot >= (int) seqs_.size()) throw std::runtime_error("select: no such slot");
    join_commit_here();
    use(seqs_[slot].get());
    if (spark_) spark_->select(slot);
    if (!cur_->used) { cur_->used = true; reset_here(); }
}

int DsEngine::ctx_bucket(int cells) const {
    return std::min(opt_.max_ctx, std::max(kCtxBaseline, (cells + kCtxStep - 1) / kCtxStep * kCtxStep));
}

void DsEngine::ensure_ctx(int cells) {
    for (DsEngine * s = this; s; s = s->next_.get()) s->ensure_ctx_here(cells);
}

void DsEngine::ensure_ctx_here(int cells) {
    DeviceScope ds(dev_);
    if (cells > opt_.max_ctx) throw std::runtime_error("context full");
    const int want = ctx_bucket(cells);
    if (want > cur_->ctx_mapped) map_ctx(want);
}

void DsEngine::map_ctx(int cells) {
    const DsConfig & c = model_.ds;
    const bool grow = cells > cur_->ctx_mapped;
    const bool use_bnkv = kv_bnkv();
    const bool use_zh = kv_bnkv_zh();
    const size_t qh_row_b = ds_bnkv_qh_row_bytes(kv_mode(), c.head_dim);
    for (int il = 0; il < c.n_layer; ++il) {
        if (!map_has_kv_src(il)) continue;
        const size_t rows = (size_t) cells / c.ratio[il] + kMaxWindow;
        if (grow) {
            if (use_bnkv) {
                cur_->ckv_buf[il].ensure(rows * (c.head_dim / 2));
                if (use_zh) cur_->ckv_qh_buf[il].ensure(rows * qh_row_b);
                cur_->ckv_sc_buf[il].ensure(rows * 2 * sizeof(half));
            } else {
                cur_->ckv_buf[il].ensure(rows * c.head_dim * sizeof(half));
            }
            cur_->ikc_buf[il].ensure(rows * c.idx_dim * sizeof(half));
        } else {
            if (use_bnkv) {
                cur_->ckv_buf[il].shrink_to(rows * (c.head_dim / 2));
                if (use_zh) cur_->ckv_qh_buf[il].shrink_to(rows * qh_row_b);
                cur_->ckv_sc_buf[il].shrink_to(rows * 2 * sizeof(half));
            } else {
                cur_->ckv_buf[il].shrink_to(rows * c.head_dim * sizeof(half));
            }
            cur_->ikc_buf[il].shrink_to(rows * c.idx_dim * sizeof(half));
        }
    }
    cur_->ctx_mapped = cells;
}

void DsEngine::reset() {
    spec_join();
    for (DsEngine * s = this; s; s = s->next_.get()) s->reset_here();
}

uint64_t DsEngine::ablit_tag_for(float alpha) const {
    if (alpha == 0.f) return 0;
    uint32_t bits = 0;
    memcpy(&bits, &alpha, sizeof(bits));
    return (ablit_info_.generation << 32) | (uint64_t) bits;
}

size_t DsEngine::ctx_mapped_bytes_here() const {
    size_t mapped = 0;
    for (const auto & q : seqs_) {
        for (const auto & e : q->ckv_buf) mapped += e.mapped();
        for (const auto & e : q->ckv_qh_buf) mapped += e.mapped();
        for (const auto & e : q->ckv_sc_buf) mapped += e.mapped();
        for (const auto & e : q->ikc_buf) mapped += e.mapped();
    }
    return mapped;
}

size_t DsEngine::ctx_unmapped_bytes_here() const {
    const size_t mapped = ctx_mapped_bytes_here();
    return ctx_full_bytes_ > mapped ? ctx_full_bytes_ - mapped : 0;
}

bool DsEngine::evict_lru_graph_here() {
    auto lru = fwd_graphs_.end();
    for (auto it = fwd_graphs_.begin(); it != fwd_graphs_.end(); ++it)
        if (it->second.exec && (lru == fwd_graphs_.end() || it->second.used < lru->second.used)) lru = it;
    if (lru == fwd_graphs_.end()) return false;
    cudaGraphExecDestroy(lru->second.exec);
    graph_bytes_ = graph_bytes_ > lru->second.bytes ? graph_bytes_ - lru->second.bytes : 0;
    fwd_graphs_.erase(lru);
    return true;
}

size_t DsEngine::reclaim_vram_here(size_t need) {
    DeviceScope ds(dev_);
    join_commit_here();
    CUDA_CHECK(cudaStreamSynchronize(st_));
    size_t f0 = 0, f1 = 0, tot = 0;
    cudaMemGetInfo(&f0, &tot);
    bool destroyed = false;
    while (!fwd_graphs_.empty()) {
        if (!evict_lru_graph_here()) break;
        destroyed = true;
        cudaDeviceGraphMemTrim(dev_);
        cudaMemGetInfo(&f1, &tot);
        if (f1 > f0 && f1 - f0 >= need) break;
    }
    cudaMemGetInfo(&f1, &tot);
    if (f1 <= f0 || f1 - f0 < need) {
        for (auto & q : seqs_)
            for (auto & l : q->commit_graphs)
                for (auto & w : l)
                    for (auto & r : w)
                        for (auto & g : r)
                            if (g) {
                                cudaGraphExecDestroy(g);
                                g = nullptr;
                                destroyed = true;
                            }
        if (last_ && spark_) {
            spark_->clear_graphs();
            destroyed = true;
        }
        if (destroyed) cudaDeviceGraphMemTrim(dev_);
        cudaMemGetInfo(&f1, &tot);
    }
    const size_t got = f1 > f0 ? f1 - f0 : 0;
    if (destroyed && opt_.verbose)
        fprintf(stderr, "bnk: GPU %d reclaimed %.1f MiB from CUDA graphs for VRAM budget (need %.1f MiB, free %.1f MiB)\n",
                dev_, got / 1048576.0, need / 1048576.0, f1 / 1048576.0);
    return got;
}

void DsEngine::drop_ablit_graphs_here() {
    DeviceScope ds(dev_);
    bool destroyed = false;
    for (auto it = fwd_graphs_.begin(); it != fwd_graphs_.end();) {
        if (it->second.has_ablit) {
            if (it->second.exec) {
                cudaGraphExecDestroy(it->second.exec);
                graph_bytes_ = graph_bytes_ > it->second.bytes ? graph_bytes_ - it->second.bytes : 0;
                destroyed = true;
            }
            it = fwd_graphs_.erase(it);
        } else {
            ++it;
        }
    }
    if (destroyed) cudaDeviceGraphMemTrim(dev_);
}

EngineApi::AblitInfo DsEngine::load_ablit(const std::string & path) {
    join_commit();
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("ablit: cannot open " + path);
    char magic[4];
    uint32_t hdr[5] = {};
    float alpha = 0.f;
    const bool hdr_ok = fread(magic, 1, 4, f) == 4 && memcmp(magic, "BNKA", 4) == 0 &&
                        fread(hdr, sizeof(uint32_t), 5, f) == 5 && fread(&alpha, sizeof(float), 1, f) == 1;
    if (!hdr_ok) {
        fclose(f);
        throw std::runtime_error("ablit: " + path + " is not a valid BNKA file");
    }
    const uint32_t ver = hdr[0], n_embd = hdr[1], layer_lo = hdr[2], layer_hi = hdr[3], n_vecs = hdr[4];
    const DsConfig & c = model_.ds;
    if (ver != 1) {
        fclose(f);
        throw std::runtime_error("ablit: unsupported BNKA version " + std::to_string(ver));
    }
    if ((int) n_embd != c.n_embd) {
        fclose(f);
        throw std::runtime_error("ablit: embedding width mismatch (" + std::to_string(n_embd) + " vs model " +
                                 std::to_string(c.n_embd) + ")");
    }
    if ((int) layer_lo > (int) layer_hi || (int) layer_hi >= c.n_layer) {
        fclose(f);
        throw std::runtime_error("ablit: layer range " + std::to_string(layer_lo) + "-" + std::to_string(layer_hi) +
                                 " out of bounds for " + std::to_string(c.n_layer) + " layers");
    }
    const uint32_t n_layers = layer_hi - layer_lo + 1;
    if (n_vecs != 1 && n_vecs != n_layers) {
        fclose(f);
        throw std::runtime_error("ablit: expected 1 or " + std::to_string(n_layers) + " direction vector(s), got " +
                                 std::to_string(n_vecs));
    }
    if (!std::isfinite(alpha) || alpha <= 0.f) {
        fclose(f);
        throw std::runtime_error("ablit: invalid default alpha");
    }
    std::vector<float> vecs((size_t) n_vecs * n_embd);
    const size_t got = fread(vecs.data(), sizeof(float), vecs.size(), f);
    fclose(f);
    if (got != vecs.size()) throw std::runtime_error("ablit: truncated BNKA file " + path);
    for (uint32_t v = 0; v < n_vecs; ++v) {
        double n2 = 0.0;
        float * p = vecs.data() + (size_t) v * n_embd;
        for (uint32_t i = 0; i < n_embd; ++i) {
            if (!std::isfinite(p[i])) throw std::runtime_error("ablit: non-finite entry in direction vector");
            n2 += (double) p[i] * p[i];
        }
        if (n2 < 1e-12) throw std::runtime_error("ablit: zero direction vector");
        const float inv = (float) (1.0 / std::sqrt(n2));
        for (uint32_t i = 0; i < n_embd; ++i) p[i] *= inv;
    }
    AblitInfo info;
    info.loaded = true;
    info.layer_lo = (int) layer_lo;
    info.layer_hi = (int) layer_hi;
    info.default_alpha = alpha;
    info.generation = ablit_info_.generation + 1;
    info.path = path;
    for (DsEngine * s = this; s; s = s->next_.get()) s->load_ablit_here(info, (int) n_vecs, vecs);
    if (opt_.verbose)
        fprintf(stderr, "bnk: abliteration hot-loaded from %s (layers %d-%d, %s, default alpha %.3f, %.1f KiB/GPU)\n",
                path.c_str(), info.layer_lo, info.layer_hi, n_vecs == 1 ? "shared dir" : "per-layer dirs",
                info.default_alpha, (vecs.size() * sizeof(float)) / 1024.0);
    return info;
}

void DsEngine::load_ablit_here(const AblitInfo & info, int n_vecs, const std::vector<float> & vecs) {
    DeviceScope ds(dev_);
    join_commit_here();
    CUDA_CHECK(cudaStreamSynchronize(st_));
    drop_ablit_graphs_here();
    ablit_vecs_.alloc(vecs.size());
    CUDA_CHECK(cudaMemcpy(ablit_vecs_.p, vecs.data(), vecs.size() * sizeof(float), cudaMemcpyHostToDevice));
    ablit_info_ = info;
    ablit_n_vecs_ = n_vecs;
    for (size_t i = parked_.size(); i-- > 0;)
        if (parked_[i].ablit_tag != 0) drop_parked(i);
    Seq * keep = cur_;
    for (auto & q : seqs_) {
        if (q->ablit_tag != 0 && q->ablit_tag != ablit_tag_for(q->ablit_alpha)) {
            use(q.get());
            reset_here();
            q->ablit_alpha = 0.f;
            q->ablit_tag = 0;
        }
    }
    use(keep);
}

void DsEngine::unload_ablit() {
    join_commit();
    const bool was = ablit_info_.loaded;
    for (DsEngine * s = this; s; s = s->next_.get()) s->unload_ablit_here();
    if (was && opt_.verbose) fprintf(stderr, "bnk: abliteration unloaded (regular model active)\n");
}

void DsEngine::unload_ablit_here() {
    DeviceScope ds(dev_);
    join_commit_here();
    CUDA_CHECK(cudaStreamSynchronize(st_));
    drop_ablit_graphs_here();
    ablit_vecs_.free();
    ablit_info_.loaded = false;
    ablit_info_.layer_lo = 0;
    ablit_info_.layer_hi = -1;
    ablit_info_.default_alpha = 0.f;
    ablit_info_.path.clear();
    ablit_n_vecs_ = 0;
    for (size_t i = parked_.size(); i-- > 0;)
        if (parked_[i].ablit_tag != 0) drop_parked(i);
    Seq * keep = cur_;
    for (auto & q : seqs_) {
        if (q->ablit_tag != 0 || q->ablit_alpha != 0.f) {
            use(q.get());
            reset_here();
            q->ablit_alpha = 0.f;
            q->ablit_tag = 0;
        }
    }
    use(keep);
}

void DsEngine::set_slot_ablit(float alpha) {
    if (alpha != 0.f && !ablit_info_.loaded)
        throw std::runtime_error("abliteration vector is not loaded");
    const uint64_t tag = ablit_tag_for(alpha);
    for (DsEngine * s = this; s; s = s->next_.get()) s->set_slot_ablit_here(alpha, tag);
}

void DsEngine::set_slot_ablit_here(float alpha, uint64_t tag) {
    cur_->ablit_alpha = alpha;
    cur_->ablit_tag = tag;
}

bool DsEngine::help_acquire(int cells) {
    if (!help_elastic_ || pl0_ < 0) return pl0_ >= 0;
    if (help_on_) return true;
    DeviceScope ds(dev_);
    const DsConfig & c = model_.ds;
    // the weights, and the mirror of the conversation being read up to the read's end
    const bool use_bnkv = kv_bnkv();
    const bool use_zh = kv_bnkv_zh();
    const size_t qh_row_b = ds_bnkv_qh_row_bytes(kv_mode(), c.head_dim);
    const int want = std::max(ctx_bucket(cells), cur_->ctx_mapped);
    size_t mirror = 0;
    auto is_perm_kv = [&](int il) {
        return std::find(kv_local_srcs_.begin(), kv_local_srcs_.end(), il) != kv_local_srcs_.end();
    };
    for (int il = pl0_; il < pl1_; ++il)
        if (c.is_kv_src(il) && !is_perm_kv(il)) {
            const size_t rows = (size_t) want / c.ratio[il] + kMaxWindow;
            mirror += (use_bnkv ? (vmem_round(rows * (c.head_dim / 2)) +
                                   (use_zh ? vmem_round(rows * qh_row_b) : 0) +
                                   vmem_round(rows * 2 * sizeof(half)))
                                : vmem_round(rows * c.head_dim * sizeof(half))) +
                      vmem_round(rows * c.idx_dim * sizeof(half));
        }
    const size_t need = vmem_round(model_.prompt_layer_bytes()) + mirror + (64u << 20);
    budget_.sync();
    budget_.begin_pool();
    struct PoolDrain { VramBudget & b; ~PoolDrain() { b.drain_pool(); } } pool_guard{budget_};
    // Prefer borrowing from this stage's idle expert cache BEFORE shrinking pf_.stage_b so helper GPUs keep full
    // 384 MiB staging buffers and prefetch 3x more experts during attention (zero permanent decode expert loss!).
    help_saved_stage_ = 0;
    if (budget_.free() < need) {
        const size_t deficit = need - budget_.free() + (32ull << 20);
        const double tl0 = now_ms();
        const size_t lent = cache_.lend(deficit, help_lent_, st_);
        budget_.sync();
        if (lent > 0 && opt_.verbose)
            fprintf(stderr, "bnk: GPU %d prompt helper: borrowed %.2f GiB from idle expert cache in %.0f ms (%.2f GiB free)\n",
                    dev_, lent / 1073741824.0, now_ms() - tl0, budget_.free() / 1073741824.0);
    }
    if (budget_.free() < need && pf_.stage_bytes > (128ull << 20)) {
        const size_t min_stage = vmem_round(128ull << 20);
        const size_t deficit = need - budget_.free();
        const size_t shrink_each = vmem_round((deficit + 1) / 2);
        const size_t target = pf_.stage_bytes > min_stage + shrink_each ? pf_.stage_bytes - shrink_each : min_stage;
        if (target < pf_.stage_bytes) {
            help_saved_stage_ = pf_.stage_bytes;
            for (int i = 0; i < 2; ++i) pf_.stage_b[i].shrink_to(target);
            pf_.stage_bytes = pf_.stage_b[0].mapped();
            budget_.sync();
        }
    }
    if (budget_.free() < need) {
        const size_t free_before_restore = budget_.free();
        cache_.restore_lent(help_lent_, st_);
        if (help_saved_stage_ > 0) {
            for (int i = 0; i < 2; ++i) pf_.stage_b[i].ensure(help_saved_stage_);
            pf_.stage_bytes = pf_.stage_b[0].mapped();
            help_saved_stage_ = 0;
        }
        if (opt_.verbose)
            fprintf(stderr, "bnk: GPU %d prompt helper: %.2f GiB free of the %.2f it needs: this read runs without it\n",
                    dev_, free_before_restore / 1073741824.0, need / 1073741824.0);
        return false;
    }
    try {
        help_arena_.ensure(vmem_round(model_.prompt_layer_bytes()));
    } catch (const std::runtime_error &) {
        cache_.restore_lent(help_lent_, st_);
        if (help_saved_stage_ > 0) {
            for (int i = 0; i < 2; ++i) pf_.stage_b[i].ensure(help_saved_stage_);
            pf_.stage_bytes = pf_.stage_b[0].mapped();
            help_saved_stage_ = 0;
        }
        return false;
    }
    model_.place_prompt_layers(help_arena_.as<uint8_t>(), st_);
    help_on_ = true;
    help_seq_ = cur_;
    try {
        for (int il = pl0_; il < pl1_; ++il)   // the current conversation's mirror as far as its own context is mapped
            if (c.is_kv_src(il) && !is_perm_kv(il)) {
                const size_t rows = (size_t) cur_->ctx_mapped / c.ratio[il] + kMaxWindow;
                if (use_bnkv) {
                    cur_->ckv_buf[il].ensure(rows * (c.head_dim / 2));
                    if (use_zh) cur_->ckv_qh_buf[il].ensure(rows * qh_row_b);
                    cur_->ckv_sc_buf[il].ensure(rows * 2 * sizeof(half));
                } else {
                    cur_->ckv_buf[il].ensure(rows * c.head_dim * sizeof(half));
                }
                cur_->ikc_buf[il].ensure(rows * c.idx_dim * sizeof(half));
            }
        CUDA_CHECK(cudaStreamSynchronize(st_));
    } catch (const std::runtime_error &) {
        help_release();
        return false;
    }
    return true;
}

void DsEngine::help_release() {
    if (!help_elastic_ || !help_on_) return;
    DeviceScope ds(dev_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    budget_.begin_pool();
    struct PoolDrain { VramBudget & b; ~PoolDrain() { b.drain_pool(); } } pool_guard{budget_};
    model_.unplace_prompt_layers();
    help_arena_.shrink_to(0);
    help_on_ = false;
    help_seq_ = nullptr;
    const DsConfig & c = model_.ds;
    auto is_perm_kv = [&](int il) {
        return std::find(kv_local_srcs_.begin(), kv_local_srcs_.end(), il) != kv_local_srcs_.end();
    };
    for (auto & q : seqs_)
        for (int il = pl0_; il < pl1_; ++il)
            if (c.is_kv_src(il) && !is_perm_kv(il)) {
                q->ckv_buf[il].shrink_to(0);
                q->ckv_qh_buf[il].shrink_to(0);
                q->ckv_sc_buf[il].shrink_to(0);
                q->ikc_buf[il].shrink_to(0);
            }
    if (help_saved_stage_ > 0) {
        try {
            for (int i = 0; i < 2; ++i) pf_.stage_b[i].ensure(help_saved_stage_);
            pf_.stage_bytes = pf_.stage_b[0].mapped();
        } catch (...) {}
        help_saved_stage_ = 0;
    }
    if (!help_lent_.empty()) {
        const double tl0 = now_ms();
        const size_t bytes = help_lent_.bytes();
        cache_.restore_lent(help_lent_, st_);
        if (opt_.verbose)
            fprintf(stderr, "bnk: GPU %d prompt helper: restored %.2f GiB to expert cache in %.0f ms\n",
                    dev_, bytes / 1073741824.0, now_ms() - tl0);
    }
}

void DsEngine::reset_here() {
    DeviceScope ds(dev_);
    join_commit_here();
    cur_->history.clear();
    cur_->pending_T = 0;
    cur_->spec_T = 0;
    cur_->spec_lane = -1;
    spec_ = false;
    spec_stages_ = 0;
    la_done_stages_ = 0;
    for (auto & k : cur_->ckpts) k.pos = -1;
    each_state([&](float * d, size_t n) { CUDA_CHECK(cudaMemsetAsync(d, 0, n * 4, st_)); });
    if (kv_bnkv()) {
        const DsConfig & c = model_.ds;
        for (int il = 0; il < c.n_layer; ++il)
            if (has_kv_src(il) && cur_->ckc_cache_tag[il].p)
                ds_bnkv_cache_reset(DsBnkvCache{cur_->ckc_cache[il].p, cur_->ckc_cache_tag[il].p,
                                                cur_->ckc_cache_stamp[il].p, bnkv_miss_tok_.p, bnkv_miss_cnt_.p,
                                                bnkv_miss_bits_.p, bnkv_step_ctr_.p}, st_);
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    if (cur_->ctx_mapped > kCtxBaseline) map_ctx(std::min(opt_.max_ctx, kCtxBaseline));
    if (spark_) spark_->restart(0);
}

void DsEngine::checkpoint() {
    for (DsEngine * s = this; s; s = s->next_.get()) s->checkpoint_here();
}

void DsEngine::checkpoint_here() {
    DeviceScope ds(dev_);
    join_commit_here();
    const int p = pos();
    if (p == 0) return;
    for (auto & k : cur_->ckpts)
        if (k.pos == p) { k.age = ++ckpt_age_; return; }
    Checkpoint * slot = nullptr;
    for (auto & k : cur_->ckpts)
        if (k.pos < 0) { slot = &k; break; }
    if (!slot)
        slot = &*std::min_element(cur_->ckpts.begin(), cur_->ckpts.end(), [](const Checkpoint & a, const Checkpoint & b) { return a.age < b.age; });
    size_t off = 0;
    each_snap([&](void * d, size_t b) {
        CUDA_CHECK(cudaMemcpyAsync(slot->host + off, d, b, cudaMemcpyDeviceToHost, st_));
        off += b;
    });
    CUDA_CHECK(cudaStreamSynchronize(st_));
    slot->pos = p;
    slot->age = ++ckpt_age_;
}

int DsEngine::rollback(int max_pos) {
    // Encoder SWA bounded replay (DeepInfer pattern): when the shared prefix extends well past the best saved
    // checkpoint, keep the already-computed compressed KV/index rows up to even_pos and rebuild the 128-token
    // sliding-window rings via bounded-SWA replay instead of throwing away tens of thousands of tokens.
    static const bool enc_replay = env_int("BNK_DS_ENCODER_REPLAY", 1) != 0;
    static const int replay_min = env_int("BNK_DS_ENCODER_REPLAY_MIN", 1024);
    if (enc_replay && pf_max_ > 0 && skip_layer() > 0 && max_pos >= model_.ds.window) {
        const int cur_p = pos();
        const int lim = std::min(max_pos, cur_p);
        const int even_pos = (lim / 2) * 2;
        int best_ckpt = -1;
        for (const auto & k : cur_->ckpts)
            if (k.pos >= 0 && k.pos <= lim && k.pos <= cur_p && k.pos > best_ckpt) best_ckpt = k.pos;
        const int W = model_.ds.window;
        if (even_pos >= W && even_pos < cur_p && (best_ckpt < 0 || even_pos - best_ckpt >= replay_min)) {
            bool has_img = false;
            for (int p = even_pos - W; p < even_pos; ++p)
                if (is_image_id(cur_->history[p])) { has_img = true; break; }
            if (!has_img) {
                const int rr = rollback_replay(even_pos);
                if (rr > 0) return rr;
            }
        }
    }
    const int r = rollback_here(max_pos);
    for (DsEngine * s = next_.get(); s; s = s->next_.get())
        if (s->rollback_here(max_pos) != r) throw std::runtime_error("rollback: the pipeline stages disagree");
    return r;
}

int DsEngine::rollback_here(int max_pos) {
    DeviceScope ds(dev_);
    join_commit_here();
    Checkpoint * best = nullptr;
    for (auto & k : cur_->ckpts)
        if (k.pos >= 0 && k.pos <= max_pos && k.pos <= pos() && (!best || k.pos > best->pos)) best = &k;
    if (!best) return -1;
    size_t off = 0;
    each_snap([&](void * d, size_t b) {
        CUDA_CHECK(cudaMemcpyAsync(d, best->host + off, b, cudaMemcpyHostToDevice, st_));
        off += b;
    });
    if (kv_bnkv()) {
        for (int il : kv_local_srcs_)
            if (cur_->ckc_cache_tag[il].p)
                ds_bnkv_cache_reset(DsBnkvCache{cur_->ckc_cache[il].p, cur_->ckc_cache_tag[il].p,
                                                cur_->ckc_cache_stamp[il].p, bnkv_miss_tok_.p, bnkv_miss_cnt_.p,
                                                bnkv_miss_bits_.p, bnkv_step_ctr_.p}, st_);
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    cur_->history.resize(best->pos);
    cur_->pending_T = 0;
    best->age = ++ckpt_age_;
    for (auto & k : cur_->ckpts)
        if (k.pos > best->pos) k.pos = -1;
    if (spark_) spark_->restart(best->pos);
    return best->pos;
}

void DsEngine::save_counts() {
    for (DsEngine * s = this; s; s = s->next_.get()) s->save_counts_here();
    // the warm start: what every stage holds in VRAM now, for the next load (expert_cache.h warm_ranking)
    if (opt_.counts_out.empty()) return;
    Ranking res;
    for (const DsEngine * s = this; s; s = s->next_.get()) {
        const Ranking r = s->cache_.resident_ranking();
        res.insert(res.end(), r.begin(), r.end());
    }
    if (!res.empty()) save_resident(resident_path(opt_.counts_out), res, model_.cfg.n_layer, model_.cfg.n_expert);
}

void DsEngine::save_counts_here() {
    if (opt_.counts_out.empty()) return;
    DeviceScope ds(dev_);
    const Config & c = model_.cfg;
    std::vector<uint32_t> now((size_t) c.n_layer * c.n_expert);
    CUDA_CHECK(cudaMemcpy(now.data(), counts_.p, now.size() * 4, cudaMemcpyDeviceToHost));
    if (saved_counts_.size() != now.size()) saved_counts_.assign(now.size(), 0);
    std::vector<uint32_t> delta(now.size());
    for (size_t i = 0; i < now.size(); ++i) delta[i] = now[i] - saved_counts_[i];
    saved_counts_ = now;
    merge_counts(delta, load_counts(opt_.counts_out, c.n_layer, c.n_expert));
    bnk::save_counts(opt_.counts_out, delta, c.n_layer, c.n_expert);
}

// ------------------------------------------------------------------------------------------------ vision
// The encoder (src/vision, projector deepseek41v) on the first stage's GPU, in a fixed workspace taken from the budget
// before the expert caches size themselves (an image of up to 1,024 cells: ~0.3 GiB); the image tokens' routing bias
// (the checkpoint's gate.bias_vl: exp_probs_b_vl.f32, next to the mmproj) on every stage.
void DsEngine::load_vision(const EngineOptions & opt) {
    DeviceScope ds(dev_);
    const Config & c = model_.cfg;
    images_ = std::make_unique<ImageStore>();
    images_->cache_limit = (size_t) (opt.vision_cache_gib * 1073741824.0);
    images_->open(opt.mmproj, dev_, nullptr, opt.verbose);
    VisionEncoder & enc = images_->encoder();
    if (enc.cfg().kind != Projector::DeepSeek41V)
        throw std::runtime_error("vision: " + opt.mmproj + " is not a DeepSeek-V4.1 encoder (projector deepseek41v)");
    if (enc.cfg().out_dim != c.n_embd)
        throw std::runtime_error("vision: the encoder's output (" + std::to_string(enc.cfg().out_dim) + ") does not match the model (" +
                                 std::to_string(c.n_embd) + ")");
    // the model's own cap (vision_max_n_token: the server never sends more), or less through BNK_IMAGE_MAX_TOKENS
    const int max_cells = std::min(env_int("BNK_IMAGE_MAX_TOKENS", 1024), 1024);
    const size_t ws = vmem_round(enc.workspace_bytes(max_cells));
    vis_ws_.reserve(ws, &budget_, "vision workspace", false);
    vis_ws_.ensure(ws);
    enc.set_workspace(vis_ws_.ptr(), ws);
    // the vocabulary's image token (its row is overwritten; any id would do, this one is the reference's)
    const auto vocab = model_.gguf.get_str_arr("tokenizer.ggml.tokens");
    for (size_t i = 0; i < vocab.size(); ++i)
        if (vocab[i] == "<\uff5cdeepseek_image\uff5c>") image_token_ = (int32_t) i;
    // the routing bias of image tokens
    const std::string dir = opt.mmproj.substr(0, opt.mmproj.find_last_of('/') + 1), bias = dir + "exp_probs_b_vl.f32";
    std::vector<float> b((size_t) c.n_layer * c.n_expert);
    FILE * f = fopen(bias.c_str(), "rb");
    const bool ok = f && fread(b.data(), 4, b.size(), f) == b.size() && fgetc(f) == EOF;
    if (f) fclose(f);
    if (!ok) throw std::runtime_error("vision: " + bias + " (the image tokens' routing bias, " + std::to_string(b.size() * 4) +
                                      " bytes) is missing or the wrong size: ./models.sh download fetches it with the mmproj");
    for (DsEngine * s = this; s; s = s->next_.get()) {
        DeviceScope d2(s->dev_);
        s->probs_b_vl_.alloc(b.size());
        CUDA_CHECK(cudaMemcpy(s->probs_b_vl_.p, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
    }
    if (opt.verbose)
        fprintf(stderr, "bnk: vision: workspace %.0f MiB on GPU %d (images up to %d cells), image token %d, routing bias %s\n",
                ws / 1048576.0, dev_, max_cells, image_token_, bias.c_str());
}

// ------------------------------------------------------------------------------------------------ Engram
// the hash ids of the n-grams ending at position p of `hist` (engram.py NgramHashState): rows[col]
void DsEngine::engram_hash(int e, const std::vector<int32_t> & hist, int p, uint64_t * rows) const {
    const DsConfig & c = model_.ds;
    const int64_t pad = c.eg_token_map[c.eg_pad];
    auto cid = [&](int32_t t) -> int64_t { return t < 0 || t >= (int32_t) c.eg_token_map.size() ? -1 : c.eg_token_map[t]; };
    uint64_t toks[16];
    bool blocked = false;
    for (int s = 0; s < c.eg_ngram; ++s) {
        const int q = p - s;
        const int64_t v = q < 0 ? -1 : cid(hist[q]);
        blocked = blocked || v < 0;
        toks[s] = (uint64_t) (blocked ? pad : v);
    }
    uint64_t rolling = toks[0] * c.eg_mult[e][0];
    for (int o = 1; o < c.eg_ngram; ++o) {
        rolling ^= toks[o] * c.eg_mult[e][o];
        for (int h = 0; h < c.eg_heads; ++h) {
            const int col = (o - 1) * c.eg_heads + h;
            rows[col] = rolling % c.eg_primes[e][col] + c.eg_offsets[e][col];
        }
    }
}

// the window's table rows into the mapped host buffers (before the graph runs). The rows sit in the memory-mapped
// table on the NVMe: a row not in the page cache costs a ~100 us fault, so the rows are read on several threads at
// once (48 rows a token: one thread took ~5 ms a token on a cold table).
void DsEngine::engram_advise() {
    static const bool willneed = env_int("BNK_DS_EG_WILLNEED", 1) != 0;
    if (!willneed) return;
    const DsConfig & c = model_.ds;
    const int cols = c.eg_cols();
    const long page = sysconf(_SC_PAGESIZE);
    uint64_t rows[64];
    thread_local std::vector<std::pair<uintptr_t, size_t>> pages;
    pages.clear();
    for (size_t e = 0; e < c.engram_layers.size(); ++e) {
        if (!h_eg_rows_[e]) continue;
        const TensorRef & tab = *model_.engram_tab[e];
        const size_t rb = tab.row_bytes();
        for (const Win & w : wins_) {
            for (int tw = 0; tw < w.T; ++tw) {
                engram_hash((int) e, w.q->history, w.pos0 + tw, rows);
                for (int col = 0; col < cols; ++col) {
                    const uintptr_t a = (uintptr_t) (tab.data + rows[col] * rb), a0 = a & ~(uintptr_t) (page - 1);
                    pages.push_back({a0, (size_t) (a - a0) + rb});
                }
            }
        }
    }
    if (pages.empty()) return;
    std::sort(pages.begin(), pages.end());
    uintptr_t prev_a0 = 0;
    size_t prev_len = 0;
    for (const auto & [a0, len] : pages) {
        if (a0 == prev_a0 && len <= prev_len) continue;
        madvise((void *) a0, len, MADV_WILLNEED);
        prev_a0 = a0;
        prev_len = len;
    }
}

void DsEngine::engram_gather(bool do_advise, bool use_pool) {
    const DsConfig & c = model_.ds;
    const double t0 = now_ms();
    const int cols = c.eg_cols();
    struct Job { int e, t, p; const std::vector<int32_t> * hist; };
    std::vector<Job> jobs;
    for (size_t e = 0; e < c.engram_layers.size(); ++e) {
        if (!h_eg_rows_[e]) continue;
        for (const Win & w : wins_)
            for (int tw = 0; tw < w.T; ++tw) jobs.push_back({(int) e, w.r0 + tw, w.pos0 + tw, &w.q->history});
    }
    if (jobs.empty()) return;
    if (do_advise) engram_advise();
    auto run = [&](size_t j0, size_t j1, int c0, int c1) {   // jobs [j0, j1), columns [c0, c1)
        uint64_t rows[64];
        for (size_t j = j0; j < j1; ++j) {
            const Job & jb = jobs[j];
            const TensorRef & tab = *model_.engram_tab[jb.e];
            const size_t rb = tab.row_bytes();
            engram_hash(jb.e, *jb.hist, jb.p, rows);
            for (int col = c0; col < c1; ++col)
                memcpy(h_eg_rows_[jb.e] + ((size_t) jb.t * cols + col) * rb, tab.data + rows[col] * rb, rb);
        }
    };
    // on the CPU pool's threads (spinning, ready): BNK_DS_EG_THREADS_DECODE=1 runs it here, N > 1 spawns N threads.
    // When use_pool == false (overlapped downstream stage gather while GPU 0 runs service_cpu on the SpinPool),
    // spawn lightweight I/O threads instead of contending on the SpinPool!
    static const int nth = std::max(0, std::min(64, env_int("BNK_DS_EG_THREADS_DECODE", 0)));
    if (nth == 1 || jobs.size() * cols < 16) run(0, jobs.size(), 0, cols);
    else if (nth == 0 && use_pool) {
        const int total = (int) jobs.size() * cols;   // (job, column) units split over the pool
        cpu_->parallel([&](int part, int nparts) {
            const int u0 = (int) ((int64_t) total * part / nparts), u1 = (int) ((int64_t) total * (part + 1) / nparts);
            for (int u = u0; u < u1;) {
                const int j = u / cols, c0 = u % cols, c1 = std::min(cols, c0 + (u1 - u));
                run(j, j + 1, c0, c1);
                u += c1 - c0;
            }
        });
    } else {
        const int nt = nth > 0 ? nth : 16;
        std::vector<std::thread> th;
        for (int i = 0; i < nt; ++i) th.emplace_back(run, 0, jobs.size(), cols * i / nt, cols * (i + 1) / nt);
        for (auto & t : th) t.join();
    }
    if (use_pool) head_->times.ple_ms += now_ms() - t0;   // only charge critical-path (unoverlapped) time
}

void DsEngine::engram(int il, int T) {
    const DsConfig & c = model_.ds;
    const DsLayer & L = model_.layers[il];
    const int e = c.engram_index(il), E = c.n_embd;
    const TensorRef & tab = *model_.engram_tab[e];
    const int64_t rows = (int64_t) T * c.eg_cols(), D = (int64_t) c.eg_cols() * c.eg_dim;
    QMat rm{h_eg_rows_[e], (int) tab.type, rows, tab.ne[0], tab.row_bytes()};
    dequant_rows(rm, 0, rows, eg_emb_, st_);
    quantize_act(eg_emb_, D, T, D, act2_, st_);
    gemv(L.eg_wkv, &act2_, nullptr, 0, T, eg_kv_, (int64_t) (c.hc + 1) * E, false, st_);
    ds_engram_gate(res_, eg_kv_, (int64_t) (c.hc + 1) * E, eg_kv_.p + (size_t) c.hc * E, (int64_t) (c.hc + 1) * E, F(L.eg_gate),
                   T, c.hc, E, c.eps, st_);
}

// ------------------------------------------------------------------------------------------------ the forward
void DsEngine::attn(int il, int T) {
    const DsConfig & c = model_.ds;
    const DsLayer & L = model_.layers[il];
    const int E = c.n_embd, H = c.n_head, D = c.head_dim, QL = c.q_lora, R = c.n_rot, IH = c.idx_heads, ID = c.idx_dim;
    const int ratio = c.ratio[il];
    const bool src = c.is_kv_src(il), isrc = c.is_idx_src(il);
    static const bool op_prof = env_int("BNK_DS_OP_PROF", 0) != 0;
    const bool do_prof = op_prof && !opt_.use_graphs;
    static const bool dual_st = env_int("BNK_DS_DUAL_STREAM", 1) != 0;
    const bool use_aux = dual_st && !do_prof && st_aux_ != nullptr;
    auto lap = [&](double & dst, double & t_last) {
        if (!do_prof) return;
        CUDA_CHECK(cudaStreamSynchronize(st_));
        const double now = now_ms();
        dst += now - t_last;
        t_last = now;
    };
    double t_op = 0.0;
    if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(st_)); t_op = now_ms(); }
    // When dual-stream is active, fork independent small projections (kv, comp_kv, comp_gate, idx_proj) onto st_aux_
    // so they execute concurrently with the q_a -> rmsnorm -> quantize -> q_b -> idx_q_b chain inside the CUDA graph!
    cudaStream_t s_kv = use_aux ? st_aux_ : st_;
    if (use_aux) {
        CUDA_CHECK(cudaEventRecord(ev_aux0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(st_aux_, ev_aux0_, 0));
    }
    if (L.qkv_a.valid()) {
        gemv(L.qkv_a, &act_, nullptr, 0, T, qr_, QL, false, st_, GemvSplit{QL, kvr_, D});
    } else {
        gemv(L.q_a, &act_, nullptr, 0, T, qr_, QL, false, st_);
        gemv(L.kv, &act_, nullptr, 0, T, kvr_, D, false, s_kv);
    }
    if (L.comp_all.valid() && src) {
        if (ratio > 1 && isrc) {
            GemvSplit sp;
            sp.r1 = D; sp.y2 = sc_raw_[lane_][il].p; sp.ldy2 = D;
            sp.r2 = 2 * D; sp.y3 = iw_.p; sp.ldy3 = IH;
            gemv(L.comp_all, nullptr, xn_, E, T, ckv_raw_[lane_][il], D, false, s_kv, sp);
        } else if (ratio > 1) {
            gemv(L.comp_all, nullptr, xn_, E, T, ckv_raw_[lane_][il], D, false, s_kv,
                 GemvSplit{D, sc_raw_[lane_][il].p, D});
        } else if (isrc) {
            gemv(L.comp_all, nullptr, xn_, E, T, ckv_raw_[lane_][il], D, false, s_kv,
                 GemvSplit{D, iw_.p, IH});
        } else {
            gemv(L.comp_kv, nullptr, xn_, E, T, ckv_raw_[lane_][il], D, false, s_kv);
        }
    } else {
        if (src) {
            gemv(L.comp_kv, nullptr, xn_, E, T, ckv_raw_[lane_][il], D, false, s_kv);
            if (ratio > 1) gemv(L.comp_gate, nullptr, xn_, E, T, sc_raw_[lane_][il], D, false, s_kv);
        }
        if (isrc) gemv(L.idx_proj, nullptr, xn_, E, T, iw_, IH, false, s_kv);
    }
    rmsnorm_rows(qr_, F(L.q_a_norm), qrn_, T, QL, QL, QL, c.eps, st_);
    quantize_act(qrn_, QL, T, QL, act2_, st_);
    gemv(L.q_b, &act2_, nullptr, 0, T, q_, (int64_t) H * D, false, st_);
    if (isrc) gemv(L.idx_q_b, nullptr, qrn_, QL, T, iq_, (int64_t) IH * ID, false, st_);
    if (use_aux) {
        CUDA_CHECK(cudaEventRecord(ev_aux1_, st_aux_));
        CUDA_CHECK(cudaStreamWaitEvent(st_, ev_aux1_, 0));
    }
    lap(op_prof_.attn_qkv, t_op);
    const float scale = 1.f / sqrtf((float) D);
    trace(st_, il, "qr_norm", qrn_, T, QL);
    trace(st_, il, "q", q_, T, (int64_t) H * D);
    trace(st_, il, "kv_raw", kvr_, T, D);
    const int G = c.o_groups, GW = H * D / G, OL = c.o_lora;
    const bool fuse_o_q = (L.o_a.layout == 1 && OL % 16 == 0);
    if (fuse_o_q) {
        act2_.T = T;
        act2_.cols = (int64_t) H * D;
        act2_.cols_pad = ((int64_t) H * D + 31) & ~31;
    }
    for (size_t wi = 0; wi < wins_.size(); ++wi) {
        const Win & w = wins_[wi];
        const int * pos0 = &d_par_[wi].pos0;
        const size_t r = (size_t) w.r0;
        ds_rope_kv_prep(q_.p + r * H * D, H, kvr_.p + r * D, F(L.kv_norm), w.q->ring[il], w.T, D, R, pos0, rope_of(il), c.eps, st_);
        const bool use_bnkv = kv_bnkv();
        if (src) {
            const float * ckv = ckv_raw_[lane_][il].p + r * D, * sc = ratio > 1 ? sc_raw_[lane_][il].p + r * D : nullptr;
            if (use_bnkv)
                ds_compress_bnkv(ckv, sc, w.q->st_kv[il], w.q->st_sc[il], F(L.comp_norm), (const half *) L.idx_k.data,
                                 F(L.idx_k_norm), w.q->ckc_q4[il], w.q->ckc_sc[il], w.q->ckc_host_dev[il], w.q->ikc[il],
                                 w.T, ratio, D, ID, R, pos0, rope_comp_, c.eps, st_, w.q->ckc_cache_tag[il].p,
                                 w.q->ckc_qh[il].p, ds_bnkv_zh_mode(kv_mode()));
            else
                ds_compress(ckv, sc, w.q->st_kv[il], w.q->st_sc[il], F(L.comp_norm), (const half *) L.idx_k.data, F(L.idx_k_norm),
                            w.q->ckc[il], w.q->ikc[il], w.T, ratio, D, ID, R, pos0, rope_comp_, c.eps, st_);
            if (w.commit) ds_compress_commit(ckv, sc, w.q->st_kv[il], w.q->st_sc[il], w.T, ratio, D, pos0, st_);
        }
        if (ratio) {
            const int ks = c.kv_src[il];
            if (isrc) {
                ds_rope_heads(iq_.p + r * IH * ID, w.T, IH, ID, R, pos0, rope_comp_, st_);
                const int n_max = (int) std::min<int64_t>(lds_, ctx_grid_ / ratio + 1);
                static const bool compact_idx = env_int("BNK_DS_INDEX_COMPACT", 1) != 0;
                const bool use_compact = compact_idx && c.cand_src >= 0 && c.cand_blocks > 0 && c.cand_bs > 0;
                if (use_compact && il > c.cand_src) {
                    const int64_t lds_c = (int64_t) c.cand_blocks * c.cand_bs;
                    ds_index_scores_cand_compact(iq_.p + r * IH * ID, w.q->ikc[ks], iw_.p + r * IH,
                                                 scores_.p + r * lds_c, lds_c, w.T, IH, ID, ratio, c.cand_bs,
                                                 c.cand_blocks, pos0, cand_ids_.p + r * c.cand_blocks,
                                                 cand_cnt_.p + r, st_);
                    ds_topk_select_cand_compact(scores_.p + r * lds_c, lds_c, w.T, ratio, c.cand_bs, c.cand_blocks,
                                                c.idx_topk, pos0, cand_ids_.p + r * c.cand_blocks, cand_cnt_.p + r,
                                                idx_.p + r * c.idx_topk, st_);
                } else {
                    const uint32_t * cand = !use_compact && c.cand_src >= 0 && il > c.cand_src
                                                ? cand_.p + r * ds_candidate_words(n_blocks_max_)
                                                : nullptr;
                    static const bool sparse_scores = env_int("BNK_DS_INDEX_MASK_SCORES", 0) != 0;
                    const bool can_prune = (int64_t) n_max > (int64_t) c.cand_blocks * c.cand_bs;
                    ds_index_scores(iq_.p + r * IH * ID, w.q->ikc[ks], iw_.p + r * IH, scores_.p + r * lds_, w.T, IH, ID,
                                    ratio, n_max, lds_, pos0, st_, sparse_scores && can_prune ? cand : nullptr, c.cand_bs);
                    if (il == c.cand_src) {
                        if (use_compact)
                            ds_cand_blocks_compact(scores_.p + r * lds_, lds_, w.T, ratio, c.cand_bs, c.cand_blocks,
                                                   (n_max + c.cand_bs - 1) / c.cand_bs, pos0,
                                                   cand_scratch_.p + r * n_blocks_max_, cand_ids_.p + r * c.cand_blocks,
                                                   cand_cnt_.p + r, st_);
                        else
                            ds_cand_blocks(scores_.p + r * lds_, lds_, w.T, ratio, c.cand_bs, c.cand_blocks,
                                           (n_max + c.cand_bs - 1) / c.cand_bs, pos0,
                                           cand_scratch_.p + r * n_blocks_max_,
                                           cand_.p + r * ds_candidate_words(n_blocks_max_), st_);
                    }
                    ds_topk_select(scores_.p + r * lds_, lds_, w.T, ratio, c.idx_topk, pos0, cand, c.cand_bs,
                                   idx_.p + r * c.idx_topk, st_);
                }
            }
            lap(op_prof_.attn_idx, t_op);
            if (use_bnkv) {
                if (wi == 0) {
                    act2_.T = T;
                    act2_.cols = (int64_t) H * D;
                    act2_.cols_pad = ((int64_t) H * D + 31) & ~31;
                }
                DsBnkvCache dcache{w.q->ckc_cache[ks].p, w.q->ckc_cache_tag[ks].p, w.q->ckc_cache_stamp[ks].p,
                                   bnkv_miss_tok_.p, bnkv_miss_cnt_.p, bnkv_miss_bits_.p, bnkv_step_ctr_.p,
                                   bnkv_part_o_.p, bnkv_part_ml_.p, bnkv_s_hist_.p};
                ds_attention_bnkv(q_.p + r * H * D, w.q->ring[il], w.q->ckc_q4[ks], w.q->ckc_sc[ks],
                                  w.q->ckc_host_dev[ks], idx_.p + r * c.idx_topk, c.idx_topk, F(L.sinks),
                                  attn_o_.p + r * H * D, w.T, H, D, c.window, R, pos0, rope_of(il), scale, st_, -1,
                                  dcache, &act2_, w.r0, w.q->ckc_qh[ks].p, ds_bnkv_zh_mode(kv_mode()));
            } else
                ds_attention(q_.p + r * H * D, w.q->ring[il], w.q->ckc[ks], idx_.p + r * c.idx_topk, c.idx_topk, F(L.sinks),
                             attn_o_.p + r * H * D, w.T, H, D, c.window, R, pos0, rope_of(il), scale, st_, -1,
                             bnkv_part_o_.p, bnkv_part_ml_.p, fuse_o_q ? &act2_ : nullptr, w.r0);
            lap(op_prof_.attn_sdpa, t_op);
        } else {
            ds_attention(q_.p + r * H * D, w.q->ring[il], nullptr, nullptr, 0, F(L.sinks), attn_o_.p + r * H * D, w.T, H, D,
                         c.window, R, pos0, rope_of(il), scale, st_, -1,
                         bnkv_part_o_.p, bnkv_part_ml_.p, fuse_o_q ? &act2_ : nullptr, w.r0);
            lap(op_prof_.attn_sdpa, t_op);
        }
    }
    trace(st_, il, "attn_o", attn_o_, T, (int64_t) H * D);
    // the grouped low-rank output projection: group g takes heads [g * H/G, (g+1) * H/G)
    // (one quantization of the whole row, one block-diagonal GEMV: 8 x 2 launches were 16)
    if (!fuse_o_q && !(ratio && kv_bnkv())) quantize_act(attn_o_, (int64_t) H * D, T, (int64_t) H * D, act2_, st_);
    if (L.o_a.layout == 1 && OL % 16 == 0) {
        ActQ8 av = act2_;
        av.cols = GW;
        GemvSplit sp;
        sp.grp_rows = OL;
        sp.grp_cols = GW;
        gemv(L.o_a, &av, nullptr, 0, T, oa_, (int64_t) G * OL, false, st_, sp);
    } else
        for (int g = 0; g < G; ++g) {
            quantize_act(attn_o_.p + (size_t) g * GW, (int64_t) H * D, T, GW, act2_, st_);
            gemv(qmat_rows(L.o_a, (int64_t) g * OL, OL), &act2_, nullptr, 0, T, oa_.p + (size_t) g * OL, (int64_t) G * OL, false, st_);
        }
    quantize_act(oa_, (int64_t) G * OL, T, (int64_t) G * OL, act2_, st_);
    gemv(L.o_b, &act2_, nullptr, 0, T, out_, E, false, st_);
    lap(op_prof_.attn_o, t_op);
    trace(st_, il, "oa", oa_, T, (int64_t) G * OL);
    trace(st_, il, "attn_out", out_, T, E);
}

void DsEngine::moe(int il, int T) {
    const DsConfig & c = model_.ds;
    const DsLayer & L = model_.layers[il];
    const int E = c.n_embd, k = c.n_used, Fx = c.n_ff;
    const MoeLayerDesc d = cache_.desc(il);
    static const bool op_prof = env_int("BNK_DS_OP_PROF", 0) != 0;
    const bool do_prof = op_prof && !opt_.use_graphs;
    auto lap = [&](double & dst, double & t_last) {
        if (!do_prof) return;
        CUDA_CHECK(cudaStreamSynchronize(st_));
        const double now = now_ms();
        dst += now - t_last;
        t_last = now;
    };
    double t_op = 0.0;
    if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(st_)); t_op = now_ms(); }
    gemv(L.router, nullptr, xn_, E, T, rlogits_, c.n_expert, false, st_);
    static const bool mail_q8_cfg = env_int("BNK_DS_MAIL_Q8", 1) != 0 && !getenv("BNK_DS_TRACE_DUMP");
    const bool use_mail_q8 = mail_q8_cfg && store_->is_rlay(il) &&
                             model_.ev.layers[il].gate_type == GGML_TYPE_MXFP4 &&
                             model_.ev.layers[il].up_type == GGML_TYPE_MXFP4 &&
                             model_.ev.layers[il].down_type == GGML_TYPE_MXFP4 &&
                             (E & 63) == 0 && act_.q && act_.d && act_.s;
    if (T <= 8 && c.n_expert <= 512)
        moe_route_plan_ds(rlogits_, F(L.probs_b), c.n_expert, k, c.route_scale, c.route_norm, rids_, rw_, T, d, moes_, msg(il), xn_, E,
                          &d_par_->seq, counts_.p + (size_t) il * c.n_expert, st_, host_share(il), use_mail_q8 ? &act_ : nullptr);
    else {
        ds_route(rlogits_, F(L.probs_b), T, c.n_expert, k, c.route_scale, c.route_norm, rids_, rw_, st_);
        moe_plan(rids_, rw_, T, k, d, moes_, msg(il), xn_, E, &d_par_->seq, counts_.p + (size_t) il * c.n_expert, st_);
    }
    if (pull_P_) pull_launch(il);   // (after the plan's mailbox writes: see pull_launch)
    lap(op_prof_.moe_route, t_op);
    if (!opt_.use_graphs || head_->dump_all) {   // eager: answer the CPU part right here
        CUDA_CHECK(cudaStreamSynchronize(st_));
        const double tc0 = do_prof ? now_ms() : 0.0;
        MoeMsg * m = msg(il);
        tasks_.clear();
        for (int i = 0; i < m->n_miss; ++i) {
            if (!store_->blob(il, m->miss_e[i])) throw std::runtime_error("expert without a host copy routed to the CPU");
            tasks_.push_back({m->miss_t[i], 0, m->miss_e[i], m->miss_w[i]});
        }
        if (!tasks_.empty()) cpu_->run(il, T, m->x(), tasks_, m->out(E), m->x_fmt);
        if (do_prof) { op_prof_.moe_cpu += now_ms() - tc0; t_op = now_ms(); }
        // BNK_DS_TRACE_DUMP=prefix: layer 0's mailbox (the CPU's input rows and its answer) of the first forward
        static const char * td = getenv("BNK_DS_TRACE_DUMP");
        static bool dumped = false;
        if (td && il == 0 && !dumped) {
            dumped = true;
            FILE * fx = fopen((std::string(td) + ".x").c_str(), "wb"), * fo = fopen((std::string(td) + ".out").c_str(), "wb"),
                 * ft = fopen((std::string(td) + ".tasks").c_str(), "w");
            fwrite(m->x(), 4, (size_t) T * E, fx); fwrite(m->out(E), 4, (size_t) T * E, fo);
            for (const auto & tk : tasks_) fprintf(ft, "%d %d %.8g\n", tk.t, tk.expert, tk.w);
            fclose(fx); fclose(fo); fclose(ft);
            std::vector<float> xq_((size_t) T * E);
            CUDA_CHECK(cudaMemcpy(xq_.data(), xn_.p, xq_.size() * 4, cudaMemcpyDeviceToHost));
            double dd = 0; for (size_t i = 0; i < xq_.size(); ++i) dd += (xq_[i] - m->x()[i]) * (xq_[i] - m->x()[i]);
            fprintf(stderr, "trace dump: mailbox x vs xn_ rms diff %.3e; out row0 rms %.4g\n", sqrt(dd / xq_.size()),
                    sqrt([&]{ double s = 0; for (int i = 0; i < E; ++i) s += (double) m->out(E)[i] * m->out(E)[i]; return s / E; }()));
        }
        head_->times.misses += m->n_miss;
        head_->times.routed += (int64_t) T * k;
        head_->layer_misses[il] += m->n_miss;
        head_->layer_routed[il] += (int64_t) T * k;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        m->seq_done = m->seq_req;
    }
    // the shared expert (gate | up, the clamped SwiGLU inside the quantization of down's input)
    if (L.sh_gu.valid()) gemv(L.sh_gu, &act_, nullptr, 0, T, sg_, Fx, false, st_, GemvSplit{Fx, su_, Fx});
    else {
        gemv(L.sh_gate, &act_, nullptr, 0, T, sg_, Fx, false, st_);
        gemv(L.sh_up, &act_, nullptr, 0, T, su_, Fx, false, st_);
    }
    quantize_act_silu_mul(sg_, su_, Fx, T, Fx, act2_, st_);
    gemv(L.sh_down, &act2_, nullptr, 0, T, shared_out_, E, false, st_);
    if (fwd_any_ablit_ && ablit_has_layer(il))
        project_out_rows_per_row(shared_out_, ablit_vec_for(il), d_ablit_scales_, T, E, st_);
    lap(op_prof_.moe_shared, t_op);
    moe_hits(d, moes_, act_, T, k, E, Fx, st_);   // (a pulled expert sits in a spare slot of the same region)
    if (host_share256_ > 0) moe_hits(host_desc(il), moes_, act_, T, k, E, Fx, st_);   // the host share, over PCIe
    lap(op_prof_.moe_hits, t_op);
    moe_reduce(moes_, msg(il), shared_out_, ones_, moe_out_, T, k, E, st_, &d_par_->seq, false);
    lap(op_prof_.moe_reduce, t_op);
    if (pull_P_ && il > l0_)
        ds_pull_restore(pull_staged_.p + (size_t) il * pull_P_, pull_P_, const_cast<int32_t *>(d.slot_of), cache_.spare_slot(il, 0),
                        moes_.hits, pull_stats_.p, st_, pull_state_.p + il);
    trace(st_, il, "rlogits", rlogits_, T, c.n_expert);
    trace(st_, il, "rw", rw_, T, k);
    trace(st_, il, "shared_out", shared_out_, T, E);
    trace(st_, il, "moe_out", moe_out_, T, E);
    if (trace_layer(il)) {
        std::vector<int32_t> ids((size_t) T * k);
        CUDA_CHECK(cudaMemcpy(ids.data(), rids_.p, ids.size() * 4, cudaMemcpyDeviceToHost));
        fprintf(stderr, "trace L%d experts:", il);
        for (int t = 0; t < T; ++t) { fprintf(stderr, " ["); for (int j = 0; j < k; ++j) fprintf(stderr, "%d ", ids[t * k + j]); fprintf(stderr, "]"); }
        fprintf(stderr, " misses %d\n", msg(il)->n_miss);
    }
}

HostShare DsEngine::host_share(int il) const {
    HostShare hs;
    if (host_share256_ <= 0) return hs;
    hs.idx = store_->dev_index(il);
    hs.share256 = host_share256_;
    hs.min_u = host_min_u_;
    return hs;
}

// the layer's experts in the host store as a ggml-layout region the hit kernels can read over PCIe
MoeLayerDesc DsEngine::host_desc(int il) const {
    const LayerWeights & L = model_.ev.layers[il];
    const DsConfig & c = model_.ds;
    MoeLayerDesc hd;
    hd.slot_of = cache_.owns(il) ? cache_.desc(il).slot_of : nullptr;
    hd.base = store_->dev_base() + store_->layer_offset(il);
    hd.blob = store_->blob_bytes(il);
    hd.gate_type = L.gate_type;
    hd.down_type = L.down_type;
    hd.scales = L.exp_scales;
    if (store_->is_rlay(il)) {
        const RLayout & gl = store_->gate_layout(il), & dl = store_->down_layout(il);
        hd.gate_bytes = store_->gate_bytes(il);
        hd.up_bytes = store_->up_bytes(il);
        hd.grow = gl.row_bytes;
        hd.drow = dl.row_bytes;
        hd.rlay = 1;
        const uint32_t g5[5] = {gl.off_a, gl.off_b, gl.off_c, gl.off_d, gl.off_e}, d5[5] = {dl.off_a, dl.off_b, dl.off_c, dl.off_d, dl.off_e};
        for (int i = 0; i < 5; ++i) { hd.go[i] = g5[i]; hd.dof[i] = d5[i]; }
    } else {
        hd.gate_bytes = L.gate_bytes;
        hd.up_bytes = L.up_bytes;
        hd.grow = ggml_row_size((ggml_type) L.gate_type, c.n_embd);
        hd.drow = ggml_row_size((ggml_type) L.down_type, c.n_ff);
        hd.rlay = 0;
    }
    hd.slot_lo = HostShare{}.slot0;
    hd.slot_hi = HostShare{}.slot0 + (1 << 20);
    return hd;
}

void DsEngine::peer_miss_init() {
    const DsConfig & c = model_.ds;
    const int W = kMaxWindow, E = c.n_embd, Fx = c.n_ff;
    CUDA_CHECK(cudaStreamCreateWithFlags(&peer_.st, cudaStreamNonBlocking));
    peer_.hits.alloc(sizeof(HitList));
    peer_.x.alloc((size_t) W * E);
    peer_.gu.alloc((size_t) kPeerMaxExp * W * 2 * Fx);
    peer_.hq.alloc((size_t) kPeerMaxExp * W * Fx);
    peer_.hd.alloc((size_t) kPeerMaxExp * W * Fx / 32);
    peer_.part.alloc((size_t) kPeerMaxExp * W * E);
    peer_.out.alloc((size_t) W * E);
    const int64_t cols_pad = (E + 31) & ~31;
    peer_.actq.alloc((size_t) W * cols_pad);
    peer_.actd.alloc((size_t) W * cols_pad / 32);
    peer_.acts.alloc((size_t) W * cols_pad / 16);
    peer_.acth.alloc((size_t) W * cols_pad);
    peer_.act.q = peer_.actq; peer_.act.d = peer_.actd; peer_.act.s = peer_.acts; peer_.act.h = peer_.acth;
    peer_.moes.hits = (HitList *) peer_.hits.p;
    peer_.moes.gu = peer_.gu; peer_.moes.hq = peer_.hq; peer_.moes.hd = peer_.hd; peer_.moes.part = peer_.part;
    CUDA_CHECK(cudaHostAlloc((void **) &peer_.h_hits, sizeof(HitList), cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc((void **) &peer_.h_out, (size_t) W * E * sizeof(float), cudaHostAllocPortable));
    peer_.ready = true;
}

void DsEngine::peer_miss_launch(int il, int T, const float * h_x, const HitList & hl, const MoeLayerDesc & hd) {
    (void) il;
    DeviceScope ds(dev_);
    const DsConfig & c = model_.ds;
    const int E = c.n_embd, Fx = c.n_ff, k = hl.n;
    *peer_.h_hits = hl;
    CUDA_CHECK(cudaMemcpyAsync(peer_.hits.p, peer_.h_hits, sizeof(HitList), cudaMemcpyHostToDevice, peer_.st));
    CUDA_CHECK(cudaMemcpyAsync(peer_.x.p, h_x, (size_t) T * E * sizeof(float), cudaMemcpyHostToDevice, peer_.st));
    quantize_act(peer_.x.p, E, T, E, peer_.act, peer_.st);
    moe_hits(hd, peer_.moes, peer_.act, T, k, E, Fx, peer_.st);
    moe_reduce(peer_.moes, nullptr, nullptr, nullptr, peer_.out.p, T, k, E, peer_.st, nullptr, false);
    CUDA_CHECK(cudaMemcpyAsync(peer_.h_out, peer_.out.p, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToHost, peer_.st));
}

void DsEngine::peer_miss_join() {
    DeviceScope ds(dev_);
    CUDA_CHECK(cudaStreamSynchronize(peer_.st));
}

void DsEngine::head(int T, bool norm_done) {
    const DsConfig & c = model_.ds;
    if (!norm_done)
        ds_hc_pre_norm_q(res_, pre_, F(model_.output_norm), mixed_, xn_, T, c.hc, c.n_embd, c.eps, act_, st_);
    gemv(model_.output, &act_, nullptr, 0, T, logits_, c.n_vocab, false, st_);
}

bool DsEngine::layer_forward(int il, int T, bool attn_pre_done) {
    const DsConfig & c = model_.ds;
    const DsLayer & L = model_.layers[il];
    const int E = c.n_embd;
    static const bool op_prof = env_int("BNK_DS_OP_PROF", 0) != 0;
    const bool do_prof = op_prof && !opt_.use_graphs;
    static const bool dual_st = env_int("BNK_DS_DUAL_STREAM", 1) != 0;
    const bool use_aux = dual_st && !do_prof && st_aux_ != nullptr;
    static const bool mhc_fuse = env_int("BNK_DS_MHC_FUSE", 1) != 0;
    static const bool fold_feed = env_int("BNK_DS_SPARK_FOLD_FEED", 1) != 0;
    const bool do_fuse = mhc_fuse && !trace_layer(il);
    auto lap = [&](double & dst, double & t_last) {
        if (!do_prof) return;
        CUDA_CHECK(cudaStreamSynchronize(st_));
        const double now = now_ms();
        dst += now - t_last;
        t_last = now;
    };
    double t_op = 0.0;
    if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(st_)); t_op = now_ms(); }
    if (c.engram_index(il) >= 0) {
        engram(il, T);
        lap(op_prof_.engram, t_op);
    }
    if (!tgt_index_.empty() && tgt_index_[il] >= 0)   // the DSpark drafter reads this layer's attention input, by position
        for (size_t wi = 0; wi < wins_.size(); ++wi)
            ds_hc_mean_ring(res_.p + (size_t) wins_[wi].r0 * c.hc_dim(), tgt_.p + (size_t) tgt_index_[il] * E,
                            (int64_t) spark_->n_targets() * E, wins_[wi].T, c.hc, E, &d_par_[wi].pos0, kDsRing, st_);
    // the attention's mixes (independent of ds_hc_pre_norm_q & attn): overlap on st_aux_ inside CUDA graph!
    if (use_aux) {
        CUDA_CHECK(cudaEventRecord(ev_aux0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(st_aux_, ev_aux0_, 0));
    }
    ds_hc_mixes(res_, F(L.hc_attn_fn), F(L.hc_attn_scale), F(L.hc_attn_base), attn_pre_, post_, comb_, T, c.hc, E, c.eps, c.hc_eps,
                c.sinkhorn, use_aux ? st_aux_ : st_, mix_scratch_.p);
    trace(st_, il, "res_in", res_, T, c.hc_dim());
    trace(st_, il, "attn_pre", attn_pre_, T, c.hc);
    trace(st_, il, "post", post_, T, c.hc);
    trace(st_, il, "comb", comb_, T, c.hc * c.hc);
    if (!attn_pre_done)
        ds_hc_pre_norm_q(res_, pre_, F(L.attn_norm), mixed_, xn_, T, c.hc, E, c.eps, act_, st_);
    lap(op_prof_.hc_attn, t_op);
    trace(st_, il, "mixed", mixed_, T, E);
    trace(st_, il, "xn", xn_, T, E);
    attn(il, T);
    if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(st_)); t_op = now_ms(); }
    if (fwd_any_ablit_ && ablit_has_layer(il))
        project_out_rows_per_row(out_, ablit_vec_for(il), d_ablit_scales_, T, E, st_);
    if (do_fuse) {
        // Fused mHC attn post + ffn pre + rmsnorm + Q8 quantize (halves res_ HBM traffic & saves 1 launch/layer).
        ds_hc_post_pre_norm_q(out_, res_, post_, comb_, attn_pre_, F(L.ffn_norm), mixed_, xn_, T, c.hc, E, c.eps, act_, st_);
        if (use_aux) {
            CUDA_CHECK(cudaEventRecord(ev_aux0_, st_));
            CUDA_CHECK(cudaStreamWaitEvent(st_aux_, ev_aux0_, 0));
        }
        ds_hc_mixes(res_, F(L.hc_ffn_fn), F(L.hc_ffn_scale), F(L.hc_ffn_base), pre_next_, post_, comb_, T, c.hc, E, c.eps, c.hc_eps,
                    c.sinkhorn, use_aux ? st_aux_ : st_, mix_scratch_.p);
    } else {
        ds_hc_post(out_, res_, post_, comb_, T, c.hc, E, st_);
        trace(st_, il, "res_attn", res_, T, c.hc_dim());
        // FFN mixes are independent of ds_hc_pre_norm_q(ffn) and moe(): run on st_aux_ while st_ launches router + mailbox!
        if (use_aux) {
            CUDA_CHECK(cudaEventRecord(ev_aux0_, st_));
            CUDA_CHECK(cudaStreamWaitEvent(st_aux_, ev_aux0_, 0));
        }
        ds_hc_mixes(res_, F(L.hc_ffn_fn), F(L.hc_ffn_scale), F(L.hc_ffn_base), pre_next_, post_, comb_, T, c.hc, E, c.eps, c.hc_eps,
                    c.sinkhorn, use_aux ? st_aux_ : st_, mix_scratch_.p);
        ds_hc_pre_norm_q(res_, attn_pre_, F(L.ffn_norm), mixed_, xn_, T, c.hc, E, c.eps, act_, st_);
    }
    // Fold DSpark::feed() into the last layer's decode CUDA graph on st_aux_ right after ds_hc_mixes(ffn):
    // all target layers (37-39) have already written tgt_, and st_aux_ executes completely in parallel with
    // layer 39's CPU MoE wait!
    if (last_ && il == l1_ - 1 && spark_ && fold_feed && !head_->dump_all && !spark_->dumping() && !spec_) {
        cudaStream_t s_feed = use_aux ? st_aux_ : st_;
        for (size_t wi = 0; wi < wins_.size(); ++wi) {
            int sl_idx = -1;
            for (size_t si = 0; si < seqs_.size(); ++si)
                if (seqs_[si].get() == wins_[wi].q) { sl_idx = (int) si; break; }
            if (sl_idx >= 0) spark_->enqueue_feed_in_graph(s_feed, sl_idx, &d_par_[wi].pos0, wins_[wi].T);
        }
    }
    lap(op_prof_.hc_ffn, t_op);
    trace(st_, il, "xn_ffn", xn_, T, E);
    if (pull_P_) {
        // the first design waited for this layer's pull here; now the plan takes what has landed and the restore
        // (after the FFN) waits for a straggler, so a late pull costs the CPU an expert, not the GPU a stall
        if (pull_wait_ && il > l0_) CUDA_CHECK(cudaStreamWaitEvent(st_, ev_pull_join_, 0));
        if (il + 1 < l1_) pull_predict(il, T);
    }
    moe(il, T);
    if (use_aux) {
        CUDA_CHECK(cudaEventRecord(ev_aux1_, st_aux_));
        CUDA_CHECK(cudaStreamWaitEvent(st_, ev_aux1_, 0));
    }
    if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(st_)); t_op = now_ms(); }
    const bool fuse_next_attn = do_fuse && (il + 1 < l1_) && (c.engram_index(il + 1) < 0) &&
                                (tgt_index_.empty() || tgt_index_[il + 1] < 0) &&
                                !head_->dump_all && !trace_layer(il + 1);
    const bool fuse_head = do_fuse && (il == l1_ - 1) && last_ && !head_->dump_all;
    bool next_pre_done = false;
    if (fuse_next_attn || fuse_head) {
        const float * next_w = fuse_next_attn ? F(model_.layers[il + 1].attn_norm) : F(model_.output_norm);
        ds_hc_post_pre_norm_q(moe_out_, res_, post_, comb_, pre_next_, next_w, mixed_, xn_, T, c.hc, E, c.eps, act_, st_);
        next_pre_done = true;
    } else {
        ds_hc_post(moe_out_, res_, post_, comb_, T, c.hc, E, st_);
    }
    lap(op_prof_.hc_ffn, t_op);
    trace(st_, il, "res_out", res_, T, c.hc_dim());
    std::swap(pre_, pre_next_);
    if (head_->dump_all) {
        auto & dl = head_->dumped_layers;
        dl.resize(c.n_layer);
        dl[il].resize((size_t) T * c.hc_dim());
        CUDA_CHECK(cudaMemcpyAsync(dl[il].data(), res_.p, dl[il].size() * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
    }
    return next_pre_done;
}

void DsEngine::enqueue_forward(int T) {
    const DsConfig & c = model_.ds;
    const size_t HC = c.hc_dim();
    CUDA_CHECK(cudaMemcpyAsync(d_par_, h_par_, wins_.size() * sizeof(WinParams), cudaMemcpyHostToDevice, st_));
    if (fwd_any_ablit_)
        CUDA_CHECK(cudaMemcpyAsync(d_ablit_scales_, h_ablit_scales_, (size_t) T * sizeof(float), cudaMemcpyHostToDevice, st_));
    pre_ = pre_a_;
    pre_next_ = pre_b_;
    pull_pending_ = -1;
    if (first()) {
        dequant_gather(model_.tok_embd, h_tok_, T, x_, st_);
        hc_init(x_, res_, T, c.hc, c.n_embd, st_);
        ds_onehot(pre_, T, c.hc, st_);
    } else {
        if (p2p_prev_) {
            CUDA_CHECK(cudaMemcpyAsync(res_.p, xfer_dev_in_[lane_].p, (size_t) T * HC * 4, cudaMemcpyDeviceToDevice, st_));
            CUDA_CHECK(cudaMemcpyAsync(pre_, xfer_dev_in_[lane_].p + (size_t) kMaxWindow * HC, (size_t) T * c.hc * 4, cudaMemcpyDeviceToDevice, st_));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(res_.p, xfer_in_[lane_], (size_t) T * HC * 4, cudaMemcpyHostToDevice, st_));
            CUDA_CHECK(cudaMemcpyAsync(pre_, xfer_in_[lane_] + (size_t) kMaxWindow * HC, (size_t) T * c.hc * 4, cudaMemcpyHostToDevice, st_));
        }
        // Unpack newly written rows of any remote compressed-KV sources into this stage's local mirror.
        const cudaMemcpyKind in_kind = p2p_prev_ ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
        for (size_t j = 0; j < remote_kv_srcs_.size(); ++j) {
            const int ks = remote_kv_srcs_[j];
            CUDA_CHECK(cudaMemcpyAsync(kv_stage_.p, kv_xfer_in_[lane_][j], (size_t) T * kv_xfer_lay_.row_bytes,
                                       in_kind, st_));
            for (size_t wi = 0; wi < wins_.size(); ++wi) {
                const Win & w = wins_[wi];
                ds_kv_xfer_unpack(kv_stage_.p, kv_xfer_lay_, w.r0, w.q->ikc[ks].p, w.q->ckc[ks].p, w.q->ckc_q4[ks].p,
                                  w.q->ckc_qh[ks].p, w.q->ckc_sc[ks].p, w.q->ckc_host_dev[ks], w.q->ckc_cache_tag[ks].p,
                                  w.T, c.ratio[ks], &d_par_[wi].pos0, st_);
            }
        }
        static const bool compact_idx = env_int("BNK_DS_INDEX_COMPACT", 1) != 0;
        if (need_cand_in_ && n_blocks_max_ > 0) {
            if (compact_idx && c.cand_blocks > 0 && cand_ids_xfer_in_[lane_]) {
                CUDA_CHECK(cudaMemcpyAsync(cand_ids_.p, cand_ids_xfer_in_[lane_],
                                           (size_t) T * c.cand_blocks * sizeof(int32_t), in_kind, st_));
                CUDA_CHECK(cudaMemcpyAsync(cand_cnt_.p, cand_ids_xfer_in_[lane_] + (size_t) kMaxWindow * c.cand_blocks,
                                           (size_t) T * sizeof(int32_t), in_kind, st_));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(cand_.p, cand_xfer_in_[lane_],
                                           (size_t) T * ds_candidate_words(n_blocks_max_) * sizeof(uint32_t),
                                           in_kind, st_));
            }
        }
    }
    static const bool op_prof = env_int("BNK_DS_OP_PROF", 0) != 0;
    const bool do_prof = op_prof && !opt_.use_graphs;
    if (do_prof) op_prof_ = OpProf{};
    bool norm_done = false;
    for (int il = l0_; il < l1_; ++il) norm_done = layer_forward(il, T, norm_done);
    if (pull_P_ && l1_ - l0_ >= 2) CUDA_CHECK(cudaStreamWaitEvent(st_, ev_pull_join_, 0));   // the pull stream rejoins
    double t_x0 = 0.0;
    if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(st_)); t_x0 = now_ms(); }
    if (last_) head(T, norm_done);
    else {
        const cudaMemcpyKind xkind = p2p_next_ ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
        CUDA_CHECK(cudaMemcpyAsync(xfer_out_[lane_], res_.p, (size_t) T * HC * 4, xkind, st_));
        CUDA_CHECK(cudaMemcpyAsync(xfer_out_[lane_] + (size_t) kMaxWindow * HC, pre_, (size_t) T * c.hc * 4, xkind, st_));
        for (size_t j = 0; j < kv_push_srcs_.size(); ++j) {
            const int ks = kv_push_srcs_[j];
            for (size_t wi = 0; wi < wins_.size(); ++wi) {
                const Win & w = wins_[wi];
                ds_kv_xfer_pack(kv_stage_.p, kv_xfer_lay_, w.r0, w.q->ikc[ks].p, w.q->ckc[ks].p, w.q->ckc_q4[ks].p,
                                w.q->ckc_qh[ks].p, w.q->ckc_sc[ks].p, w.q->ckc_host_dev[ks], w.T, c.ratio[ks],
                                &d_par_[wi].pos0, st_);
            }
            CUDA_CHECK(cudaMemcpyAsync(kv_xfer_out_[lane_][j], kv_stage_.p, (size_t) T * kv_xfer_lay_.row_bytes,
                                       xkind, st_));
        }
        static const bool compact_idx = env_int("BNK_DS_INDEX_COMPACT", 1) != 0;
        if (send_cand_out_ && n_blocks_max_ > 0) {
            if (compact_idx && c.cand_blocks > 0 && cand_ids_xfer_out_[lane_]) {
                CUDA_CHECK(cudaMemcpyAsync(cand_ids_xfer_out_[lane_], cand_ids_.p,
                                           (size_t) T * c.cand_blocks * sizeof(int32_t), xkind, st_));
                CUDA_CHECK(cudaMemcpyAsync(cand_ids_xfer_out_[lane_] + (size_t) kMaxWindow * c.cand_blocks, cand_cnt_.p,
                                           (size_t) T * sizeof(int32_t), xkind, st_));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(cand_xfer_out_[lane_], cand_.p,
                                           (size_t) T * ds_candidate_words(n_blocks_max_) * sizeof(uint32_t),
                                           xkind, st_));
            }
        }
    }
    if (do_prof) {
        CUDA_CHECK(cudaStreamSynchronize(st_));
        op_prof_.xfer = now_ms() - t_x0;
        const auto & pr = op_prof_;
        const double gpu_sum = pr.engram + pr.hc_attn + pr.attn_qkv + pr.attn_idx + pr.attn_sdpa + pr.attn_o +
                               pr.hc_ffn + pr.moe_route + pr.moe_shared + pr.moe_hits + pr.moe_reduce + pr.xfer;
        fprintf(stderr, "op_prof GPU%d(L%02d-%02d) T=%d: gpu=%.2fms [eg=%.2f hcA=%.2f qkv=%.2f idx=%.2f sdpa=%.2f o=%.2f hcF=%.2f rt=%.2f sh=%.2f hits=%.2f red=%.2f xf=%.2f] cpu=%.2fms\n",
                dev_, l0_, l1_ - 1, T, gpu_sum, pr.engram, pr.hc_attn, pr.attn_qkv, pr.attn_idx, pr.attn_sdpa, pr.attn_o,
                pr.hc_ffn, pr.moe_route, pr.moe_shared, pr.moe_hits, pr.moe_reduce, pr.xfer, pr.moe_cpu);
    }
}

void DsEngine::service_cpu(uint32_t seq, int T) {
    const DsConfig & c = model_.ds;
    const int E = c.n_embd;
    for (int il = l0_; il < l1_; ++il) {
        MoeMsg * m = msg(il);
        const double t0 = now_ms();
        // the mailbox wait with a watchdog: a GPU that never posts (a fault, a stream waiting on an event never recorded)
        // used to spin here forever; after 20 s the state is reported, after 60 s the forward fails
        for (uint64_t spins = 0; __atomic_load_n(&m->seq_req, __ATOMIC_ACQUIRE) != seq; ++spins) {
            __builtin_ia32_pause();
            if ((spins & 0xfffff) == 0 && now_ms() - t0 > 20000) {
                const cudaError_t q = cudaStreamQuery(st_), last = cudaGetLastError();
                fprintf(stderr, "bnk: layers %d-%d: layer %d's CPU mailbox has not been posted for %.0f s (seq %u, mailbox %u; stream %s, last error %s)\n",
                        l0_, l1_ - 1, il, (now_ms() - t0) / 1000, seq, (unsigned) __atomic_load_n(&m->seq_req, __ATOMIC_ACQUIRE),
                        cudaGetErrorString(q), cudaGetErrorString(last));
                if (now_ms() - t0 > 60000) throw std::runtime_error("the GPU forward stalled: layer " + std::to_string(il) + "'s mailbox never arrived");
            }
        }
        const double t1 = now_ms();
        const int n = m->n_miss;
        {
            std::lock_guard<std::mutex> lk(head_->stats_mu_);
            head_->times.wait_ms += t1 - t0;
            head_->times.misses += n;
            head_->times.routed += (int64_t) T * c.n_used;
            head_->layer_misses[il] += n;
            head_->layer_routed[il] += (int64_t) T * c.n_used;
        }
        if (n > 0) {
            // Collect idle peer GPUs for 3-GPU Peer-Assisted Decode Miss Co-Execution on heavy miss layers.
            static const bool peer_cfg = env_int("BNK_DS_PEER_MISS", 0) != 0;
            static const double peer_exp_ms_cfg = env_double("BNK_DS_PEER_EXP_MS", 1.55);
            DsEngine * peers[8];
            int n_peers = 0;
            if (peer_cfg && head_->peer_miss_on_ && store_->dev_base() && n >= 6) {
                for (DsEngine * s = head_; s && n_peers < 8; s = s->next_.get())
                    if (s != this && s->peer_.ready) peers[n_peers++] = s;
            }
            bool used_peers = false;
            if (n_peers > 0) {
                // Group missed tasks by unique expert and run dynamic CPU-vs-PCIe cost model (<0.5 us).
                struct Grp { int e, cnt; int idx[kMaxWindow]; };
                Grp grps[kMaxRouted];
                int ng = 0;
                for (int i = 0; i < n; ++i) {
                    const int ex = m->miss_e[i];
                    if (!store_->blob(il, ex))
                        throw std::runtime_error("layer " + std::to_string(il) + ": expert " + std::to_string(ex) +
                                                 " has no host copy but was not found in the cache");
                    int g = -1;
                    for (int j = 0; j < ng; ++j) if (grps[j].e == ex) { g = j; break; }
                    if (g < 0) { g = ng++; grps[g].e = ex; grps[g].cnt = 0; }
                    if (grps[g].cnt < kMaxWindow) grps[g].idx[grps[g].cnt++] = i;
                }
                // Calibrated Zen 2 MXFP4 CPU cost: 0.175 + 0.042 * tokens ms/expert (scales with blob size).
                const double bscale = (double) store_->blob_bytes(il) / (18.8e6);
                auto t_cpu_g = [&](int cnt) { return bscale * (0.175 + 0.042 * cnt); };
                const double t_peer_e = bscale * peer_exp_ms_cfg;
                double cpu_tot = 0.0;
                for (int j = 0; j < ng; ++j) cpu_tot += t_cpu_g(grps[j].cnt);
                if (cpu_tot > t_peer_e + 0.12) {
                    // Sort unique experts by token count descending (highest CPU cost / O(1) PCIe cost first).
                    int ord[kMaxRouted];
                    for (int j = 0; j < ng; ++j) ord[j] = j;
                    std::sort(ord, ord + ng, [&](int a, int b) { return grps[a].cnt > grps[b].cnt; });
                    int peer_asgn[kMaxRouted];
                    for (int j = 0; j < ng; ++j) peer_asgn[j] = -1;
                    int p_cnt[8] = {};
                    double rem_cpu = cpu_tot, max_p = 0.0;
                    for (int oi = 0; oi < ng; ++oi) {
                        const int gi = ord[oi];
                        // Pick peer with fewest assigned experts
                        int bp = -1;
                        for (int p = 0; p < n_peers; ++p)
                            if (p_cnt[p] < kPeerMaxExp && (bp < 0 || p_cnt[p] < p_cnt[bp])) bp = p;
                        if (bp < 0) break;
                        const double cur_t = std::max(rem_cpu, max_p);
                        const double new_p = std::max(max_p, 0.05 + (p_cnt[bp] + 1) * t_peer_e);
                        const double new_c = rem_cpu - t_cpu_g(grps[gi].cnt);
                        if (std::max(new_c, new_p) + 0.05 < cur_t) {
                            peer_asgn[gi] = bp;
                            p_cnt[bp]++;
                            max_p = new_p;
                            rem_cpu = new_c;
                        } else {
                            break;
                        }
                    }
                    int active_peers = 0;
                    for (int p = 0; p < n_peers; ++p) if (p_cnt[p] > 0) ++active_peers;
                    if (active_peers > 0) {
                        used_peers = true;
                        const MoeLayerDesc hd = host_desc(il);
                        const int slot0 = HostShare{}.slot0;
                        // Launch assigned peer GPUs asynchronously over their independent PCIe 3.0 x16 links!
                        for (int p = 0; p < n_peers; ++p) {
                            if (p_cnt[p] == 0) continue;
                            HitList hl{};
                            hl.n = p_cnt[p];
                            for (int i = 0; i < T * hl.n; ++i) hl.pair_ent[i] = -1;
                            int ent = 0;
                            for (int j = 0; j < ng; ++j) {
                                if (peer_asgn[j] != p) continue;
                                const int ex = grps[j].e;
                                const int bi = store_->blob_index(il, ex);
                                hl.e[ent].expert = ex;
                                hl.e[ent].slot = slot0 + bi;
                                hl.e[ent].mask = 0;
                                for (int t = 0; t < kMaxWindow; ++t) hl.e[ent].w[t] = 0.f;
                                for (int q = 0; q < grps[j].cnt; ++q) {
                                    const int ti = grps[j].idx[q];
                                    const int tok = m->miss_t[ti];
                                    hl.e[ent].mask |= (1u << tok);
                                    hl.e[ent].w[tok] += m->miss_w[ti];
                                    hl.pair_ent[tok * hl.n + ent] = ent;
                                }
                                ++ent;
                            }
                            peers[p]->peer_miss_launch(il, T, m->x(), hl, hd);
                        }
                        // Concurrently run remaining missed experts on the 24-core CPU pool!
                        tasks_.clear();
                        for (int j = 0; j < ng; ++j) {
                            if (peer_asgn[j] >= 0) continue;
                            for (int q = 0; q < grps[j].cnt; ++q) {
                                const int ti = grps[j].idx[q];
                                tasks_.push_back({m->miss_t[ti], 0, m->miss_e[ti], m->miss_w[ti]});
                            }
                        }
                        float * out_m = m->out(E);
                        if (!tasks_.empty()) cpu_->run(il, T, m->x(), tasks_, out_m);
                        else memset(out_m, 0, (size_t) T * E * sizeof(float));
                        // Join peer GPUs and accumulate their partial sums into m->out(E).
                        const size_t n_el = (size_t) T * E;
                        for (int p = 0; p < n_peers; ++p) {
                            if (p_cnt[p] == 0) continue;
                            peers[p]->peer_miss_join();
                            const float * po = peers[p]->peer_.h_out;
                            for (size_t k = 0; k < n_el; ++k) out_m[k] += po[k];
                        }
                    }
                }
            }
            if (!used_peers) {
                tasks_.clear();
                for (int i = 0; i < n; ++i) {
                    if (!store_->blob(il, m->miss_e[i]))
                        throw std::runtime_error("layer " + std::to_string(il) + ": expert " + std::to_string(m->miss_e[i]) +
                                                 " has no host copy but was not found in the cache");
                    tasks_.push_back({m->miss_t[i], 0, m->miss_e[i], m->miss_w[i]});
                }
                cpu_->run(il, T, m->x(), tasks_, m->out(E), m->x_fmt);
            }
            __atomic_thread_fence(__ATOMIC_RELEASE);
            m->seq_done = seq;
            std::lock_guard<std::mutex> lk(head_->stats_mu_);
            head_->times.cpu_experts_ms += now_ms() - t1;
        }
    }
}

void DsEngine::forward(const int32_t * tokens, int T, bool commit_all) {
    forward_batch({BatchWin{current_slot(), tokens, T, commit_all}});
}

void DsEngine::forward_batch(const std::vector<BatchWin> & batch_in) {
    std::vector<BatchWin> batch = batch_in;
    std::sort(batch.begin(), batch.end(), [](const BatchWin & a, const BatchWin & b) { return a.slot < b.slot; });
    if (batch.empty() || batch.size() > (size_t) kMaxSlots) throw std::runtime_error("forward: bad batch");
    const double t0 = now_ms();
    struct PeerGuard { bool & f; PeerGuard(bool & f_) : f(f_) { f = true; } ~PeerGuard() { f = false; } } peer_guard{head_->peer_miss_on_};
    for (DsEngine * s = this; s; s = s->next_.get()) s->fwd_prepare(batch, 0, false);
    // Issue MADV_WILLNEED for ALL stages' Engram layers (L1 + L14) together in one combined NVMe queue burst,
    // gather Stage 0, launch GPU 0 IMMEDIATELY, and run downstream stages' Engram gather + launch on a background
    // thread concurrently with Stage 0's fwd_service() so GPU 0 NEVER stalls at Layer 0's mailbox!
    for (DsEngine * s = this; s; s = s->next_.get()) s->engram_advise();
    engram_gather(false, true);
    fwd_launch(nullptr);
    std::exception_ptr launch_err;
    std::thread launch_th;
    if (next_) {
        cudaEvent_t ev0 = ev_out_;
        launch_th = std::thread([this, ev0, &launch_err]() {
            try {
                cudaEvent_t after = ev0;
                for (DsEngine * s = next_.get(); s; s = s->next_.get()) {
                    s->run_deferred_adapt();
                    if (s->adapt_every_ > 0) {
                        DeviceScope dsp(s->dev_);
                        s->cache_.advance_exchanges(s->st_, *s->store_);
                    }
                    s->engram_gather(false, false);
                    s->fwd_launch(after);
                    after = s->ev_out_;
                }
            } catch (...) {
                launch_err = std::current_exception();
            }
        });
    }
    std::exception_ptr svc0_err;
    try {
        fwd_service();
    } catch (...) {
        svc0_err = std::current_exception();
    }
    if (launch_th.joinable()) launch_th.join();
    if (svc0_err) std::rethrow_exception(svc0_err);
    if (launch_err) std::rethrow_exception(launch_err);
    // Start Stage 0's fwd_end() + full-duplex adapt_exchange() IMMEDIATELY while GPU 1 & GPU 2 run (~35 ms!),
    // then each downstream stage's fwd_end() right after its own fwd_service() so exchanges never stall the pipeline!
    fwd_end();
    for (DsEngine * s = next_.get(); s; s = s->next_.get()) {
        s->fwd_service();
        s->fwd_end();
        // While downstream stage(s) still run, advance Stage 0's finished D2H -> H2D with 0 stall!
        if (s == next_.get() && s->next_ && adapt_every_ > 0) {
            DeviceScope ds0(dev_);
            cache_.advance_exchanges(st_, *store_);
        }
    }
    const double elapsed = now_ms() - t0;
    times.total_ms += elapsed;
    times.calls++;
    DsEngine * last = this;
    while (last->next_) last = last->next_.get();
    if (last->spark_ && batch.size() == 1) last->spark_->observe_verify(last_T, elapsed);
}

void DsEngine::forward_pipe_overlap(const std::function<std::vector<BatchWin>()> & build_first, int first_lane,
                                    const std::vector<BatchWin> & second_in, int second_lane) {
    if (!mtp_overlaps_stage1() || second_in.empty()) {
        auto first = build_first ? build_first() : std::vector<BatchWin>{};
        forward_pipe(first, first_lane, second_in, second_lane);
        return;
    }
    if (first_lane == second_lane) throw std::runtime_error("forward_pipe_overlap: distinct lanes required");
    auto sorted = [](std::vector<BatchWin> b) {
        std::sort(b.begin(), b.end(), [](const BatchWin & x, const BatchWin & y) { return x.slot < y.slot; });
        return b;
    };
    const std::vector<BatchWin> b = sorted(second_in);
    const double t0 = now_ms();
    // 1. Launch Stage 1 (GPU 1) on `second` immediately while GPU 2 (DSpark) is completely idle!
    DsEngine * s1 = next_.get();
    s1->fwd_prepare(b, second_lane, true);
    s1->fwd_launch(nullptr);
    std::exception_ptr s1_err;
    std::thread s1_th([&]() {
        try { s1->fwd_service(); } catch (...) { s1_err = std::current_exception(); }
    });
    // 2. Concurrently with GPU 1 running Stage 1: run deferred DSpark drafting on GPU 2 and assemble `first`.
    std::vector<BatchWin> a;
    try {
        a = sorted(build_first ? build_first() : std::vector<BatchWin>{});
    } catch (...) {
        s1_th.join();
        s1->fwd_end();
        throw;
    }
    for (const auto & w : a)
        for (const auto & v : b)
            if (w.slot == v.slot) {
                s1_th.join();
                s1->fwd_end();
                throw std::runtime_error("forward_pipe_overlap: a slot in both batches");
            }
    // 3. DSpark is done on GPU 2: now launch Stage 0 (GPU 0) on `first` AND Stage 2..N-1 (GPU 2+) on `second`!
    if (!a.empty()) fwd_prepare(a, first_lane, true);
    for (DsEngine * s = s1->next_.get(); s; s = s->next_.get()) s->fwd_prepare(b, second_lane, true);
    if (!a.empty()) fwd_launch(nullptr);
    {
        cudaEvent_t after = s1->ev_out_;
        for (DsEngine * s = s1->next_.get(); s; s = s->next_.get()) {
            s->run_deferred_adapt();
            s->fwd_launch(after);
            after = s->ev_out_;
        }
    }
    s1_th.join();
    if (s1_err) std::rethrow_exception(s1_err);
    s1->fwd_end();   // GPU 1's adapt_exchange runs in parallel with GPU 0 & GPU 2!
    std::exception_ptr tail_err;
    std::thread tail_th([&]() {
        try {
            for (DsEngine * s = s1->next_.get(); s; s = s->next_.get()) s->fwd_service();
        } catch (...) {
            tail_err = std::current_exception();
        }
    });
    std::exception_ptr s0_err;
    try {
        if (!a.empty()) fwd_service();
    } catch (...) {
        s0_err = std::current_exception();
    }
    tail_th.join();
    if (s0_err) std::rethrow_exception(s0_err);
    if (tail_err) std::rethrow_exception(tail_err);
    if (!a.empty()) fwd_end();
    for (DsEngine * s = s1->next_.get(); s; s = s->next_.get()) s->fwd_end();
    times.total_ms += now_ms() - t0;
    times.calls++;
}

void DsEngine::forward_pipe(const std::vector<BatchWin> & first_in, int first_lane, const std::vector<BatchWin> & second_in,
                            int second_lane) {
    if (stages() < 2) throw std::runtime_error("forward_pipe: needs a pipeline of at least two GPUs");
    if (!first_in.empty() && !second_in.empty() && first_lane == second_lane)
        throw std::runtime_error("forward_pipe: the two batches need different lanes");
    auto sorted = [](std::vector<BatchWin> b) {
        std::sort(b.begin(), b.end(), [](const BatchWin & x, const BatchWin & y) { return x.slot < y.slot; });
        return b;
    };
    const std::vector<BatchWin> a = sorted(first_in), b = sorted(second_in);
    for (const auto & w : a)
        for (const auto & v : b)
            if (w.slot == v.slot) throw std::runtime_error("forward_pipe: a slot in both batches");
    const double t0 = now_ms();
    if (!a.empty()) fwd_prepare(a, first_lane);
    if (!b.empty()) for (DsEngine * s = next_.get(); s; s = s->next_.get()) s->fwd_prepare(b, second_lane);
    if (!a.empty()) fwd_launch(nullptr);
    if (!b.empty()) {
        cudaEvent_t after = nullptr;
        for (DsEngine * s = next_.get(); s; s = s->next_.get()) {
            s->run_deferred_adapt();
            s->fwd_launch(after);
            after = s->ev_out_;
        }
    }
    // stage 0 and stages 1..N-1 service their CPU experts concurrently (the pool takes one caller at a time)
    std::exception_ptr err;
    std::thread th;
    if (!b.empty())
        th = std::thread([&]() {
            try {
                for (DsEngine * s = next_.get(); s; s = s->next_.get()) s->fwd_service();
            } catch (...) {
                err = std::current_exception();
            }
        });
    if (!a.empty()) fwd_service();
    if (th.joinable()) th.join();
    if (err) std::rethrow_exception(err);
    if (!a.empty()) fwd_end();
    if (!b.empty()) for (DsEngine * s = next_.get(); s; s = s->next_.get()) s->fwd_end();
    times.total_ms += now_ms() - t0;
    times.calls++;
}

void DsEngine::fwd_prepare(const std::vector<BatchWin> & batch, int lane, bool do_engram) {
    if (cache_.is_lent())
        throw std::runtime_error("forward: GPU " + std::to_string(dev_) + " expert cache pages are currently lent to prompt helper");
    DeviceScope ds(dev_);
    join_commit_here();
    if (lane < 0 || lane >= kLanes || (lane > 0 && first() && last_))
        throw std::runtime_error("forward: no lane " + std::to_string(lane));
    lane_ = lane;
    h_par_ = h_par_base_ + (size_t) lane * kMaxSlots;
    d_par_ = d_par_base_ + (size_t) lane * kMaxSlots;
    Seq * keep = cur_;
    int R = 0;
    for (const auto & b : batch) {
        if (b.T < 1) throw std::runtime_error("forward: bad window");
        R += b.T;
    }
    if (R > kMaxWindow) throw std::runtime_error("forward: more than kMaxWindow rows");
    fwd_t0_ = now_ms();
    wins_.clear();
    ++seq_;
    bool any_ablit = false;
    std::vector<int> key{(int) batch.size()};
    int max_cells = 0;
    for (const auto & b : batch) {
        Seq * q = seqs_.at(b.slot).get();
        if (!spec_ && q->pending_T) throw std::runtime_error("forward: the previous verify window was not committed");
        for (const Win & w : wins_)
            if (w.q == q) throw std::runtime_error("forward: a slot twice in one batch");
        if (q->ablit_alpha != 0.f) {
            if (!ablit_info_.loaded) throw std::runtime_error("abliteration vector is not loaded");
            any_ablit = true;
        }
        use(q);
        if (!q->used) { q->used = true; reset_here(); }
        if (pos() + b.T > opt_.max_ctx) { use(keep); throw std::runtime_error("context full"); }
        ensure_ctx_here(pos() + b.T + kMaxWindow);
        max_cells = std::max(max_cells, q->ctx_mapped);
        const int r0 = wins_.empty() ? 0 : wins_.back().r0 + wins_.back().T;
        wins_.push_back(Win{q, r0, b.T, pos(), b.commit_all});
        q->history.insert(q->history.end(), b.tokens, b.tokens + b.T);
        if (spec_) {
            q->spec_r0 = r0;
            q->spec_lane = lane;
        } else {
            q->last_r0 = r0;
            q->last_lane = lane;
            q->last_wi = (int) wins_.size() - 1;
        }
        for (int j = 0; j < b.T; ++j) {
            // (image cells go through the prompt path only: as a token here, a placeholder id would index the embeddings
            // out of bounds)
            if (is_image_id(b.tokens[j])) throw std::runtime_error("forward: an image cell in a decode window");
            h_tok_[r0 + j] = b.tokens[j];
            h_ablit_scales_[r0 + j] = q->ablit_alpha;
        }
        h_par_[wins_.size() - 1] = WinParams{wins_.back().pos0, b.T, seq_, 0};
        key.insert(key.end(), {b.slot, b.T, b.commit_all ? 1 : 0});
    }
    key.push_back(lane);
    key.push_back(max_cells);
    key.push_back(any_ablit ? 1 : 0);
    if (spec_) key.push_back(1);
    fwd_any_ablit_ = any_ablit;
    lane_wins_[lane] = wins_;
    use(keep);
    last_T = R;
    ctx_grid_ = max_cells;
    if (do_engram) engram_gather(true);
    fwd_graph_ = opt_.use_graphs && !head_->dump_all;
    fwd_exec_ = nullptr;
    if (fwd_graph_) {
        FwdGraph & fg = fwd_graphs_[key];
        if (!fg.exec) {
            bool evicted = false;
            auto ensure_idle_for_evict = [&]() {
                if (!evicted) {
                    CUDA_CHECK(cudaStreamSynchronize(st_));
                    evicted = true;
                }
            };
            while ((int) fwd_graphs_.size() > kMaxFwdGraphs ||
                   (graph_hold_bytes_ > 0 && graph_bytes_ + kGraphBytesEst > graph_hold_bytes_ && fwd_graphs_.size() > 1)) {
                ensure_idle_for_evict();
                if (!evict_lru_graph_here()) break;
            }
            if (evicted) cudaDeviceGraphMemTrim(dev_);
            size_t f0 = 0, f1 = 0, tot = 0;
            cudaMemGetInfo(&f0, &tot);
            // Never let captured CUDA graphs eat into the unmapped compressed-KV holdback
            const size_t min_free = budget_.reserve() + ctx_unmapped_bytes_here() + kGraphBytesEst;
            while (f0 < min_free && fwd_graphs_.size() > 1) {
                ensure_idle_for_evict();
                if (!evict_lru_graph_here()) break;
                cudaDeviceGraphMemTrim(dev_);
                cudaMemGetInfo(&f0, &tot);
            }
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            enqueue_forward(R);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&fg.exec, g, 0));
            cudaGraphDestroy(g);
            cudaMemGetInfo(&f1, &tot);
            fg.bytes = f0 > f1 ? f0 - f1 : 0;
            fg.has_ablit = any_ablit;
            graph_bytes_ += fg.bytes;
            ++graph_captures_;
        }
        fg.used = ++fwd_graph_age_;
        fwd_exec_ = fg.exec;
    }
}

void DsEngine::fwd_launch(cudaEvent_t after) {
    cache_.wait_exchanges(st_);   // the exchange's copies settle before the forward (docs/DEEPSEEK.md)
    DeviceScope ds(dev_);
    if (after) CUDA_CHECK(cudaStreamWaitEvent(st_, after, 0));
    CUDA_CHECK(cudaEventRecord(ev_t0_, st_));
    if (fwd_graph_) CUDA_CHECK(cudaGraphLaunch(fwd_exec_, st_));
    else enqueue_forward(last_T);
    CUDA_CHECK(cudaEventRecord(ev_out_, st_));
    CUDA_CHECK(cudaEventRecord(ev_t1_, st_));
}

void DsEngine::fwd_service() {
    if (!fwd_graph_) return;
    DeviceScope ds(dev_);
    service_cpu(seq_, last_T);
}

void DsEngine::fwd_end() {
    DeviceScope ds(dev_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    sync_debug("after the forward", dev_, 1);   // (a device sync is only safe once every stage has been serviced)
    float ms = 0.f;
    if (cudaEventElapsedTime(&ms, ev_t0_, ev_t1_) == cudaSuccess) {
        gpu_ms_ += ms;
        gpu_forwards_++;
    } else {
        cudaGetLastError();
    }
    if (spec_) {
        for (const Win & w : wins_) w.q->spec_T = w.T;
        return;
    }
    static const bool fold_feed = env_int("BNK_DS_SPARK_FOLD_FEED", 1) != 0;
    if (last_ && spark_ && fold_feed && !head_->dump_all && !spark_->dumping()) {
        for (const Win & w : wins_) {
            int sl_idx = -1;
            for (size_t si = 0; si < seqs_.size(); ++si)
                if (seqs_[si].get() == w.q) { sl_idx = (int) si; break; }
            if (sl_idx >= 0) spark_->mark_prefed(sl_idx, w.pos0, w.T);
        }
    }
    for (const Win & w : wins_) w.q->pending_T = w.commit ? 0 : w.T;
    // the adaptive exchange, between forwards (the CPU pool and the prompt path are idle here)
    // the adaptive exchange, between forwards (the CPU pool and the prompt path are idle here); counted in window rows,
    // so a drafted forward of several tokens adapts the cache as fast per token as plain decoding
    if (adapt_every_ > 0 && !pull_P_ && (fwd_count_ += last_T) >= adapt_every_) {
        fwd_count_ = 0;
        if (last_ && spark_ && prev_) {
            // Defer the last stage's adapt_exchange until the next forward starts (while GPU 0 & GPU 1 run for
            // ~28 ms) so its 72 MiB background DMA never collides with DSpark on the same GPU!
            adapt_deferred_ = true;
        } else {
            sync_debug("before adapt_exchange", dev_, 2);
            cache_.adapt_exchange(counts_.p, st_, adapt_swaps_, *store_);
            sync_debug("after adapt_exchange", dev_, 2);
        }
    }
    if (pull_P_) {
        uint32_t v[3];
        CUDA_CHECK(cudaMemcpy(v, pull_stats_.p, sizeof(v), cudaMemcpyDeviceToHost));
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        head_->times.pulled += v[0] - pull_stats_seen_[0];
        head_->times.pull_used += v[1] - pull_stats_seen_[1];
        head_->times.pull_late += v[2] - pull_stats_seen_[2];
        for (int i = 0; i < 3; ++i) pull_stats_seen_[i] = v[i];
    }
}

void DsEngine::run_deferred_adapt() {
    if (!adapt_deferred_ || cache_.is_lent() || adapt_every_ <= 0 || pull_P_) return;
    adapt_deferred_ = false;
    DeviceScope ds(dev_);
    sync_debug("before deferred adapt_exchange", dev_, 2);
    cache_.adapt_exchange(counts_.p, st_, adapt_swaps_, *store_);
    sync_debug("after deferred adapt_exchange", dev_, 2);
}

// ------------------------------------------------------------------------------------------------ the PCIe lane
void DsEngine::pull_init() {
    DeviceScope ds(dev_);
    const DsConfig & c = model_.ds;
    const int NE = c.n_expert;
    // off by default: measured 17.6 tok/s against 19-20 with it off (docs/DEEPSEEK-NEXT.md: the plan kernel's host
    // mailbox traffic and the pull's reads share the link); BNK_DS_PULL=1 or 2 turns it on
    pull_P_ = env_int("BNK_DS_PULL", 0);
    if (pull_P_ <= 0 || l1_ - l0_ < 2) { pull_P_ = 0; return; }
    if (pull_P_ > 8) pull_P_ = 8;
    if (pull_P_ > 0 && adapt_every_ > 0) {   // the lane's host pointer table would go stale
        if (opt_.verbose) fprintf(stderr, "bnk: the PCIe lane is on: the adaptive exchange is off\n");
        for (DsEngine * st = head_; st; st = st->next_.get()) st->adapt_every_ = 0;
    }
    if (!store_->pinned()) {
        if (opt_.verbose) fprintf(stderr, "bnk: GPU %d: PCIe lane off (the experts' host memory is not page-locked)\n", dev_);
        pull_P_ = 0;
        return;
    }
    for (int il = l0_; il < l1_; ++il)
        if (cache_.n_cold_groups(il)) { pull_P_ = 0; return; }   // (the staging slots take the cold bands' numbers)
    std::vector<uint64_t> ptrs((size_t) c.n_layer * NE, 0);
    size_t slots = 0, max_blob = 0;
    for (int il = l0_; il < l1_; ++il) {
        if (store_->blob_bytes(il) % 16 || cache_.slots(il) + pull_P_ > NE) { pull_P_ = 0; return; }
        slots += (size_t) pull_P_ * cache_.desc(il).blob;
        max_blob = std::max(max_blob, store_->blob_bytes(il));
        for (int e = 0; e < NE; ++e) {
            const uint8_t * b = store_->blob(il, e);
            if (!b) continue;
            void * dp = nullptr;
            if (cudaHostGetDevicePointer(&dp, (void *) b, 0) != cudaSuccess) {
                cudaGetLastError();
                if (opt_.verbose) fprintf(stderr, "bnk: GPU %d: PCIe lane off (the experts' host memory is not mapped)\n", dev_);
                pull_P_ = 0;
                return;
            }
            ptrs[(size_t) il * NE + e] = (uint64_t) dp;
        }
    }
    pull_blob_ptr_.alloc(ptrs.size());
    CUDA_CHECK(cudaMemcpy(pull_blob_ptr_.p, ptrs.data(), ptrs.size() * 8, cudaMemcpyHostToDevice));
    pull_raw_.alloc(max_blob * pull_P_);
    std::vector<uint8_t *> dst((size_t) (l1_ - l0_) * pull_P_);
    for (int il = l0_; il < l1_; ++il) {
        cache_.reserve_spare(il, pull_P_);
        const MoeLayerDesc d = cache_.desc(il);
        for (int p = 0; p < pull_P_; ++p) dst[(size_t) (il - l0_) * pull_P_ + p] = (uint8_t *) d.base + (size_t) cache_.spare_slot(il, p) * d.blob;
    }
    pull_dst_.alloc(dst.size());
    CUDA_CHECK(cudaMemcpy(pull_dst_.p, dst.data(), dst.size() * sizeof(uint8_t *), cudaMemcpyHostToDevice));
    pull_picks_.alloc((size_t) c.n_layer * pull_P_);
    pull_staged_.alloc((size_t) c.n_layer * pull_P_);
    CUDA_CHECK(cudaMemset(pull_picks_.p, 0xff, (size_t) c.n_layer * pull_P_ * 4));
    CUDA_CHECK(cudaMemset(pull_staged_.p, 0xff, (size_t) c.n_layer * pull_P_ * 4));
    pull_logits_.alloc((size_t) kMaxWindow * NE);
    pull_ids_.alloc((size_t) kMaxWindow * c.n_used);
    pull_w_.alloc((size_t) kMaxWindow * c.n_used);
    pull_stats_.alloc(3);
    CUDA_CHECK(cudaMemset(pull_stats_.p, 0, 12));
    pull_state_.alloc(c.n_layer);
    CUDA_CHECK(cudaMemset(pull_state_.p, 0, (size_t) c.n_layer * 4));
    pull_wait_ = env_int("BNK_DS_PULL_WAIT", 0) != 0;
    {   // BNK_DS_PULL_PRIO=1: the pull stream at the lowest priority (its blocks run only beside the forward's kernels;
        // measured late for the window), 0 (default): the forward's own priority
        int prio_lo = 0, prio_hi = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
        CUDA_CHECK(cudaStreamCreateWithPriority(&st_pull_, cudaStreamNonBlocking, env_int("BNK_DS_PULL_PRIO", 0) ? prio_lo : prio_hi));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_pull_fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_pull_join_, cudaEventDisableTiming));
    if (opt_.verbose)
        fprintf(stderr, "bnk: GPU %d: PCIe lane: %d expert%s a layer predicted a layer ahead, %.0f MiB of spare slots\n", dev_,
                pull_P_, pull_P_ > 1 ? "s" : "", (slots + max_blob * pull_P_) / 1048576.0);
}

void DsEngine::pull_predict(int il, int T) {
    const DsConfig & c = model_.ds;
    const DsLayer & L1 = model_.layers[il + 1];
    const int E = c.n_embd, k = c.n_used, NE = c.n_expert;
    const MoeLayerDesc d1 = cache_.desc(il + 1);
    // layer il + 1's routing of this layer's FFN input
    gemv(L1.router, nullptr, xn_, E, T, pull_logits_, NE, false, st_);
    ds_route(pull_logits_, F(L1.probs_b), T, NE, k, c.route_scale, c.route_norm, pull_ids_, pull_w_, st_);
    int32_t * picks = pull_picks_.p + (size_t) (il + 1) * pull_P_;
    ds_pull_pick(pull_ids_, pull_w_, T, k, d1.slot_of, picks, pull_P_, st_, pull_state_.p + il + 1);
    pull_pending_ = il;
}

void DsEngine::pull_launch(int il) {
    if (pull_pending_ != il) return;
    pull_pending_ = -1;
    const DsConfig & c = model_.ds;
    const int E = c.n_embd, NE = c.n_expert;
    const MoeLayerDesc d1 = cache_.desc(il + 1);
    int32_t * picks = pull_picks_.p + (size_t) (il + 1) * pull_P_;
    // the pull on the side stream: the blobs over PCIe, repacked into the slots, the slot table patched
    CUDA_CHECK(cudaEventRecord(ev_pull_fork_, st_));
    CUDA_CHECK(cudaStreamWaitEvent(st_pull_, ev_pull_fork_, 0));
    const size_t bb = store_->blob_bytes(il + 1);
    ds_pull_copy(picks, pull_P_, pull_blob_ptr_.p + (size_t) (il + 1) * NE, bb, pull_raw_.p, st_pull_);
    moe_repack_blobs(pull_raw_.p, bb, pull_dst_.p + (size_t) (il + 1 - l0_) * pull_P_, pull_P_, c.n_ff, E, d1.gate_type,
                     ggml_row_size((ggml_type) d1.gate_type, E), d1.down_type, ggml_row_size((ggml_type) d1.down_type, c.n_ff), st_pull_);
    ds_pull_commit(picks, pull_P_, const_cast<int32_t *>(d1.slot_of), cache_.spare_slot(il + 1, 0),
                   pull_staged_.p + (size_t) (il + 1) * pull_P_, st_pull_, pull_state_.p + il + 1);
    CUDA_CHECK(cudaEventRecord(ev_pull_join_, st_pull_));
}

// ------------------------------------------------------------------------------------------------ lookahead
void DsEngine::swap_shadow(Seq & q) {
    const DsConfig & c = model_.ds;
    for (int il = l0_; il < l1_; ++il) {
        std::swap(q.ring[il].p, q.ring_shadow[il].p);
        if (c.is_kv_src(il) && c.ratio[il] > 1) {
            std::swap(q.st_kv[il].p, q.st_kv_shadow[il].p);
            std::swap(q.st_sc[il].p, q.st_sc_shadow[il].p);
        }
    }
}

void DsEngine::spec_begin(Seq * q, const std::vector<int32_t> & tokens, int lane, cudaEvent_t after) {
    DeviceScope ds(dev_);
    join_commit_here();
    const DsConfig & c = model_.ds;
    if (q != cur_) throw std::runtime_error("lookahead: the speculative window must be the current slot's");
    // Copy ring (~1.95 MiB = 1.9 us HBM) and open compressor state (4 KB) into shadows, then commit pending_T into shadow.
    for (int il = l0_; il < l1_; ++il) {
        CUDA_CHECK(cudaMemcpyAsync(q->ring_shadow[il].p, q->ring[il].p, q->ring[il].n * sizeof(half), cudaMemcpyDeviceToDevice, st_));
        if (c.is_kv_src(il) && c.ratio[il] > 1) {
            CUDA_CHECK(cudaMemcpyAsync(q->st_kv_shadow[il].p, q->st_kv[il].p, q->st_kv[il].n * sizeof(float), cudaMemcpyDeviceToDevice, st_));
            CUDA_CHECK(cudaMemcpyAsync(q->st_sc_shadow[il].p, q->st_sc[il].p, q->st_sc[il].n * sizeof(float), cudaMemcpyDeviceToDevice, st_));
        }
    }
    if (q->pending_T > 0) enqueue_commit(q->pending_T, true);
    spec_ = true;
    swap_shadow(*q);
    try {
        const BatchWin w{current_slot(), tokens.data(), (int) tokens.size(), false};
        fwd_prepare({w}, lane, false);
        engram_gather(true, false);   // lightweight I/O threads: never contend on CpuExpertPool with la_svc_!
        fwd_launch(after);
    } catch (...) {
        swap_shadow(*q);
        spec_ = false;
        throw;
    }
    swap_shadow(*q);
}

void DsEngine::forward_lookahead(const BatchWin & win, int lane, const std::function<int(std::vector<int32_t> &)> & chain,
                                 bool stage0_done) {
    if (!lookahead_ok()) throw std::runtime_error("lookahead: needs a multi-stage pipeline with shadows");
    Seq * q = seqs_.at(win.slot).get();
    if (q != cur_) select(win.slot);
    if (q->spec_T) throw std::runtime_error("lookahead: a speculative window is still pending");
    const double t0 = now_ms();
    const int skip = stage0_done ? std::max(1, la_done_stages_) : 0;
    static const bool allow_2stage = env_int("BNK_DS_LA_2STAGE", 0) != 0;
    const bool can_2stage = allow_2stage && next_ && next_->next_ && !next_->seqs_[0]->ring_shadow.empty();
    DsEngine * s1 = next_.get();
    DsEngine * s2 = s1 ? s1->next_.get() : nullptr;
    const std::vector<BatchWin> batch{win};
    {
        int idx = 0;
        for (DsEngine * s = this; s; s = s->next_.get(), ++idx)
            if (idx >= skip) s->fwd_prepare(batch, lane, false);
    }
    {
        int idx = 0;
        for (DsEngine * s = this; s; s = s->next_.get(), ++idx)
            if (idx >= skip) s->engram_advise();
    }
    if (skip == 0) {
        engram_gather(false, true);
        fwd_launch(nullptr);
    }
    std::vector<int32_t> spec;
    int nspec = 0;
    std::mutex mu;
    std::condition_variable cv;
    bool chained = false;
    if (!la_svc_) la_svc_ = std::make_unique<Worker>();
    if (!la_worker_) la_worker_ = std::make_unique<Worker>();
    const bool main_finishes_s1 = can_2stage && skip <= 1;
    DsEngine * svc_from = main_finishes_s1 ? s2 : (skip >= 2 ? s2 : s1);
    std::atomic<bool> s1_launched{true};
    if (main_finishes_s1) {
        cudaEvent_t after = (skip == 0) ? ev_out_ : nullptr;
        for (DsEngine * s = s1; s; s = s->next_.get()) {
            s->run_deferred_adapt();
            s->engram_gather(false, false);
            s->fwd_launch(after);
            after = s->ev_out_;
        }
        if (svc_from)
            la_svc_->post([svc_from]() {
                for (DsEngine * s = svc_from; s; s = s->next_.get()) s->fwd_service();
            });
    } else if (svc_from) {
        s1_launched.store(false, std::memory_order_relaxed);
        cudaEvent_t after0 = (skip == 0) ? ev_out_ : nullptr;
        la_svc_->post([svc_from, after0, &s1_launched]() {
            cudaEvent_t after = after0;
            for (DsEngine * s = svc_from; s; s = s->next_.get()) {
                s->run_deferred_adapt();
                s->engram_gather(false, false);
                s->fwd_launch(after);
                after = s->ev_out_;
            }
            s1_launched.store(true, std::memory_order_release);
            for (DsEngine * s = svc_from; s; s = s->next_.get()) s->fwd_service();
        });
    }
    la_worker_->post([&]() {
        try { nspec = chain(spec); } catch (...) { nspec = 0; }
        {
            std::lock_guard<std::mutex> lk(mu);
            chained = true;
        }
        cv.notify_all();
    });
    spec_stages_ = 0;
    std::exception_ptr err;
    try {
        if (skip == 0) {
            fwd_service();
            fwd_end();
        }
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return chained; });
        }
        if (nspec >= 2 && nspec <= kMaxWindow && pos() + nspec + kMaxWindow <= opt_.max_ctx) {
            while (!s1_launched.load(std::memory_order_acquire)) __builtin_ia32_pause();
            spec.resize(nspec);
            spec_begin(q, spec, 1 - lane, nullptr);
            if (!spec_worker_) spec_worker_ = std::make_unique<Worker>();
            spec_inflight_ = true;
            spec_stages_ = 1;
            spec_worker_->post([this]() {
                fwd_service();
                fwd_end();
                spec_ = false;
            });
        }
        if (main_finishes_s1) {
            s1->fwd_service();
            s1->fwd_end();
            if (spec_stages_ == 1) {
                s1->spec_begin(s1->cur_, spec, 1 - lane, ev_out_);
                if (!s1->spec_worker_) s1->spec_worker_ = std::make_unique<Worker>();
                s1->spec_inflight_ = true;
                spec_stages_ = 2;
                s1->spec_worker_->post([s1]() {
                    s1->fwd_service();
                    s1->fwd_end();
                    s1->spec_ = false;
                });
            }
        }
    } catch (...) {
        err = std::current_exception();
    }
    la_worker_->wait();
    if (svc_from) la_svc_->wait();
    if (err) {
        spec_join();
        std::rethrow_exception(err);
    }
    for (DsEngine * s = svc_from; s; s = s->next_.get()) s->fwd_end();
    const double elapsed = now_ms() - t0;
    times.total_ms += elapsed;
    times.calls++;
    DsEngine * last = this;
    while (last->next_) last = last->next_.get();
    if (last->spark_ && !stage0_done) last->spark_->observe_verify(win.T, elapsed);
}

void DsEngine::spec_join() {
    for (DsEngine * s = this; s && !s->last_; s = s->next_.get()) {
        if (!s->spec_inflight_) continue;
        s->spec_worker_->wait();
        s->spec_inflight_ = false;
    }
}

void DsEngine::spec_confirm() {
    spec_join();
    if (spec_stages_ <= 0 || !cur_->spec_T) throw std::runtime_error("lookahead: nothing to confirm");
    const int n_spec = spec_stages_;
    int idx = 0;
    for (DsEngine * s = this; s; s = s->next_.get(), ++idx) {
        if (idx < n_spec) {
            Seq * q = s->cur_;
            DeviceScope ds(s->dev_);
            s->join_commit_here();
            const DsConfig & c = s->model_.ds;
            for (int il = s->l0_; il < s->l1_; ++il) {
                CUDA_CHECK(cudaMemcpyAsync(q->ring[il].p, q->ring_shadow[il].p, q->ring[il].n * sizeof(half), cudaMemcpyDeviceToDevice, s->st_));
                if (c.is_kv_src(il) && c.ratio[il] > 1) {
                    CUDA_CHECK(cudaMemcpyAsync(q->st_kv[il].p, q->st_kv_shadow[il].p, q->st_kv[il].n * sizeof(float), cudaMemcpyDeviceToDevice, s->st_));
                    CUDA_CHECK(cudaMemcpyAsync(q->st_sc[il].p, q->st_sc_shadow[il].p, q->st_sc[il].n * sizeof(float), cudaMemcpyDeviceToDevice, s->st_));
                }
            }
            q->pending_T = q->spec_T;
            q->last_r0 = q->spec_r0;
            q->last_lane = q->spec_lane;
            q->last_wi = 0;
            q->spec_T = 0;
            q->spec_lane = -1;
        } else if (s->cur_->pending_T > 0) {
            s->commit_here(s->cur_->pending_T);
        }
    }
    la_done_stages_ = n_spec;
    spec_stages_ = 0;
}

void DsEngine::spec_discard() {
    spec_join();
    for (DsEngine * s = this; s && !s->last_; s = s->next_.get()) {
        Seq * q = s->cur_;
        if (!q->spec_T) continue;
        DeviceScope ds(s->dev_);
        CUDA_CHECK(cudaStreamSynchronize(s->st_));
        q->history.resize(q->history.size() - q->spec_T);
        q->spec_T = 0;
        q->spec_lane = -1;
    }
    spec_stages_ = 0;
    la_done_stages_ = 0;
}

void DsEngine::spec_abort() {
    spec_join();
    spec_discard();
    for (DsEngine * s = this; s && !s->last_; s = s->next_.get()) {
        Seq * q = s->cur_;
        if (!q->pending_T) continue;
        DeviceScope ds(s->dev_);
        s->join_commit_here();
        CUDA_CHECK(cudaStreamSynchronize(s->st_));
        q->history.resize(q->history.size() - q->pending_T);
        q->pending_T = 0;
    }
    la_done_stages_ = 0;
}

// ------------------------------------------------------------------------------------------------ commit
void DsEngine::enqueue_commit(int cnt, bool shadow) {
    const DsConfig & c = model_.ds;
    const int D = c.head_dim, ln = cur_->last_lane;
    const size_t r0 = (size_t) cur_->last_r0;
    // the windows of this slot's lane's last forward (in two lanes the stage may have run the other lane since)
    const std::vector<Win> & lw = lane_wins_[ln];
    const WinParams * par = d_par_base_ + (size_t) ln * kMaxSlots;
    size_t wi = 0;
    while (wi < lw.size() && lw[wi].q != cur_) ++wi;
    if (wi == lw.size()) throw std::runtime_error("commit: the slot was not in its lane's last forward");
    for (int il = l0_; il < l1_; ++il)
        if (c.is_kv_src(il) && c.ratio[il] > 1)
            ds_compress_commit(ckv_raw_[ln][il].p + r0 * D, sc_raw_[ln][il].p + r0 * D,
                               shadow ? cur_->st_kv_shadow[il] : cur_->st_kv[il],
                               shadow ? cur_->st_sc_shadow[il] : cur_->st_sc[il],
                               cnt, c.ratio[il], D, &par[wi].pos0, st_);
}

void DsEngine::join_commit() {
    for (DsEngine * s = this; s; s = s->next_.get()) s->join_commit_here();
}

void DsEngine::join_commit_here() {
    if (!commit_inflight_) return;
    CUDA_CHECK(cudaStreamWaitEvent(st_, ev_committed_, 0));
    commit_inflight_ = false;
}

void DsEngine::commit(int cnt) {
    for (DsEngine * s = this; s; s = s->next_.get()) s->commit_here(cnt);
}

void DsEngine::commit_here(int cnt) {
    DeviceScope ds(dev_);
    if (cur_->pending_T == 0) throw std::runtime_error("commit: no verify window pending");
    if (cnt < 1 || cnt > cur_->pending_T) throw std::runtime_error("commit: count out of range");
    cur_->history.resize(cur_->history.size() - (cur_->pending_T - cnt));
    cur_->pending_T = 0;
    bool any = false;
    for (int il = l0_; il < l1_; ++il) any |= model_.ds.is_kv_src(il) && model_.ds.ratio[il] > 1;
    if (!any) return;
    if (opt_.use_graphs) {
        cudaGraphExec_t & cg = cur_->commit_graphs[cur_->last_lane][cur_->last_wi][cur_->last_r0][cnt];
        if (!cg) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            enqueue_commit(cnt);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&cg, g, 0));
            cudaGraphDestroy(g);
        }
        CUDA_CHECK(cudaEventRecord(ev_verified_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(st_commit_, ev_verified_, 0));
        CUDA_CHECK(cudaGraphLaunch(cg, st_commit_));
        CUDA_CHECK(cudaEventRecord(ev_committed_, st_commit_));
        commit_inflight_ = true;
    } else {
        enqueue_commit(cnt);
    }
}

// ------------------------------------------------------------------------------------------------ logits
int DsEngine::argmax(int t) {
    if (next_) return next_->argmax(t);
    DeviceScope ds(dev_);
    argmax_rows(logits_.p + (size_t) t * model_.cfg.n_vocab, 1, model_.cfg.n_vocab, argmax_dev_, st_);
    int32_t r;
    CUDA_CHECK(cudaMemcpyAsync(&r, argmax_dev_.p, 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    return r;
}

void DsEngine::argmax_all(int T, int32_t * out, int row0) {
    if (next_) return next_->argmax_all(T, out, row0);
    DeviceScope ds(dev_);
    argmax_rows(logits_.p + (size_t) row0 * model_.cfg.n_vocab, T, model_.cfg.n_vocab, argmax_dev_, st_);
    CUDA_CHECK(cudaMemcpyAsync(out, argmax_dev_.p, T * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void DsEngine::topk_rows_host(int row0, int T, int K, int32_t * ids, float * vals, double * z, float temp) {
    if (next_) return next_->topk_rows_host(row0, T, K, ids, vals, z, temp);
    DeviceScope ds(dev_);
    if (K > kTopkMax || T > kMaxWindow) throw std::runtime_error("topk_rows_host: too many");
    if (!topk_ids_.p) {
        topk_ids_.alloc((size_t) kMaxWindow * kTopkMax);
        topk_vals_.alloc((size_t) kMaxWindow * kTopkMax);
    }
    const int V = model_.cfg.n_vocab;
    topk_rows(logits_.p + (size_t) row0 * V, T, V, K, topk_ids_, topk_vals_, st_);
    CUDA_CHECK(cudaMemcpyAsync(ids, topk_ids_.p, (size_t) T * K * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(vals, topk_vals_.p, (size_t) T * K * 4, cudaMemcpyDeviceToHost, st_));
    if (z) {
        if (!topk_z_.p) topk_z_.alloc(kMaxWindow);
        row_expsum(logits_.p + (size_t) row0 * V, T, V, temp, topk_z_.p, st_);
        CUDA_CHECK(cudaMemcpyAsync(z, topk_z_.p, (size_t) T * sizeof(double), cudaMemcpyDeviceToHost, st_));
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void DsEngine::logits_rows_host(int T, float * out, int row0) {
    if (next_) return next_->logits_rows_host(T, out, row0);
    DeviceScope ds(dev_);
    CUDA_CHECK(cudaMemcpy(out, logits_.p + (size_t) row0 * model_.cfg.n_vocab, (size_t) T * model_.cfg.n_vocab * 4,
                          cudaMemcpyDeviceToHost));
}

std::vector<float> DsEngine::logits_host(int t) {
    if (next_) return next_->logits_host(t);
    DeviceScope ds(dev_);
    std::vector<float> v(model_.cfg.n_vocab);
    CUDA_CHECK(cudaMemcpy(v.data(), logits_.p + (size_t) t * model_.cfg.n_vocab, v.size() * 4, cudaMemcpyDeviceToHost));
    return v;
}

}  // namespace bnk
