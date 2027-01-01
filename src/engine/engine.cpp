#include "engine/engine.h"
#include "core/kv_xray.h"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <cmath>
#include <cstring>

#include "ggml-cpu.h"
#include "ggml.h"
#include "kernels/ops.h"

namespace bnk {

static const float * F(const QMat & m) { return (const float *) m.data; }

// Debug dumps of one layer's intermediates (BNK_DUMP_DIR, BNK_DUMP_LAYER; eager mode only): appended per window.
static void dbg(cudaStream_t st, int il, const char * name, const float * dev, size_t n) {
    static const char * dir = getenv("BNK_DUMP_DIR");
    static int layer = env_int("BNK_DUMP_LAYER", 0);
    if (!dir || il != layer) return;
    std::vector<float> h(n);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy(h.data(), dev, n * 4, cudaMemcpyDeviceToHost));
    FILE * f = fopen((std::string(dir) + "/" + name).c_str(), "ab");
    fwrite(h.data(), 4, n, f);
    fclose(f);
}

// y = W x, with x already quantized in `xq` when W is a quant format.
static void gemv_q(const QMat & W, const ActQ8 & xq, const float * x, int64_t ldx, int T, float * y, int64_t ldy,
                   cudaStream_t s, GemvSplit sp = {}) {
    if (is_float_format(W.type)) gemv(W, nullptr, x, ldx, T, y, ldy, false, s, sp);
    else gemv(W, &xq, nullptr, 0, T, y, ldy, false, s, sp);
}

// gemv_q on mixact_ (always quantized from mixed_ at the start of the block, its fp16 copy included): fp16 weights
// from BNK_F16ACT_MIN rows on (default 3; 0 = never) read that fp16 copy on the tensor cores, flat over 1-8 rows,
// instead of converting the fp32 activations per warp (the tensor-core kernel from 4 rows already rounds them to fp16)
static bool f16_act_path(const QMat & W, int T) {
    static const int mn = getenv("BNK_F16ACT_MIN") ? atoi(getenv("BNK_F16ACT_MIN")) : 3;
    return W.type == 1 /* F16 */ && mn > 0 && T >= mn && T <= 16 && W.rows >= 256 && W.cols % 32 == 0 &&
           !use_ref_gemv();
}
static void gemv_mq(const QMat & W, const ActQ8 & xq, const float * x, int64_t ldx, int T, float * y, int64_t ldy,
                    cudaStream_t s, GemvSplit sp = {}) {
    if (xq.h && xq.cols_pad == ldx && f16_act_path(W, T)) return gemv_f16_act(W, xq, T, y, ldy, false, s, sp);
    gemv_q(W, xq, x, ldx, T, y, ldy, s, sp);
}

Engine::Worker::Worker() {
    th = std::thread([this]() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&]() { return quit || job; });
            if (!job) return;
            auto f = std::move(job);
            job = nullptr;
            lk.unlock();
            try {
                f();
            } catch (...) {
                lk.lock();
                err = std::current_exception();
                lk.unlock();
            }
            lk.lock();
            busy = false;
            cv.notify_all();
        }
    });
}

Engine::Worker::~Worker() {
    {
        std::lock_guard<std::mutex> lk(mu);
        quit = true;
    }
    cv.notify_all();
    th.join();
}

void Engine::Worker::post(std::function<void()> f) {
    wait();
    std::lock_guard<std::mutex> lk(mu);
    job = std::move(f);
    busy = true;
    cv.notify_all();
}

void Engine::Worker::wait() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&]() { return !busy; });
    if (err) {
        auto e = err;
        err = nullptr;
        std::rethrow_exception(e);
    }
}

Engine::~Engine() {
    worker_.reset();
    next_.reset();   // the later stages first, each on its own device
    cudaSetDevice(dev_);
    for (auto & q : seqs_) {
        for (auto & k : q->ckpts)
            ck_free(k.host);
        for (auto & gl : q->commit_graphs) for (auto & gm : gl) for (auto & g : gm) if (g) cudaGraphExecDestroy(g);
    }
    for (auto & kv : fwd_graphs_) cudaGraphExecDestroy(kv.second.exec);
    if (counts_.p) save_counts_here();
    if (mail_) cudaFreeHost(mail_);
    if (h_par_) cudaFreeHost(h_par_);
    if (h_tok_) cudaFreeHost(h_tok_);
    if (h_ple_rows_) cudaFreeHost(h_ple_rows_);
    if (d_par_) cudaFree(d_par_);
    if (h_ablit_scales_) cudaFreeHost(h_ablit_scales_);
    if (d_ablit_scales_) cudaFree(d_ablit_scales_);
    for (float * b : xfer_in_)
        if (b) cudaFreeHost(b);
    for (float * b : pf_xfer_in_)
        if (b) cudaFreeHost(b);
    for (float * b : pf_gxfer_in_)
        if (b) cudaFreeHost(b);
    if (h_gpar_) cudaFreeHost(h_gpar_);
    if (d_gpar_) cudaFree(d_gpar_);
    if (ev_out_) cudaEventDestroy(ev_out_);
    if (ev_t0_) cudaEventDestroy(ev_t0_);
    if (ev_t1_) cudaEventDestroy(ev_t1_);
}

// mixact_ = quantize(mixed_), unless the hc_mix that just wrote mixed_ quantized it already
void Engine::quantize_mixed(int T) {
    const int E = model_.cfg.n_embd;
    if (!mix_quantized_) quantize_act(mixed_, E, T, E, mixact_, st_);
    mix_quantized_ = false;
}

cudaStream_t Engine::fork(int i) {
    if (!side_) return st_;
    CUDA_CHECK(cudaEventRecord(ev_fork_[i], st_));
    CUDA_CHECK(cudaStreamWaitEvent(st_side_[i], ev_fork_[i], 0));
    return st_side_[i];
}

void Engine::join(int i) {
    if (!side_) return;
    CUDA_CHECK(cudaEventRecord(ev_join_[i], st_side_[i]));
    CUDA_CHECK(cudaStreamWaitEvent(st_, ev_join_[i], 0));
}

std::vector<int> Engine::devices() const {
    std::vector<int> d;
    for (const Engine * s = this; s; s = s->next_.get())
        if (std::find(d.begin(), d.end(), s->dev_) == d.end()) d.push_back(s->dev_);
    return d;
}

int Engine::cache_slots(int il) const {
    for (const Engine * s = this; s; s = s->next_.get())
        if (s->owns(il)) return s->cache_.slots(il);
    return 0;
}

int Engine::cache_resident() const { return cache_.resident() + (next_ ? next_->cache_resident() : 0); }
size_t Engine::cache_bytes() const { return cache_.bytes() + (next_ ? next_->cache_bytes() : 0); }
int64_t Engine::cache_swaps() const { return cache_.swaps_done + (next_ ? next_->cache_swaps() : 0); }

// Contiguous layer ranges, one per GPU. Each layer would hold its dense weights, all of its experts and the KV of
// a full context; the first stage adds the token embeddings, the last the head and the drafter. The split minimizes
// the largest share of a GPU's free memory, so with room for everything each GPU keeps its layers' experts
// resident, and otherwise both fall short alike (the CPU computes the rest as on one GPU).
// The layer loop: BNK_LOOP = how many times the blocks run in all (1 = no loop), BNK_LOOP_LAYERS = the blocks
// ("20-23" by default; "16-19,24-27": two blocks, each run BNK_LOOP times; "21": one layer). A block runs again
// right after itself: 20 21 22 23 20 21 22 23 24 ... Weights and experts are the block's own (shared); every
// extra pass has its own K/V and DeltaNet state. Blocks stay inside one GPU's stage (the split avoids cutting
// them; --split must too).
struct LoopSpec {
    int passes = 1;
    std::vector<std::pair<int, int>> blocks;   // [first, last]
};
static LoopSpec loop_spec(int n_layer) {
    LoopSpec ls;
    const char * p = getenv("BNK_LOOP");
    ls.passes = p ? std::max(1, atoi(p)) : 1;
    if (ls.passes <= 1) return ls;
    const char * lv = getenv("BNK_LOOP_LAYERS");
    std::string spec = lv && *lv ? lv : "20-23";
    size_t i = 0;
    while (i < spec.size()) {
        size_t j = spec.find(',', i);
        if (j == std::string::npos) j = spec.size();
        const std::string part = spec.substr(i, j - i);
        const size_t d = part.find('-');
        const int a = atoi(part.c_str()), b = d == std::string::npos ? a : atoi(part.c_str() + d + 1);
        if (part.empty() || a < 0 || b < a || b >= n_layer)
            throw std::runtime_error("BNK_LOOP_LAYERS: '" + part + "' is not a layer range within 0-" + std::to_string(n_layer - 1));
        if (!ls.blocks.empty() && a <= ls.blocks.back().second)
            throw std::runtime_error("BNK_LOOP_LAYERS: the blocks must be in order and not overlap");
        ls.blocks.push_back({a, b});
        i = j + 1;
    }
    return ls;
}

void Engine::plan_loop(bool verbose) {
    const Config & c = model_.cfg;
    const LoopSpec ls = loop_spec(c.n_layer);
    phys_.resize(c.n_layer);
    for (int il = 0; il < c.n_layer; ++il) phys_[il] = il;
    // the extra slots, numbered the same on every stage: block by block, pass by pass, layer by layer
    std::vector<std::vector<int>> extra(ls.blocks.size());   // [block][(pass - 2) * len + i]
    for (size_t k = 0; k < ls.blocks.size(); ++k)
        for (int pass = 2; pass <= ls.passes; ++pass)
            for (int il = ls.blocks[k].first; il <= ls.blocks[k].second; ++il) {
                extra[k].push_back((int) phys_.size());
                phys_.push_back(il);
            }
    n_state_ = (int) phys_.size();
    steps_.clear();
    states_.clear();
    for (int il = l0_; il < l1_; ++il) {
        steps_.push_back({il, il});
        states_.push_back(il);
        for (size_t k = 0; k < ls.blocks.size(); ++k) {
            const auto [a, b] = ls.blocks[k];
            if (il != b) continue;
            if (a < l0_) throw std::runtime_error("BNK_LOOP_LAYERS: block " + std::to_string(a) + "-" + std::to_string(b) +
                                                  " is cut by the GPU split (stage starts at layer " + std::to_string(l0_) +
                                                  "): move it, or give --split");
            for (int s : extra[k]) {
                steps_.push_back({phys_[s], s});
                states_.push_back(s);
            }
        }
    }
    for (const auto & [a, b] : ls.blocks)
        if (a >= l0_ && a < l1_ && b >= l1_)
            throw std::runtime_error("BNK_LOOP_LAYERS: block " + std::to_string(a) + "-" + std::to_string(b) +
                                     " is cut by the GPU split (stage ends at layer " + std::to_string(l1_ - 1) +
                                     "): move it, or give --split");
    if (ls.passes > 1 && verbose && l0_ == 0) {
        fprintf(stderr, "bnk: layer loop: ");
        for (size_t k = 0; k < ls.blocks.size(); ++k)
            fprintf(stderr, "%s%d-%d", k ? ", " : "", ls.blocks[k].first, ls.blocks[k].second);
        fprintf(stderr, " run %d times (%d layer steps a token, %d stored layers)\n", ls.passes, n_state_, c.n_layer);
    }
}

std::vector<int> Engine::plan_split(const std::string & path, const EngineOptions & opt, const std::vector<int> & gpus) {
    kv_set_mode(opt.kv_mode_eff());
    const int S = (int) gpus.size();
    GgufModel g;
    g.open(path);
    const Config c = load_config(g);
    const int L = c.n_layer;
    std::vector<int> b{0};
    if (!opt.split.empty()) {
        if ((int) opt.split.size() != S - 1)
            throw std::runtime_error("--split: give " + std::to_string(S - 1) + " layer(s) for " + std::to_string(S) + " GPUs");
        for (int x : opt.split) {
            if (x <= b.back() || x >= L)
                throw std::runtime_error("--split: the first layers of the stages must increase within 1.." + std::to_string(L - 1));
            b.push_back(x);
        }
        b.push_back(L);
        return b;
    }
    if (S > L) throw std::runtime_error("more GPUs than layers");
    std::vector<double> lay(L, 0.0);
    double embd = 0, head = 0;
    for (const TensorRef & t : g.tensors()) {
        if (t.name.rfind("blk.", 0) == 0) {
            const int il = atoi(t.name.c_str() + 4);
            if (il >= 0 && il < L) lay[il] += (double) t.nbytes;
        } else if (t.name == "token_embd.weight") {
            embd = (double) t.nbytes;
        } else if (t.name.rfind("output", 0) == 0) {
            head += (double) t.nbytes;
        }
    }
    const int nslots = std::max(1, opt.slots);
    for (int il = 0; il < L; ++il)
        if (c.is_attn(il)) {
            double cell = kv_bnkv()
                ? (double) (bnkv_mode_k_row_bytes(kv_mode(), c.n_head_kv, c.head_dim) +
                            bnkv_mode_v_row_bytes(kv_mode(), c.n_head_kv, c.head_dim) + (size_t) c.n_head_kv * 4 +
                            bnkv_mode_kqh_row_bytes(kv_mode(), c.n_head_kv, c.head_dim) +
                            bnkv_mode_vqh_row_bytes(kv_mode(), c.n_head_kv, c.head_dim))
                : 4.0 * c.n_head_kv * kv_row_halves(c.head_dim);
            if (c.compress_ratio[il] > 0) cell += 2.0 * c.idx_dim + 4.0 * c.idx_dim / c.compress_ratio[il];
            lay[il] += cell * opt.max_ctx * nslots;
        }
    // the layer loop: its repeated passes' K/V on the block's stage, and no cut inside a block
    const LoopSpec ls = loop_spec(L);
    std::vector<char> no_cut(L + 1, 0);
    for (const auto & [a, bb] : ls.blocks) {
        for (int j = a + 1; j <= bb; ++j) no_cut[j] = 1;
        for (int il = a; il <= bb; ++il)
            if (c.is_attn(il)) {
                double cell = kv_bnkv()
                    ? (double) (bnkv_mode_k_row_bytes(kv_mode(), c.n_head_kv, c.head_dim) +
                                bnkv_mode_v_row_bytes(kv_mode(), c.n_head_kv, c.head_dim) + (size_t) c.n_head_kv * 4 +
                                bnkv_mode_kqh_row_bytes(kv_mode(), c.n_head_kv, c.head_dim) +
                                bnkv_mode_vqh_row_bytes(kv_mode(), c.n_head_kv, c.head_dim))
                    : 4.0 * c.n_head_kv * kv_row_halves(c.head_dim);
                if (c.compress_ratio[il] > 0) cell += 2.0 * c.idx_dim + 4.0 * c.idx_dim / c.compress_ratio[il];
                lay[il] += cell * opt.max_ctx * nslots * (ls.passes - 1);
            }
    }
    // per GPU: fixed costs (CUDA context, workspaces, prompt buffers) and the free memory; one GPU listed twice
    // (a test of the split on one card) shares it
    const double fixed = 2.0 * 1073741824.0;
    double mtp_bytes = 0;
    if (!opt.mtp.empty())
        if (FILE * f = fopen(opt.mtp.c_str(), "rb")) {
            fseek(f, 0, SEEK_END);
            mtp_bytes = (double) ftell(f);
            fclose(f);
        }
    std::vector<double> cap(S);
    for (int k = 0; k < S; ++k) {
        DeviceScope ds(gpus[k]);
        size_t fr = 0, tot = 0;
        CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
        const int same = (int) std::count(gpus.begin(), gpus.end(), gpus[k]);
        cap[k] = std::max(1.0, (double) fr / same - fixed);
    }
    static const bool embd_host = !getenv("BNK_EMBD_HOST") || atoi(getenv("BNK_EMBD_HOST")) != 0;
    auto extra = [&](int k) {
        double e = 0;
        if (k == 0 && !embd_host) e += embd;
        if (k == S - 1) e += head + (mtp_bytes > 0 ? (embd_host ? 0.0 : embd) + mtp_bytes : 0);
        return e;
    };
    // best[k][i]: the smallest worst load ratio of stages k.. over layers i..L-1 (and where stage k ends)
    std::vector<std::vector<double>> best(S + 1, std::vector<double>(L + 1, 1e300));
    std::vector<std::vector<int>> cut(S + 1, std::vector<int>(L + 1, -1));
    best[S][L] = 0;
    for (int k = S - 1; k >= 0; --k)
        for (int i = 0; i < L; ++i) {
            double sum = extra(k);
            for (int j = i + 1; j <= L - (S - 1 - k); ++j) {   // stage k takes layers [i, j)
                sum += lay[j - 1];
                if (k == S - 1 && j != L) continue;
                if (j < L && no_cut[j]) continue;   // a loop block stays on one stage
                const double v = std::max(sum / cap[k], best[k + 1][j]);
                if (v < best[k][i]) {
                    best[k][i] = v;
                    cut[k][i] = j;
                }
            }
        }
    // When every stage fits with comfortable VRAM headroom (< 78% full), balance compute across GPUs (subject to
    // <= 85% VRAM ratio per stage) so 3-GPU pipelines balance attention layers, PLE, and lm_head evenly.
    static const bool mem_only = getenv("BNK_SPLIT_MEM_ONLY") && atoi(getenv("BNK_SPLIT_MEM_ONLY")) != 0;
    if (!mem_only && S >= 3 && best[0][0] < 0.78) {
        std::vector<double> comp(L, 1.0);
        for (int il = 0; il < L; ++il)
            if (c.is_attn(il)) comp[il] = 1.25;
        auto comp_extra = [&](int k) {
            double e = 0.0;
            if (k == 0 && c.ple_layer >= 0) e += 0.7;
            if (k == S - 1) e += 0.5;
            return e;
        };
        std::vector<std::vector<double>> cbest(S + 1, std::vector<double>(L + 1, 1e300));
        std::vector<std::vector<int>> ccut(S + 1, std::vector<int>(L + 1, -1));
        cbest[S][L] = 0.0;
        for (int k = S - 1; k >= 0; --k)
            for (int i = 0; i < L; ++i) {
                double msum = extra(k), csum = comp_extra(k);
                for (int j = i + 1; j <= L - (S - 1 - k); ++j) {
                    msum += lay[j - 1];
                    csum += comp[j - 1];
                    if (k == S - 1 && j != L) continue;
                    if (j < L && no_cut[j]) continue;
                    if (msum / cap[k] > 0.85) continue;
                    const double v = std::max(csum, cbest[k + 1][j]);
                    if (v < cbest[k][i]) {
                        cbest[k][i] = v;
                        ccut[k][i] = j;
                    }
                }
            }
        if (ccut[0][0] >= 0) cut = std::move(ccut);
    }
    for (int k = 0, i = 0; k < S; ++k) {
        i = cut[k][i];
        if (i < 0) throw std::runtime_error("cannot split the layers over the GPUs");
        b.push_back(i);
    }
    if (opt.verbose) {
        fprintf(stderr, "bnk: %d GPUs, layers split", S);
        for (int k = 0; k < S; ++k) {
            double sum = extra(k);
            for (int il = b[k]; il < b[k + 1]; ++il) sum += lay[il];
            fprintf(stderr, "%s %d-%d on GPU %d (all resident: %.1f of %.1f GiB)", k ? "," : "", b[k], b[k + 1] - 1, gpus[k],
                    sum / 1073741824.0, cap[k] / 1073741824.0);
        }
        fprintf(stderr, "\n");
        // with the layer loop's extra K/V, the configured context may not fit next to every expert: say so (the
        // K/V is mapped as the conversation grows, so it starts, then evicts experts or fails near the end)
        if (ls.passes > 1)
            for (int k = 0; k < S; ++k) {
                double sum = extra(k);
                for (int il = b[k]; il < b[k + 1]; ++il) sum += lay[il];
                if (sum > cap[k])
                    fprintf(stderr, "bnk: warning: with the layer loop, a full --ctx %d needs %.1f GiB on GPU %d (%.1f free): "
                                    "lower --ctx or the slots (the qwen4-loop configs hold 2 x 262,144)\n",
                            opt.max_ctx, sum / 1073741824.0, gpus[k], cap[k] / 1073741824.0);
            }
    }
    return b;
}

void Engine::load(const std::string & path, const EngineOptions & opt) {
    ggml_cpu_init();
    std::vector<int> gpus = opt.gpus;
    if (gpus.empty()) {
        int d = 0;
        CUDA_CHECK(cudaGetDevice(&d));
        gpus = {d};
    }
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (gpus.size() == 1 && gpus[0] < 0) {   // "all": every GPU bnk can run on (sm_70 and newer)
        gpus.clear();
        for (int d = 0; d < count; ++d) {
            cudaDeviceProp pr;
            CUDA_CHECK(cudaGetDeviceProperties(&pr, d));
            if (pr.major >= 7) gpus.push_back(d);
        }
        if (gpus.empty()) throw std::runtime_error("no CUDA device of compute capability 7.0 or newer");
    }
    for (int d : gpus)
        if (d < 0 || d >= count) throw std::runtime_error("no CUDA device " + std::to_string(d) + " (" + std::to_string(count) + " visible)");
    const std::vector<int> bounds = gpus.size() > 1 ? plan_split(path, opt, gpus) : std::vector<int>{0, -1};
    // Disjoint VRAM + RAM expert placement: mandatory when full expert weights exceed available host RAM
    // (e.g. full-precision BF16 Agnes-3.1-Pro: 262.5 GiB experts -> ~72 GiB VRAM + ~190 GiB RAM, zero duplicates).
    bool disjoint = false;
    {
        const int env_dis = env_int("BNK_DISJOINT_EXPERTS", -1);
        if (env_dis >= 0) {
            disjoint = env_dis != 0;
        } else {
            GgufModel gprobe;
            gprobe.open(path);
            size_t exp_bytes = 0;
            for (const TensorRef & t : gprobe.tensors())
                if (t.name.find("_exps.weight") != std::string::npos) exp_bytes += t.nbytes;
            size_t mem_avail = 0;
            if (FILE * fm = fopen("/proc/meminfo", "r")) {
                char line[256];
                while (fgets(line, sizeof line, fm)) {
                    unsigned long long kb = 0;
                    if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { mem_avail = (size_t) kb * 1024; break; }
                }
                fclose(fm);
            }
            if (mem_avail > 0 && exp_bytes + (24ull << 30) > mem_avail) disjoint = true;
        }
    }
    Engine * s = this, * prev = nullptr;
    for (size_t k = 0; k < gpus.size(); ++k) {
        s->head_ = this;
        s->dev_ = gpus[k];
        s->l0_ = bounds[k];
        s->l1_ = bounds[k + 1];
        s->last_ = k + 1 == gpus.size();
        s->disjoint_experts_ = disjoint;
        s->store_ = &own_store_;
        s->cold_store_ = &own_cold_;
        s->cpu_ = &own_cpu_;
        if (opt.verbose && gpus.size() > 1)
            fprintf(stderr, "bnk: stage %zu of %zu: GPU %d, layers %d-%d\n", k + 1, gpus.size(), s->dev_, s->l0_, s->l1_ - 1);
        EngineOptions so = opt;
        if (!opt.stage_cache_gib.empty()) {
            if (opt.stage_cache_gib.size() != gpus.size())
                throw std::runtime_error("expert cache sizes: give one, or one per GPU (" + std::to_string(gpus.size()) + ")");
            so.expert_cache_gib = opt.stage_cache_gib[k];
        }
        s->load_stage(path, so);
        if (prev) {
            static const bool allow_p2p = !getenv("BNK_NO_P2P") || atoi(getenv("BNK_NO_P2P")) == 0;
            bool p2p = false;
            if (allow_p2p && prev->dev_ != s->dev_) {
                int can_ab = 0, can_ba = 0;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_ab, prev->dev_, s->dev_));
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_ba, s->dev_, prev->dev_));
                if (can_ab && can_ba) {
                    {
                        DeviceScope dp(prev->dev_);
                        cudaError_t e = cudaDeviceEnablePeerAccess(s->dev_, 0);
                        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                        else p2p = true;
                    }
                    if (p2p) {
                        DeviceScope ds2(s->dev_);
                        cudaError_t e = cudaDeviceEnablePeerAccess(prev->dev_, 0);
                        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); p2p = false; }
                    }
                }
            }
            prev->p2p_next_ = p2p;
            s->p2p_prev_ = p2p;
            if (p2p) {
                DeviceScope ds2(s->dev_);
                const size_t W = kMaxWindow, HC = s->model_.cfg.hc_dim();
                for (int l = 0; l < kLanes; ++l) {
                    s->xfer_dev_in_[l].alloc(W * HC);
                    prev->xfer_out_[l] = s->xfer_dev_in_[l].p;
                }
                if (opt.verbose)
                    fprintf(stderr, "bnk: direct GPU %d -> GPU %d P2P enabled\n", prev->dev_, s->dev_);
            } else {
                for (int l = 0; l < kLanes; ++l) prev->xfer_out_[l] = s->xfer_in_[l];
            }
            for (int b = 0; b < kPfBufs; ++b) prev->pf_xfer_out_[b] = s->pf_xfer_in_[b];
        }
        if (k + 1 < gpus.size()) {
            prev = s;
            s->next_ = std::make_unique<Engine>();
            s = s->next_.get();
        }
    }
    if (disjoint) {
        // Every stage already populated its VRAM expert cache straight from the mapped GGUF; build the host store
        // ONLY for experts not resident in any stage's VRAM (plus spare blobs per layer for adapt_exchange).
        const Config & c = model_.cfg;
        std::vector<char> skip((size_t) c.n_layer * c.n_expert, 0);
        int resident = 0;
        for (Engine * st = this; st; st = st->next_.get()) {
            DeviceScope d2(st->dev_);
            st->cache_.release_init_stage();
            for (int il = st->l0_; il < st->l1_; ++il)
                for (int e : st->cache_.slot_experts(il)) {
                    skip[(size_t) il * c.n_expert + e] = 1;
                    ++resident;
                }
            st->model_.gguf.drop_page_cache();
        }
        const int spare = opt.adapt_every > 0 ? std::max(2, env_int("BNK_DISJOINT_SPARE", 2)) : 0;
        own_store_.build(model_, std::min(opt.cpu_threads, 16), opt.verbose, &skip, spare);
        own_cpu_.init(model_, own_store_, opt.cpu_threads, true);
        own_cpu_.set_chunks(8);
        if (opt.verbose)
            fprintf(stderr, "bnk: disjoint experts: %d of %d resident in VRAM (no host copy), %d in RAM\n",
                    resident, c.n_layer * c.n_expert, own_store_.kept());
    }
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!opt.mmproj.empty()) {
        // the encoder runs on the first stage, its activations borrowed from that GPU's expert cache per image
        const Config & c = model_.cfg;
        if (c.rope_sec[0] <= 0) throw std::runtime_error("vision: the model has no M-RoPE sections (rope.dimension_sections)");
        image_token_ = c.ple_image;
        const auto vocab = model_.gguf.get_str_arr("tokenizer.ggml.tokens");
        for (size_t i = 0; i < vocab.size(); ++i)
            if (vocab[i] == "<|image_pad|>") image_token_ = (int32_t) i;
        if (image_token_ <= 0) throw std::runtime_error("vision: the vocabulary has no <|image_pad|> token");
        images_ = std::make_unique<ImageStore>();
        images_->cache_limit = (size_t) (opt.vision_cache_gib * 1073741824.0);
        images_->open(opt.mmproj, dev_, &budget_, opt.verbose);
        if (images_->cfg().out_dim != c.n_embd)
            throw std::runtime_error("vision: the encoder's output (" + std::to_string(images_->cfg().out_dim) +
                                     ") does not match the model's width (" + std::to_string(c.n_embd) + ")");
    }
    if (!opt.ablit.empty()) load_ablit(opt.ablit);
}

void Engine::load_stage(const std::string & path, const EngineOptions & opt) {
    opt_ = opt;
    kv_set_mode(opt.kv_mode_eff());
    const bool head = head_ == this;
    CUDA_CHECK(cudaSetDevice(dev_));
    // a second stage on the same GPU finds its context already made (the flag is the default on 64-bit anyway)
    if (cudaSetDeviceFlags(cudaDeviceMapHost) != cudaSuccess) cudaGetLastError();
    CUDA_CHECK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&st_commit_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_verified_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_committed_, cudaEventDisableTiming));
    side_ = !getenv("BNK_SIDE_STREAMS") || atoi(getenv("BNK_SIDE_STREAMS")) != 0;
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&st_side_[i], cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_join_[i], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_out_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreate(&ev_t0_));
    CUDA_CHECK(cudaEventCreate(&ev_t1_));
    // the drafter embeds its tokens and shares the head: the last stage holds the embeddings too when it drafts
    model_.load(path, opt.verbose, opt.ple_gguf, l0_, l1_, first() || (last_ && !opt.mtp.empty()), last_);
    if (l1_ < 0) l1_ = model_.cfg.n_layer;
    plan_loop(opt.verbose);
    // the cold bands (every stage binds its layers' groups; the blobs are the first stage's, like the store)
    if (!opt.cold_experts.empty()) model_.load_cold(opt.cold_experts, opt.verbose && head);
    if (head) {
        layer_routed.assign(model_.cfg.n_layer, 0);
        layer_misses.assign(model_.cfg.n_layer, 0);
        if (disjoint_experts_) {
            store_->layout(model_);
            if (!opt.cold_experts.empty()) cold_store_->build(model_, std::min(opt.cpu_threads, 16), opt.verbose);
        } else {
            store_->build(model_, std::min(opt.cpu_threads, 16), opt.verbose);
            if (!opt.cold_experts.empty()) cold_store_->build(model_, std::min(opt.cpu_threads, 16), opt.verbose);
            cpu_->init(model_, *store_, opt.cpu_threads);
            // work claimed in shrinking ranges, not one fixed slice a thread: on this EPYC some cores run intermittently
            // slower under all-core load and a fixed split waits for them (Q8_0 experts, 24 threads: decode-shaped calls
            // -9..-13%, 256-token prompt windows -22%, results identical; docs/CEILINGS.md). BNK_CPU_CHUNKS=1: one slice.
            cpu_->set_chunks(8);
        }
    }

    const Config & c = model_.cfg;
    if (c.rope_yarn_orig_ctx > 0 && c.rope_yarn_factor > 1.f && c.n_rot > 0) {
        const int half = c.n_rot / 2;
        std::vector<float> inv(half);
        auto cd = [&](double rot) {
            return c.n_rot * std::log((double) c.rope_yarn_orig_ctx / (rot * 2.0 * M_PI)) / (2.0 * std::log((double) c.rope_base));
        };
        const int low = std::max((int) std::floor(cd(c.rope_yarn_beta_fast)), 0);
        const int high = std::min((int) std::ceil(cd(c.rope_yarn_beta_slow)), c.n_rot - 1);
        for (int i = 0; i < half; ++i) {
            const double base_f = std::pow((double) c.rope_base, -2.0 * i / c.n_rot);
            double ramp = ((double) i - low) / std::max((double) (high - low), 1e-3);
            ramp = std::min(1.0, std::max(0.0, ramp));
            const double smooth = 1.0 - ramp;
            inv[i] = (float) (base_f / c.rope_yarn_factor * (1.0 - smooth) + base_f * smooth);
        }
        yarn_inv_freq_.alloc(half);
        CUDA_CHECK(cudaMemcpy(yarn_inv_freq_.p, inv.data(), (size_t) half * 4, cudaMemcpyHostToDevice));
        if (opt.verbose && head)
            fprintf(stderr, "bnk: YaRN RoPE enabled (factor %.1f, orig_ctx %d, mscale %.4f, n_rot %d)\n",
                    c.rope_yarn_factor, c.rope_yarn_orig_ctx, c.rope_yarn_mscale, c.n_rot);
    }
    const int W = kMaxWindow, E = c.n_embd, HC = c.hc_dim();
    x_.alloc(W * E); res_.alloc(W * HC); xn_.alloc(W * HC); lo_.alloc(W * c.hc_rank);
    gpre_.alloc(W * HC); mixed_.alloc(W * E); inj_.alloc(W * c.hc); out_.alloc(W * E);
    const int C = c.conv_channels(), VI = c.ssm_vheads * c.ssm_state;
    conv_out_.alloc(W * C); z_.alloc(W * VI); alpha_.alloc(W * c.ssm_vheads); beta_.alloc(W * c.ssm_vheads);
    gdn_o_.alloc(W * VI); gdn_n_.alloc(W * VI);
    qfull_.alloc(W * c.n_head * c.head_dim * 2); k_.alloc(W * c.n_head_kv * c.head_dim);
    v_.alloc(W * c.n_head_kv * c.head_dim); q_.alloc(W * c.n_head * c.head_dim);
    attn_o_.alloc(W * c.n_head * c.head_dim);
    attn_scratch_.alloc(attention_scratch_floats(W, c.n_head, c.head_dim, opt.max_ctx));
    rlogits_.alloc(W * c.n_expert); rw_.alloc(W * c.n_expert_used); rids_.alloc(W * c.n_expert_used);
    sg_.alloc(W * c.n_ff_shexp); su_.alloc(W * c.n_ff_shexp); sh_.alloc(W * c.n_ff_shexp); sgate_.alloc(W);
    shared_out_.alloc(W * E); moe_out_.alloc(W * E);
    if (last_) logits_.alloc((size_t) W * c.n_vocab);
    argmax_dev_.alloc(W);
    const int64_t maxcols = std::max<int64_t>(HC, 16384);
    actq_.alloc(W * maxcols); actd_.alloc(W * maxcols / 32);
    acts_.alloc(W * maxcols / 16);
    acth_.alloc(W * maxcols);
    act_.q = actq_; act_.d = actd_; act_.s = acts_; act_.h = acth_;
    mixq_.alloc(W * E + 64); mixd_.alloc(W * E / 32 + 8); mixs_.alloc(W * E / 16 + 16); mixh_.alloc(W * E + 64);
    mixact_.q = mixq_; mixact_.d = mixd_; mixact_.s = mixs_; mixact_.h = mixh_; mixact_.f = mixed_.p;

    // MoE scratch
    const int F = c.n_ff_exp;
    hits_buf_.alloc(sizeof(HitList));
    gu_buf_.alloc((size_t) kMaxRouted * W * 2 * F);
    hq_buf_.alloc((size_t) kMaxRouted * W * F);
    hd_buf_.alloc((size_t) kMaxRouted * W * F / 32);
    part_buf_.alloc((size_t) kMaxRouted * W * E);
    counts_.alloc((size_t) c.n_layer * c.n_expert);
    moes_.hits = (HitList *) hits_buf_.p;
    moes_.gu = gu_buf_; moes_.hq = hq_buf_; moes_.hd = hd_buf_; moes_.part = part_buf_; moes_.counts = counts_;
    mail_stride_ = MoeMsg::bytes(E);
    CUDA_CHECK(cudaHostAlloc((void **) &mail_, mail_stride_ * n_state_, cudaHostAllocMapped));   // one a state slot
    memset(mail_, 0, mail_stride_ * n_state_);

    CUDA_CHECK(cudaHostAlloc((void **) &h_par_, kMaxSlots * sizeof(WinParams), cudaHostAllocMapped));
    CUDA_CHECK(cudaMalloc(&d_par_, kMaxSlots * sizeof(WinParams)));
    CUDA_CHECK(cudaHostAlloc((void **) &h_tok_, W * 4, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_ablit_scales_, W * sizeof(float), cudaHostAllocMapped));
    memset(h_ablit_scales_, 0, W * sizeof(float));
    CUDA_CHECK(cudaMalloc(&d_ablit_scales_, W * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ablit_scales_, 0, W * sizeof(float)));
    if (!first()) {   // the previous stage's residual rows come through here
        for (float *& b : xfer_in_) CUDA_CHECK(cudaHostAlloc((void **) &b, (size_t) W * HC * 4, cudaHostAllocPortable));
        if (opt.prefill_chunk > 0)
            for (float *& b : pf_xfer_in_)
                CUDA_CHECK(cudaHostAlloc((void **) &b, (size_t) std::max(opt.prefill_chunk, opt.prefill_chunk_max) * HC * 4,
                                         cudaHostAllocPortable));
    }

    if (c.ple_layer >= 0 && owns(c.ple_layer)) {
        const int ph = c.ple_heads();
        ple_emb_.alloc(W * ph * c.ple_dim); ple_key_.alloc(W * HC); ple_val_.alloc(W * E);
        ple_gated_.alloc(W * HC);
        CUDA_CHECK(cudaHostAlloc((void **) &h_ple_rows_, (size_t) W * ph * model_.ple_table->row_bytes(),
                                 cudaHostAllocMapped));
    }
    for (int l = 0; l < kLanes; ++l) {
        gdn_co_[l].resize(n_state_);
        gdn_g_[l].resize(n_state_);
        gdn_b_[l].resize(n_state_);
    }
    size_t state_bytes = 0, kv_cell_bytes = 0;
    for (int s : states_) {
        const int il = phys_[s];
        if (c.is_attn(il)) {
            kv_cell_bytes += kv_bnkv()
                ? (bnkv_mode_k_row_bytes(kv_mode(), c.n_head_kv, c.head_dim) +
                   bnkv_mode_v_row_bytes(kv_mode(), c.n_head_kv, c.head_dim) + (size_t) c.n_head_kv * 4 +
                   bnkv_mode_kqh_row_bytes(kv_mode(), c.n_head_kv, c.head_dim) +
                   bnkv_mode_vqh_row_bytes(kv_mode(), c.n_head_kv, c.head_dim))
                : 2 * (size_t) c.n_head_kv * kv_row_halves(c.head_dim) * sizeof(half);
            if (model_.layers[il].idx_q.valid() && c.compress_ratio[il] > 0 && !getenv("BNK_NO_QSA")) {
                kv_cell_bytes += c.idx_dim * sizeof(half) + c.idx_dim * sizeof(float) / c.compress_ratio[il];
                qsa_on_ = true;
            }
        } else {
            // the second lane only for a pipeline (two batches in flight)
            for (int l = 0; l < (first() && last_ ? 1 : kLanes); ++l) {
                gdn_co_[l][s].alloc((size_t) W * C);
                gdn_g_[l][s].alloc((size_t) W * c.ssm_vheads);
                gdn_b_[l][s].alloc((size_t) W * c.ssm_vheads);
            }
            state_bytes += ((size_t) (c.ssm_conv - 1 + W) * C + (size_t) c.ssm_vheads * c.ssm_state * c.ssm_state) * 4;
        }
    }
    // vision: M-RoPE positions per slot (the model's rotary sections say how pairs split over time / row / column)
    mrope_ = !opt.mmproj.empty() && c.rope_sec[0] > 0;
    // the conversation slots: address space for every one, VRAM for the KV only as a conversation uses it
    seqs_.clear();
    for (int i = 0; i < std::max(1, opt.slots); ++i) {
        seqs_.push_back(std::make_unique<Seq>());
        alloc_seq(*seqs_.back());
    }
    cur_ = seqs_[0].get();
    cur_->used = true;
    if (qsa_on_) {
        int r = 0;
        for (int il = 0; il < c.n_layer; ++il) r = std::max(r, c.compress_ratio[il]);
        qsh_ = QsaShape{c.n_head, c.n_head_kv, c.head_dim, c.idx_heads, c.idx_dim, r, c.idx_top_k / r, c.n_rot,
                        c.rope_base, c.rms_eps};
        max_blocks_ = opt.max_ctx / r + 1;
        ik_.alloc(W * c.idx_dim); iq_.alloc(W * c.idx_heads * c.idx_dim);
        qsa_scores_.alloc((size_t) W * max_blocks_); qsa_sel_.alloc((size_t) W * (c.idx_top_k / r)); qsa_nsel_.alloc(W);
    }
    if (kv_bnkv()) {
        bnkv_sc_buf_.alloc(bnkv_scratch_bytes(W, c.n_head, c.n_head_kv, c.head_dim, opt.max_ctx, kv_bnkv_zh()));
        CUDA_CHECK(cudaMemset(bnkv_sc_buf_.p, 0, bnkv_sc_buf_.n));
        bnkv_scratch_bind(bnkv_sc_, bnkv_sc_buf_.p, W, c.n_head, c.n_head_kv, c.head_dim, opt.max_ctx, kv_bnkv_zh());
    }
    if (opt.verbose)
        fprintf(stderr, "bnk: %scontext %d: %.2f KiB of %sKV per token (%.2f GiB when full, mapped as used), "
                        "recurrent state %.2f GiB, %d CPU expert threads%s\n",
                first() && last_ ? "" : ("layers " + std::to_string(l0_) + "-" + std::to_string(l1_ - 1) + ": ").c_str(),
                opt.max_ctx, kv_cell_bytes / 1024.0, opt.kv_mode_eff() ? (std::string(kv_mode_name(opt.kv_mode_eff())) + " ").c_str() : "", (double) kv_cell_bytes * opt.max_ctx / 1073741824.0,
                state_bytes / 1073741824.0, disjoint_experts_ ? opt.cpu_threads : cpu_->threads(),
                seqs_.size() > 1 ? (", " + std::to_string(seqs_.size()) + " conversation slots").c_str() : "");

    if (const char * rl = getenv("BNK_ROUTE_LOG")) {
        if (!first() || !last_) throw std::runtime_error("BNK_ROUTE_LOG needs a single GPU");
        route_log_ = fopen(rl, "wb");
        if (!route_log_) throw std::runtime_error(std::string("cannot open ") + rl);
        route_dev_.alloc((size_t) c.n_layer * kMaxWindow * c.n_expert_used);
        cpu_us_.assign(c.n_layer, 0.f);
    }
    if (last_ && !opt.mtp.empty())
        mtp_.load(opt.mtp, model_, opt.max_ctx, st_, opt.verbose, opt.draft_vocab, &budget_, (int) seqs_.size());
    pf_tc_ = !getenv("BNK_PF_TC") || atoi(getenv("BNK_PF_TC")) != 0;
    // NVFP4 experts carry their global scales outside the blocks; only the tensor-core prompt path applies them
    // (the cuBLAS path's fp16 copies of the unscaled weights would overflow)
    for (const auto & L : model_.layers)
        if ((L.exp_scales.gate || L.gate_type == GGML_TYPE_BF16) && !pf_tc_) {
            fprintf(stderr, "bnk: %s experts: BNK_PF_TC=0 ignored\n", L.gate_type == GGML_TYPE_BF16 ? "BF16" : "NVFP4");
            pf_tc_ = true;
            break;
        }
    pf_base_ = opt.prefill_chunk;
    pf_small_ = disjoint_experts_ ? pf_base_ : std::min(opt.prefill_chunk, std::max(64, opt.prefill_small));
    pf_big_ = disjoint_experts_ ? pf_base_ : std::max(opt.prefill_chunk, opt.prefill_chunk_max);
    if (disjoint_experts_) {
        // Keep staging bounded in disjoint mode so prefill never borrows/shrinks VRAM-only resident experts.
        const int cap_mib = env_int("BNK_DISJOINT_STAGE_MIB", 512);
        if (opt_.stage_small_mib > cap_mib) opt_.stage_small_mib = cap_mib;
    }
    if (opt.prefill_chunk > 0) {
        prefill_alloc(pf_big_);
        pf_arena_.reserve(prefill_arena_bytes(pf_big_), &budget_, "prompt buffers", true, vmem_bulk_piece());
        // layer-major groups: the group's residual rows (mapped only while a read uses them) and its chunks' parameters
        pf_group_tokens_ = std::max(0, env_int("BNK_PF_GROUP_TOKENS", 16384));
        if (pf_group_tokens_ > 0) {
            pf_group_.reserve((size_t) pf_group_tokens_ * HC * 4, &budget_, "prompt groups", true, vmem_bulk_piece());
            CUDA_CHECK(cudaHostAlloc((void **) &h_gpar_, kMaxGroupChunks * sizeof(WinParams), cudaHostAllocDefault));
            CUDA_CHECK(cudaMalloc(&d_gpar_, kMaxGroupChunks * sizeof(WinParams)));
        }
    }

    // Everything elastic draws on one budget: what is free now, less a reserve for cuBLAS and graph workspaces.
    // The context and the prompt buffers take their baseline; the expert tier takes the rest, less the prompt
    // path's expert staging (which depends on how many experts each layer keeps: iterate to a fixed point).
    size_t free_b, total_b;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const size_t reserve = (size_t) (opt.vram_reserve_gib * 1073741824.0);
    budget_.set_limit(free_b > reserve ? free_b - reserve : 0);
    budget_.set_reserve(reserve);
    if (!disjoint_experts_)
        budget_.reclaim = [this](size_t need) { return cache_ready_ ? cache_.shrink(need, st_) : (size_t) 0; };
    ensure_ctx_here(std::min(opt.max_ctx, kCtxBaseline));
    if (opt.prefill_chunk > 0) prefill_layout(pf_small_);
    Ranking rank = load_ranking(opt.profile, c.n_layer, c.n_expert);
    bool warm = false;
    if (rank.empty() && !opt.counts_out.empty()) rank = warm_ranking(opt.counts_out, c.n_layer, c.n_expert, &warm);
    if (opt.verbose && head) fprintf(stderr, "bnk: expert ranking: %s\n", rank.empty() ? "none (uniform)" : warm ? "the last run's resident set, then the counts" : "loaded");
    size_t avail = budget_.free();
    if (disjoint_experts_) {
        // Reserve headroom for full --ctx KV growth + forward graphs so disjoint mode never needs cache_.shrink().
        const int extra_ctx = std::max(0, opt.max_ctx - kCtxBaseline);
        const size_t kv_extra = (size_t) extra_ctx * kv_cell_bytes * (size_t) std::max(1, opt.slots);
        const size_t graph_headroom = 512ull << 20;
        const size_t hold = kv_extra + graph_headroom;
        avail = avail > hold ? avail - hold : 0;
    }
    size_t budget = avail;
    if (opt.expert_cache_gib >= 0) budget = std::min(budget, (size_t) (opt.expert_cache_gib * 1073741824.0));
    if (opt.prefill_chunk > 0) {
        // the expert stage kept between prompts (two of them) depends on how many experts each layer leaves
        // outside the cache: iterate to a fixed point
        const size_t small = (size_t) opt_.stage_small_mib << 20;
        for (int it = 0; it < 6; ++it) {
            const auto slots = ExpertCache::plan(model_, *store_, budget, rank, l0_, l1_);
            size_t need = 0;
            for (int il = l0_; il < l1_; ++il)
                need = std::max(need, (size_t) (c.n_expert - slots[il]) * store_->blob_bytes(il));
            need = vmem_round(std::min(need, small));
            const size_t want = avail > 2 * need ? avail - 2 * need : 0;
            const size_t nb = opt.expert_cache_gib >= 0 ? std::min(want, (size_t) (opt.expert_cache_gib * 1073741824.0)) : want;
            if (nb == budget) break;
            budget = nb;
        }
    }
    cache_.init(model_, *store_, budget, rank, st_, opt.verbose, &budget_, l0_, l1_, cold_store_);
    cache_ready_ = true;
    if (opt.prefill_chunk > 0) {
        prefill_staging_alloc();
        if (opt.verbose)
            fprintf(stderr, "bnk: prompt path: chunks of %d / %d / %d tokens (short turns / prompts / long prompts), "
                            "%.2f / %.2f / %.2f GiB of buffers, 2 x %.2f GiB of expert staging between prompts (more borrowed "
                            "for long ones)\n",
                    pf_small_, pf_base_, pf_big_, prefill_arena_bytes(pf_small_) / 1073741824.0,
                    prefill_arena_bytes(pf_base_) / 1073741824.0, prefill_arena_bytes(pf_big_) / 1073741824.0,
                    pf_.stage_bytes / 1073741824.0);
    }
    reset_here();
    // every slot's snapshot buffers pinned now: pinning one during a request cost its turn ~60 ms per GPU. The
    // drafter's input row is part of a snapshot, so it exists from the start (else the size would change later)
    if (mtp_.loaded())
        for (auto & q : seqs_)
            if (!q->mtp_R) CUDA_CHECK(cudaMalloc(&q->mtp_R, (size_t) c.hc_dim() * 4));
    const size_t ck = state_floats() * 4;
    for (auto & q : seqs_)
        while ((int) q->ckpts.size() < kMaxCheckpoints) {
            q->ckpts.emplace_back();
            q->ckpts.back().host = ck_alloc();
        }
    if (opt.verbose)
        fprintf(stderr, "bnk: layers %d-%d: snapshots %d x %d slots x %.0f MiB pinned\n", l0_, l1_ - 1, kMaxCheckpoints,
                (int) seqs_.size(), ck / 1048576.0);
}

// Bench support (bnk-bench): rebuild only the per-conversation KV state for a new kv-type, keeping the
// loaded weights resident. Every stage reallocates its seqs (plane sizes follow kv_mode() in alloc_seq);
// forward and commit graphs embed the old seq buffers, so they are destroyed with the seqs.
void Engine::switch_kv_mode_realloc(int mode) {
    drop_parked_all();
    opt_.kv_mode = mode;
    opt_.kv8 = false;
    kv_set_mode(mode);
    for (Engine * s = this; s; s = s->next_.get()) {
        DeviceScope ds(s->dev_);
        CUDA_CHECK(cudaDeviceSynchronize());   // every stream (commit/side/la workers' enqueued work included): checkpoint copies and commit graphs may still reference the seqs being freed
        const int nslots = std::max(1, (int) s->seqs_.size());
        for (auto & q : s->seqs_) {
            for (auto & k : q->ckpts) s->ck_free(k.host);
            for (auto & gl : q->commit_graphs) for (auto & gm : gl) for (auto & g : gm) if (g) cudaGraphExecDestroy(g);
        }
        s->seqs_.clear();
        for (auto & kv : s->fwd_graphs_) if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        s->fwd_graphs_.clear();
        if (kv_bnkv()) {
            const Config & c = s->model_.cfg;
            const int W = kMaxWindow;
            s->bnkv_sc_buf_.alloc(bnkv_scratch_bytes(W, c.n_head, c.n_head_kv, c.head_dim, s->opt_.max_ctx, kv_bnkv_zh()));
            bnkv_scratch_bind(s->bnkv_sc_, s->bnkv_sc_buf_.p, W, c.n_head, c.n_head_kv, c.head_dim, s->opt_.max_ctx, kv_bnkv_zh());
        }
        for (int i = 0; i < nslots; ++i) {
            s->seqs_.push_back(std::make_unique<Seq>());
            s->alloc_seq(*s->seqs_.back());
        }
        s->cur_ = s->seqs_[0].get();
        s->cur_->used = true;
        // the prompt arena was reserved at load for the first mode's carve; bnkv carves more (staged-prefill
        // tiles), so re-reserve at the new mode's size and force a re-carve on the next prefill
        if (s->opt_.prefill_chunk > 0) {
            s->pf_arena_.shrink_to(0);
            s->pf_arena_.reserve(s->prefill_arena_bytes(s->pf_big_), &s->budget_, "prompt buffers", true, vmem_bulk_piece());
            s->pf_max_ = 0;
        }
    }
}

void Engine::alloc_seq(Seq & q) {
    const Config & c = model_.cfg;
    const int W = kMaxWindow, C = c.conv_channels(), HC = c.hc_dim();
    if (mrope_) {
        std::vector<int32_t> id((size_t) opt_.max_ctx * 3);
        for (size_t i = 0; i < id.size(); ++i) id[i] = (int32_t) (i / 3);
        q.rpos.alloc(id.size());
        CUDA_CHECK(cudaMemcpy(q.rpos.p, id.data(), id.size() * 4, cudaMemcpyHostToDevice));
        q.rpos_plain = true;
    }
    q.conv_buf.resize(n_state_);
    q.ssm_state.resize(n_state_);
    q.kraw.resize(n_state_);
    q.pooled.resize(n_state_);
    q.kc.resize(n_state_);
    q.vc.resize(n_state_);
    q.kv_k = std::vector<ElasticBuf>(n_state_);
    q.kv_v = std::vector<ElasticBuf>(n_state_);
    q.kv_k_qh = std::vector<ElasticBuf>(n_state_);
    q.kv_v_qh = std::vector<ElasticBuf>(n_state_);
    q.kv_k_sc = std::vector<ElasticBuf>(n_state_);
    q.kv_v_sc = std::vector<ElasticBuf>(n_state_);
    q.kv_raw = std::vector<ElasticBuf>(n_state_);
    q.kv_pool = std::vector<ElasticBuf>(n_state_);
    if (kv_bnkv()) {
        q.bnkv_mu_k.resize(n_state_);
        q.bnkv_mu_v.resize(n_state_);
        q.bnkv_cache_k.resize(n_state_);
        q.bnkv_cache_v.resize(n_state_);
        q.bnkv_cache_tag.resize(n_state_);
        q.bnkv_cache_stamp.resize(n_state_);
        q.bnkv_host_k.assign(n_state_, nullptr);
        q.bnkv_host_v.assign(n_state_, nullptr);
        q.bnkv.resize(n_state_);
    }
    for (int s : states_) {
        const int il = phys_[s];
        if (c.is_attn(il)) {
            if (kv_bnkv()) {
                const int Hkv = c.n_head_kv, D = c.head_dim;
                const bool zh = kv_bnkv_zh();
                const int cache_cap = bnkv_mode_cache_cap(kv_mode());
                const size_t cache_h = bnkv_mode_cache_halves(kv_mode(), Hkv, D);
                const size_t hb = bnkv_mode_host_bytes(kv_mode(), opt_.max_ctx, Hkv, D);
                const size_t kq_b = (size_t) opt_.max_ctx * bnkv_mode_k_row_bytes(kv_mode(), Hkv, D);
                const size_t vq_b = (size_t) opt_.max_ctx * bnkv_mode_v_row_bytes(kv_mode(), Hkv, D);
                const size_t kqh_b = (size_t) opt_.max_ctx * bnkv_mode_kqh_row_bytes(kv_mode(), Hkv, D);
                const size_t vqh_b = (size_t) opt_.max_ctx * bnkv_mode_vqh_row_bytes(kv_mode(), Hkv, D);
                const size_t sc_b = (size_t) opt_.max_ctx * Hkv * sizeof(half);
                q.kv_k[s].reserve(kq_b, &budget_, "bnkv K4");
                q.kv_v[s].reserve(vq_b, &budget_, "bnkv V4");
                if (zh) {
                    q.kv_k_qh[s].reserve(kqh_b, &budget_, "bnkv Kqh");
                    q.kv_v_qh[s].reserve(vqh_b, &budget_, "bnkv Vqh");
                }
                q.kv_k_sc[s].reserve(sc_b, &budget_, "bnkv Ksc");
                q.kv_v_sc[s].reserve(sc_b, &budget_, "bnkv Vsc");
                q.bnkv_mu_k[s].alloc((size_t) (zh ? 2 : 1) * Hkv * D);
                q.bnkv_mu_v[s].alloc((size_t) (zh ? 2 : 1) * Hkv * D);
                q.bnkv_cache_k[s].alloc(cache_h);
                q.bnkv_cache_v[s].alloc(cache_h);
                q.bnkv_cache_tag[s].alloc((size_t) Hkv * cache_cap);
                q.bnkv_cache_stamp[s].alloc((size_t) Hkv * cache_cap);
                if (hb > 0) {
                    CUDA_CHECK(cudaHostAlloc((void **) &q.bnkv_host_k[s], hb, cudaHostAllocMapped | cudaHostAllocPortable));
                    CUDA_CHECK(cudaHostAlloc((void **) &q.bnkv_host_v[s], hb, cudaHostAllocMapped | cudaHostAllocPortable));
                }
                BnkvLayerBuf & lb = q.bnkv[s];
                lb.k_q4 = q.kv_k[s].as<uint8_t>();
                lb.v_q4 = q.kv_v[s].as<uint8_t>();
                lb.k_qh = zh ? q.kv_k_qh[s].as<uint8_t>() : nullptr;
                lb.v_qh = zh ? q.kv_v_qh[s].as<uint8_t>() : nullptr;
                lb.k_sc = q.kv_k_sc[s].as<half>();
                lb.v_sc = q.kv_v_sc[s].as<half>();
                lb.mu_k = q.bnkv_mu_k[s].p;
                lb.mu_v = q.bnkv_mu_v[s].p;
                lb.bw_k = zh ? (q.bnkv_mu_k[s].p + (size_t) Hkv * D) : nullptr;
                lb.bw_v = zh ? (q.bnkv_mu_v[s].p + (size_t) Hkv * D) : nullptr;
                lb.cache_tag = q.bnkv_cache_tag[s].p;
                lb.cache_stamp = q.bnkv_cache_stamp[s].p;
                lb.cache_cap = cache_cap;
                lb.cache_cold_sets = bnkv_mode_cold_sets(kv_mode());
                lb.format = bnkv_mode_format(kv_mode());
                bnkv_bind_ultra_ptrs(lb, kv_mode(), opt_.max_ctx, Hkv, D, q.bnkv_cache_k[s].p, q.bnkv_cache_v[s].p,
                                     q.bnkv_host_k[s], q.bnkv_host_v[s]);
                lb.mu_frozen = false;
                bnkv_layer_reset(lb, Hkv, D, st_);
            } else {
                // address space for the whole context; VRAM is mapped as the conversation grows (ensure_ctx)
                const size_t kv = (size_t) opt_.max_ctx * c.n_head_kv * kv_row_halves(c.head_dim);
                q.kv_k[s].reserve(kv * sizeof(half), &budget_, "KV cache");
                q.kv_v[s].reserve(kv * sizeof(half), &budget_, "KV cache");
                q.kc[s].view(q.kv_k[s].as<half>(), kv);
                q.vc[s].view(q.kv_v[s].as<half>(), kv);
            }
            if (model_.layers[il].idx_q.valid() && c.compress_ratio[il] > 0 && !getenv("BNK_NO_QSA")) {
                const size_t nraw = (size_t) opt_.max_ctx * c.idx_dim;
                const size_t npool = (size_t) (opt_.max_ctx / c.compress_ratio[il] + 1) * c.idx_dim;
                q.kv_raw[s].reserve(nraw * sizeof(half), &budget_, "indexer keys");
                q.kv_pool[s].reserve(npool * sizeof(float), &budget_, "indexer keys");
                q.kraw[s].view(q.kv_raw[s].as<half>(), nraw);
                q.pooled[s].view(q.kv_pool[s].as<float>(), npool);
            }
        } else {
            q.conv_buf[s].alloc((size_t) (c.ssm_conv - 1 + W) * C);
            q.ssm_state[s].alloc((size_t) c.ssm_vheads * c.ssm_state * c.ssm_state);
        }
    }
    if (c.ple_layer >= 0 && owns(c.ple_layer)) q.ple_hist.alloc((size_t) ((c.ple_conv - 1) * c.ple_ngram + W) * HC);
    // lookahead shadows (every non-tail stage of a pipeline so 3+ GPU pipelines can speculate 2 stages ahead)
    static const bool la = !getenv("BNK_LOOKAHEAD") || atoi(getenv("BNK_LOOKAHEAD")) != 0;
    if (la && !last_) {
        q.ssm_shadow.resize(n_state_);
        q.conv_shadow.resize(n_state_);
        for (int s : states_)
            if (!c.is_attn(phys_[s])) {
                q.conv_shadow[s].alloc(q.conv_buf[s].n);
                q.ssm_shadow[s].alloc(q.ssm_state[s].n);
            }
        if (q.ple_hist.p) q.ple_shadow.alloc(q.ple_hist.n);
        max_fwd_graphs_ = getenv("BNK_FWD_GRAPHS") ? atoi(getenv("BNK_FWD_GRAPHS")) : 48;
    }
}

void Engine::use(Seq * q) {
    cur_ = q;
    for (size_t i = 0; i < seqs_.size(); ++i)
        if (seqs_[i].get() == q && mtp_.loaded()) mtp_.select((int) i);
}

int Engine::current_slot() const {
    for (size_t i = 0; i < seqs_.size(); ++i)
        if (seqs_[i].get() == cur_) return (int) i;
    return -1;
}

void Engine::select(int slot) {
    for (Engine * s = this; s; s = s->next_.get()) s->select_here(slot);
}

void Engine::select_here(int slot) {
    DeviceScope ds(dev_);
    if (slot < 0 || slot >= (int) seqs_.size()) throw std::runtime_error("select: no slot " + std::to_string(slot));
    // no join: switching touches nothing on the GPU, and whatever does (forward, prefill, snapshots ...) joins
    use(seqs_[slot].get());
    if (!cur_->used) {   // first use: an empty conversation with the baseline context
        cur_->used = true;
        reset_here();
    }
}

// KV cells [0, cells) backed by VRAM, in steps of kCtxStep cells; the expert cache gives the bytes up.
void Engine::ensure_ctx(int cells) {
    for (Engine * s = this; s; s = s->next_.get()) s->ensure_ctx_here(cells);
}

void Engine::ensure_ctx_here(int cells) {
    DeviceScope ds(dev_);
    cells = std::min(opt_.max_ctx, (cells + kCtxStep - 1) / kCtxStep * kCtxStep);
    if (cells <= cur_->ctx_mapped) return;
    map_ctx(cells);
}

void Engine::map_ctx(int cells) {
    const Config & c = model_.cfg;
    const bool grow = cells > cur_->ctx_mapped;
    if (grow) {
        // one reclaim for everything below (each buffer asking on its own would shrink the cache ~50 times)
        size_t need = 0;
        auto add = [&](const ElasticBuf & b, size_t bytes) {
            if (b.reserved()) need += vmem_round(std::min(bytes, b.reserved())) - std::min(vmem_round(std::min(bytes, b.reserved())), b.mapped());
        };
        for (int il = 0; il < n_state_; ++il) {   // (il: a state slot)
            if (kv_bnkv()) {
                const size_t kq = (size_t) cells * bnkv_mode_k_row_bytes(kv_mode(), c.n_head_kv, c.head_dim);
                const size_t vq = (size_t) cells * bnkv_mode_v_row_bytes(kv_mode(), c.n_head_kv, c.head_dim);
                const size_t kqh = (size_t) cells * bnkv_mode_kqh_row_bytes(kv_mode(), c.n_head_kv, c.head_dim);
                const size_t vqh = (size_t) cells * bnkv_mode_vqh_row_bytes(kv_mode(), c.n_head_kv, c.head_dim);
                const size_t sc = (size_t) cells * c.n_head_kv * sizeof(half);
                add(cur_->kv_k[il], kq);
                add(cur_->kv_v[il], vq);
                if (kv_bnkv_zh()) {
                    add(cur_->kv_k_qh[il], kqh);
                    add(cur_->kv_v_qh[il], vqh);
                }
                add(cur_->kv_k_sc[il], sc);
                add(cur_->kv_v_sc[il], sc);
            } else {
                const size_t kv = (size_t) cells * c.n_head_kv * kv_row_halves(c.head_dim) * sizeof(half);
                add(cur_->kv_k[il], kv);
                add(cur_->kv_v[il], kv);
            }
            if (cur_->kv_raw[il].reserved()) {
                add(cur_->kv_raw[il], (size_t) cells * c.idx_dim * sizeof(half));
                add(cur_->kv_pool[il], (size_t) (cells / c.compress_ratio[phys_[il]] + 1) * c.idx_dim * sizeof(float));
            }
        }
        if (mtp_.loaded()) need += mtp_.ctx_bytes_needed(cells);
        if (!budget_.make_room(need) && !evict_idle(need))
            throw std::runtime_error("not enough VRAM for a context of " + std::to_string(cells) + " (" + budget_.describe() + ")");
    }
    for (int il = 0; il < n_state_; ++il) {   // (il: a state slot)
        if (!cur_->kv_k[il].reserved()) continue;
        if (kv_bnkv()) {
            const size_t kq = (size_t) cells * bnkv_mode_k_row_bytes(kv_mode(), c.n_head_kv, c.head_dim);
            const size_t vq = (size_t) cells * bnkv_mode_v_row_bytes(kv_mode(), c.n_head_kv, c.head_dim);
            const size_t kqh = (size_t) cells * bnkv_mode_kqh_row_bytes(kv_mode(), c.n_head_kv, c.head_dim);
            const size_t vqh = (size_t) cells * bnkv_mode_vqh_row_bytes(kv_mode(), c.n_head_kv, c.head_dim);
            const size_t sc = (size_t) cells * c.n_head_kv * sizeof(half);
            if (grow) {
                cur_->kv_k[il].ensure(kq); cur_->kv_v[il].ensure(vq);
                if (kv_bnkv_zh()) { cur_->kv_k_qh[il].ensure(kqh); cur_->kv_v_qh[il].ensure(vqh); }
                cur_->kv_k_sc[il].ensure(sc); cur_->kv_v_sc[il].ensure(sc);
            } else {
                cur_->kv_k[il].shrink_to(kq); cur_->kv_v[il].shrink_to(vq);
                if (kv_bnkv_zh()) { cur_->kv_k_qh[il].shrink_to(kqh); cur_->kv_v_qh[il].shrink_to(vqh); }
                cur_->kv_k_sc[il].shrink_to(sc); cur_->kv_v_sc[il].shrink_to(sc);
            }
        } else {
            const size_t kv = (size_t) cells * c.n_head_kv * kv_row_halves(c.head_dim) * sizeof(half);
            if (grow) {
                cur_->kv_k[il].ensure(kv);
                cur_->kv_v[il].ensure(kv);
            } else {
                cur_->kv_k[il].shrink_to(kv);
                cur_->kv_v[il].shrink_to(kv);
            }
        }
        if (cur_->kv_raw[il].reserved()) {
            const size_t raw = (size_t) cells * c.idx_dim * sizeof(half);
            const size_t pool = (size_t) (cells / c.compress_ratio[phys_[il]] + 1) * c.idx_dim * sizeof(float);
            if (grow) {
                cur_->kv_raw[il].ensure(raw);
                cur_->kv_pool[il].ensure(pool);
            } else {
                cur_->kv_raw[il].shrink_to(raw);
                cur_->kv_pool[il].shrink_to(pool);
            }
        }
    }
    if (mtp_.loaded()) {
        if (grow) mtp_.ensure_ctx(cells);
        else mtp_.release_ctx(cells);
    }
    cur_->ctx_mapped = cells;
}

// After a prompt: the prompt buffers go back to their baseline, the context keeps what it uses (plus a step),
// and the expert tier takes the free bytes back.
void Engine::rebalance() {
    for (Engine * s = this; s; s = s->next_.get()) s->rebalance_here();
}

void Engine::rebalance_here() {
    DeviceScope ds(dev_);
    const double b0 = now_ms();
    budget_.begin_pool();   // the buffers' pieces go straight back into the cache's slots
    if (pf_base_ > 0) {
        prefill_layout(pf_small_);
        prefill_staging_shrink();
    }
    const double b1 = now_ms();
    // a window's worth past the position, as ensure_ctx keeps: the first drafts (Generator::start) write the
    // drafter's K/V at pos, pos + 1 ... before any forward maps more (one cell of headroom wrote past the mapping)
    const int keep = std::min(opt_.max_ctx, std::max(kCtxBaseline, (pos() + kMaxWindow + kCtxStep - 1) / kCtxStep * kCtxStep));
    if (keep < cur_->ctx_mapped) map_ctx(keep);
    const size_t slack = 64ull << 20;
    budget_.make_room(0);   // re-syncs with the driver; VRAM taken outside the budget since then leaves the cache
    size_t room = budget_.free() > slack ? budget_.free() - slack : 0;
    if (opt_.expert_cache_gib >= 0) {   // a configured cache size is a cap, also when growing back
        const size_t cap = (size_t) (opt_.expert_cache_gib * 1073741824.0);
        room = std::min(room, cap > cache_.bytes() ? cap - cache_.bytes() : 0);
    }
    // BNK_GROW_ASYNC=0: fill the slots before returning (the turn waits ~0.3 s a GiB); by default they are filled a
    // batch per decode forward (Engine::forward, fill_empty)
    // a static cache (--adapt-every 0, the exactness tools' setting) keeps the synchronous fill: its residency then depends
    // only on the requests, not on how many decode forwards ran since
    static const bool grow_async = env_int("BNK_GROW_ASYNC", 1) != 0 && opt_.adapt_every > 0;
    const double b2 = now_ms();
    if (!disjoint_experts_ && room > 0) {
        if (grow_async) cache_.grow_async(room, st_);
        else cache_.grow(room, st_);
    }
    budget_.drain_pool();
    char d[96];
    snprintf(d, sizeof d, "%sGPU %d: buffers %.0f, context+sync %.0f, cache %.0f", head_ == this ? "" : "; ", dev_, b1 - b0, b2 - b1,
             now_ms() - b2);
    head_->rebalance_detail_ = (head_ == this ? std::string() : head_->rebalance_detail_) + d;
}

int Engine::checkpoints() const {
    int n = 0;
    for (const auto & k : cur_->ckpts) n += k.pos >= 0;
    return n;
}

void Engine::checkpoint() {
    for (Engine * s = this; s; s = s->next_.get()) s->checkpoint_here();
}

void Engine::checkpoint_here() {
    DeviceScope ds(dev_);
    join_commit_here();
    const int p = pos();
    if (p == 0) return;
    for (auto & k : cur_->ckpts)
        if (k.pos == p) { k.age = ++ckpt_age_; return; }
    Checkpoint * slot = nullptr;
    for (auto & k : cur_->ckpts)
        if (k.pos < 0) { slot = &k; break; }
    if (!slot && (int) cur_->ckpts.size() < kMaxCheckpoints) {
        cur_->ckpts.emplace_back();
        slot = &cur_->ckpts.back();
        slot->host = ck_take();
    }
    if (!slot)  // the least recently used one goes
        slot = &*std::min_element(cur_->ckpts.begin(), cur_->ckpts.end(), [](const Checkpoint & a, const Checkpoint & b) { return a.age < b.age; });
    size_t off = 0;
    each_state([&](float * d, size_t n) {
        CUDA_CHECK(cudaMemcpyAsync(slot->host + off, d, n * 4, cudaMemcpyDeviceToHost, st_));
        off += n;
    });
    CUDA_CHECK(cudaStreamSynchronize(st_));
    slot->pos = p;
    slot->mtp_cell = cur_->mtp_cell;
    slot->age = ++ckpt_age_;
}

int Engine::rollback(int max_pos) {
    const int r = rollback_here(max_pos);
    for (Engine * s = next_.get(); s; s = s->next_.get())
        if (s->rollback_here(max_pos) != r) throw std::runtime_error("rollback: the pipeline stages disagree");
    return r;
}

int Engine::rollback_here(int max_pos) {
    DeviceScope ds(dev_);
    join_commit_here();
    Checkpoint * best = nullptr;
    for (auto & k : cur_->ckpts)
        if (k.pos >= 0 && k.pos <= max_pos && k.pos <= pos() && (!best || k.pos > best->pos)) best = &k;
    if (!best) return -1;
    size_t off = 0;
    each_state([&](float * d, size_t n) {
        CUDA_CHECK(cudaMemcpyAsync(d, best->host + off, n * 4, cudaMemcpyHostToDevice, st_));
        off += n;
    });
    if (kv_bnkv()) {
        const Config & c = model_.cfg;
        for (int s : states_)
            if (c.is_attn(phys_[s]) && cur_->bnkv[s].k_q4) bnkv_cache_reset(cur_->bnkv[s], c.n_head_kv, st_);
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    cur_->history.resize(best->pos);
    cur_->mtp_cell = best->mtp_cell;
    best->age = ++ckpt_age_;
    for (auto & k : cur_->ckpts)  // snapshots past the cut describe a history that is gone
        if (k.pos > best->pos) k.pos = -1;
    return best->pos;
}

void Engine::reset() {
    for (Engine * s = this; s; s = s->next_.get()) s->reset_here();
}

uint64_t Engine::ablit_tag_for(float alpha) const {
    if (alpha == 0.f) return 0;
    uint32_t bits = 0;
    memcpy(&bits, &alpha, sizeof(bits));
    return (ablit_info_.generation << 32) | (uint64_t) bits;
}

void Engine::drop_ablit_graphs_here() {
    DeviceScope ds(dev_);
    for (auto it = fwd_graphs_.begin(); it != fwd_graphs_.end();) {
        if (it->second.has_ablit) {
            if (it->second.exec) cudaGraphExecDestroy(it->second.exec);
            it = fwd_graphs_.erase(it);
        } else {
            ++it;
        }
    }
}

EngineApi::AblitInfo Engine::load_ablit(const std::string & path) {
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
    const Config & c = model_.cfg;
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
    // verify finite and unit-normalize each direction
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
    for (Engine * s = this; s; s = s->next_.get()) s->load_ablit_here(info, (int) n_vecs, vecs);
    if (opt_.verbose)
        fprintf(stderr, "bnk: abliteration hot-loaded from %s (layers %d-%d, %s, default alpha %.3f, %.1f KiB/GPU)\n",
                path.c_str(), info.layer_lo, info.layer_hi, n_vecs == 1 ? "shared dir" : "per-layer dirs",
                info.default_alpha, (vecs.size() * sizeof(float)) / 1024.0);
    return info;
}

void Engine::load_ablit_here(const AblitInfo & info, int n_vecs, const std::vector<float> & vecs) {
    DeviceScope ds(dev_);
    join_commit_here();
    CUDA_CHECK(cudaStreamSynchronize(st_));
    drop_ablit_graphs_here();
    ablit_vecs_.alloc(vecs.size());
    CUDA_CHECK(cudaMemcpy(ablit_vecs_.p, vecs.data(), vecs.size() * sizeof(float), cudaMemcpyHostToDevice));
    ablit_info_ = info;
    ablit_n_vecs_ = n_vecs;
    // drop any stale parked conversations from a previous abliteration (regular conversations stay untouched)
    for (size_t i = parked_.size(); i-- > 0;)
        if (parked_[i].ablit_tag != 0) drop_parked(i);
    // clear any idle slot holding a stale abliteration generation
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

void Engine::unload_ablit() {
    join_commit();
    const bool was = ablit_info_.loaded;
    for (Engine * s = this; s; s = s->next_.get()) s->unload_ablit_here();
    if (was && opt_.verbose) fprintf(stderr, "bnk: abliteration unloaded (regular model active)\n");
}

void Engine::unload_ablit_here() {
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

void Engine::set_slot_ablit(float alpha) {
    if (alpha != 0.f && !ablit_info_.loaded)
        throw std::runtime_error("abliteration vector is not loaded");
    const uint64_t tag = ablit_tag_for(alpha);
    for (Engine * s = this; s; s = s->next_.get()) s->set_slot_ablit_here(alpha, tag);
}

void Engine::set_slot_ablit_here(float alpha, uint64_t tag) {
    cur_->ablit_alpha = alpha;
    cur_->ablit_tag = tag;
}

void Engine::reset_here() {
    DeviceScope ds(dev_);
    join_commit_here();
    const Config & c = model_.cfg;
    cur_->history.clear();
    cur_->pending_T = 0;   // a half-done lookahead window dies with the conversation
    cur_->spec_T = 0;
    cur_->spec_lane = -1;
    for (auto & k : cur_->ckpts) k.pos = -1;
    cur_->mtp_cell = -1;
    for (int s : states_) {
        if (!c.is_attn(phys_[s])) {
            CUDA_CHECK(cudaMemsetAsync(cur_->conv_buf[s].p, 0, cur_->conv_buf[s].n * 4, st_));
            CUDA_CHECK(cudaMemsetAsync(cur_->ssm_state[s].p, 0, cur_->ssm_state[s].n * 4, st_));
        } else if (kv_bnkv()) {
            cur_->bnkv[s].mu_frozen = false;
            bnkv_layer_reset(cur_->bnkv[s], c.n_head_kv, c.head_dim, st_);
        }
    }
    if (cur_->ple_hist.p) CUDA_CHECK(cudaMemsetAsync(cur_->ple_hist.p, 0, cur_->ple_hist.n * 4, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    // a new conversation: the context's VRAM back to its baseline (the cache takes it at the next rebalance)
    if (cur_->ctx_mapped > kCtxBaseline) map_ctx(std::min(opt_.max_ctx, kCtxBaseline));
}

void Engine::save_counts() {
    for (Engine * s = this; s; s = s->next_.get()) s->save_counts_here();
    // the warm start: what every stage holds in VRAM now, for the next load (expert_cache.h warm_ranking)
    if (opt_.counts_out.empty()) return;
    Ranking res;
    for (const Engine * s = this; s; s = s->next_.get()) {
        const Ranking r = s->cache_.resident_ranking();
        res.insert(res.end(), r.begin(), r.end());
    }
    if (!res.empty()) save_resident(resident_path(opt_.counts_out), res, model_.cfg.n_layer, model_.cfg.n_expert);
}

void Engine::save_counts_here() {
    // the device counters are cumulative for the session; the file gets this session's total added (each stage
    // counts its own layers only and saves after the one before, so every stage adds its part)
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

// xn = norm(res); mixed = mean(xn * sigmoid(up(silu(down(xn)/hc)))); inj = inject(xn)
void Engine::hc_pre(const HcWeights & w, int T, bool want_inject) {
    const Config & c = model_.cfg;
    const int E = c.n_embd, HC = c.hc_dim();
    // the norm quantizes its output for down / inject in the same pass (BNK_FUSE_QUANT=0: separately)
    static const bool fuse = !getenv("BNK_FUSE_QUANT") || atoi(getenv("BNK_FUSE_QUANT")) != 0;
    // a pending hc_combine (the previous block's output into res_) goes into the same pass when fused
    const float * pend = pend_out_;
    pend_out_ = nullptr;
    if (fuse && (!is_float_format(w.down.type) || (want_inject && !is_float_format(w.inject.type)))) {
        hc_norm_q(res_, F(w.norm), xn_, T, c.hc, E, c.rms_eps, act_, st_, pend, inj_);
    } else if (fuse && pend) {
        hc_norm_comb(res_, F(w.norm), xn_, T, c.hc, E, c.rms_eps, st_, pend, inj_);
        if (!is_float_format(w.down.type) || (want_inject && !is_float_format(w.inject.type)))
            quantize_act(xn_, HC, T, HC, act_, st_);
    } else {
        if (pend) hc_combine(res_, pend, inj_, T, c.hc, E, st_);
        hc_norm(res_, F(w.norm), xn_, T, c.hc, E, c.rms_eps, st_);
        if (!is_float_format(w.down.type) || (want_inject && !is_float_format(w.inject.type)))
            quantize_act(xn_, HC, T, HC, act_, st_);
    }
    // the inject projection: stacked under down (one launch, the rows from hc_rank on into inj_), else beside
    // down -> up -> mix on a side stream (only when up does not quantize into act_, which inject reads)
    const bool stacked = want_inject && w.down_inject.valid();
    const bool side = want_inject && !stacked && is_float_format(w.up.type);
    if (side) gemv_q(w.inject, act_, xn_, HC, T, inj_, c.hc, fork(1));
    if (stacked) gemv_q(w.down_inject, act_, xn_, HC, T, lo_, c.hc_rank, st_, GemvSplit{c.hc_rank, inj_, c.hc});
    else gemv_q(w.down, act_, xn_, HC, T, lo_, c.hc_rank, st_);
    if (want_inject && !side && !stacked) gemv_q(w.inject, act_, xn_, HC, T, inj_, c.hc, st_);
    // silu(lo / hc) inside the quantization pass of w.up's input (one launch instead of two)
    if (!is_float_format(w.up.type) && !use_ref_gemv()) {
        quantize_act_silu(lo_, 1.f / c.hc, c.hc_rank, T, c.hc_rank, act_, st_);
        gemv(w.up, &act_, nullptr, 0, T, gpre_, HC, false, st_);
    } else {
        silu_scale(lo_, (int64_t) T * c.hc_rank, 1.f / c.hc, st_);
        gemv_auto(w.up, lo_, c.hc_rank, T, gpre_, HC, false, act_, st_);
    }
    // mixed and its quantization (mixact_, for the attention / DeltaNet / MoE that follow) in one pass
    if (fuse) {
        hc_mix_q(xn_, gpre_, mixed_, T, c.hc, E, mixact_, st_);
        mix_quantized_ = true;
    } else {
        hc_mix(xn_, gpre_, mixed_, T, c.hc, E, st_);
    }
    if (side) join(1);
}

// host side: the n-gram hash rows of the window, gathered into pinned memory the graph reads
void Engine::ple_gather() {
    const Config & c = model_.cfg;
    if (c.ple_layer < 0 || !owns(c.ple_layer)) return;
    const double t0 = now_ms();
    const int ph = c.ple_heads();
    const TensorRef & tab = *model_.ple_table;
    const size_t rb = tab.row_bytes();
    for (const Win & w : wins_)
    for (int tw = 0; tw < w.T; ++tw) {
        const int p = w.pos0 + tw, t = w.r0 + tw;
        const std::vector<int32_t> & hist = w.q->history;
        int64_t ctx[8];
        ctx[0] = vocab_id(hist[p]);
        bool cut = false;
        for (int s = 1; s < c.ple_ngram; ++s) {
            const int q = p - s;
            const int64_t tok = (cut || q < 0) ? -1 : vocab_id(hist[q]);
            cut = cut || tok < 0 || tok == c.ple_eos;
            ctx[s] = cut ? c.ple_eos : tok;
        }
        for (int n = 2; n <= c.ple_ngram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * c.ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * c.ple_mult[j];
            for (int g = 0; g < c.ple_heads_per_ngram; ++g) {
                const int h = (n - 2) * c.ple_heads_per_ngram + g;
                const uint64_t row = mixed % c.ple_vocab[h] + c.ple_offset[h];
                memcpy(h_ple_rows_ + ((size_t) t * ph + h) * rb, tab.data + row * rb, rb);
            }
        }
    }
    head_->times.ple_ms += now_ms() - t0;
}

void Engine::ple(int il, int T) {
    const Config & c = model_.cfg;
    const LayerWeights & L = model_.layers[il];
    const int E = c.n_embd, HC = c.hc_dim(), ph = c.ple_heads();
    const TensorRef & tab = *model_.ple_table;
    QMat rows{h_ple_rows_, (int) tab.type, (int64_t) T * ph, tab.ne[0], tab.row_bytes()};
    rows.scale = model_.ple_scale;
    dequant_rows(rows, 0, (int64_t) T * ph, ple_emb_, st_);
    const int D = ph * c.ple_dim;
    if (!is_float_format(L.ple_key.type)) quantize_act(ple_emb_, D, T, D, act_, st_);
    dbg(st_, il, "ple_emb", ple_emb_.p, (size_t) T * D);
    gemv_q(L.ple_key, act_, ple_emb_, D, T, ple_key_, HC, st_);
    gemv_q(L.ple_value, act_, ple_emb_, D, T, ple_val_, E, st_);
    dbg(st_, il, "ple_key", ple_key_.p, (size_t) T * HC);
    dbg(st_, il, "ple_val", ple_val_.p, (size_t) T * E);
    const int hist = (c.ple_conv - 1) * c.ple_ngram;
    for (const Win & w : wins_) {
        const size_t o = (size_t) w.r0 * HC;
        ple_gate(ple_key_.p + o, res_.p + o, ple_val_.p + (size_t) w.r0 * E, F(L.ple_norm_key), F(L.ple_norm_query),
                 F(L.ple_norm_conv), ple_gated_.p + o, w.q->ple_hist.p + (size_t) hist * HC, w.T, c.hc, E, c.rms_eps,
                 st_);
        ple_conv_add(res_.p + o, ple_gated_.p + o, w.q->ple_hist, (const half *) L.ple_conv1d.data, w.T, HC,
                     c.ple_conv, c.ple_ngram, st_);
        if (w.commit) shift_rows(w.q->ple_hist, HC, w.T, hist, st_);
    }
    dbg(st_, il, "ple_gated", ple_gated_.p, (size_t) T * HC);
    dbg(st_, il, "ple_res", res_.p, (size_t) T * HC);
}

void Engine::gdn(int il, int T) {
    const Config & c = model_.cfg;
    const LayerWeights & L = model_.layers[il];
    const int E = c.n_embd, C = c.conv_channels(), K = c.ssm_conv, S = c.ssm_state, nv = c.ssm_vheads;
    quantize_mixed(T);
    float * co = gdn_co_[lane_][si_], * gg = gdn_g_[lane_][si_], * gb = gdn_b_[lane_][si_];
    {   // beta / alpha on side stream 0 (needed at gdn_prep); wgate on side stream 1 (needed only at gated_rmsnorm,
        // so it overlaps with gdn_conv + gdn_prep + gdn_recurrence)
        cudaStream_t sb0 = fork(0);
        if (L.ssm_ba.valid()) gemv_mq(L.ssm_ba, mixact_, mixed_, E, T, gb, nv, sb0, GemvSplit{nv, gg, nv});
        else {
            gemv_mq(L.ssm_beta, mixact_, mixed_, E, T, gb, nv, sb0);
            gemv_mq(L.ssm_alpha, mixact_, mixed_, E, T, gg, nv, sb0);
        }
        cudaStream_t sb1 = fork(1);
        gemv_mq(L.wgate, mixact_, mixed_, E, T, z_, nv * S, sb1);
    }
    // the new conv inputs go behind each window's own K-1 history rows (one window: straight there)
    const bool one = wins_.size() == 1;
    float * qkv = one ? wins_[0].q->conv_buf[si_].p + (size_t) (K - 1) * C : conv_out_.p;
    gemv_mq(L.wqkv, mixact_, mixed_, E, T, qkv, C, st_);
    if (!one)
        for (const Win & w : wins_)
            CUDA_CHECK(cudaMemcpyAsync(w.q->conv_buf[si_].p + (size_t) (K - 1) * C, conv_out_.p + (size_t) w.r0 * C,
                                       (size_t) w.T * C * 4, cudaMemcpyDeviceToDevice, st_));
    join(0);
    dbg(st_, il, "hc_mixed_attn", mixed_, (size_t) T * E);
    dbg(st_, il, "linear_attn_qkv_mixed", qkv, (size_t) T * C);
    for (const Win & w : wins_) {
        float * cw = co + (size_t) w.r0 * C, * gw = gg + (size_t) w.r0 * nv, * bw = gb + (size_t) w.r0 * nv;
        gdn_conv_prep(w.q->conv_buf[si_], F(L.ssm_conv1d), cw, w.T, C, K, c.ssm_groups, nv, S, gw, bw, F(L.ssm_dt),
                      F(L.ssm_a), c.rms_eps, st_);
        gdn_recurrence(cw, C, gw, bw, w.q->ssm_state[si_], gdn_o_.p + (size_t) w.r0 * nv * S, w.T, c.ssm_groups, nv,
                       S, w.commit ? w.T : 0, st_);
    }
    join(1);
    dbg(st_, il, "z", z_, (size_t) T * nv * S);
    dbg(st_, il, "conv_output_silu", co, (size_t) T * C);
    dbg(st_, il, "attn_output", gdn_o_, (size_t) T * nv * S);
    // the gated norm inside the quantization pass of ssm_out's input (one launch instead of two)
    if (!is_float_format(L.ssm_out.type) && !use_ref_gemv() && !getenv("BNK_DUMP_DIR") &&
        quantize_gated_norm(gdn_o_, z_, F(L.ssm_norm), T, nv, S, c.rms_eps, act_, st_)) {
        gemv(L.ssm_out, &act_, nullptr, 0, T, out_, E, false, st_);
    } else {
        gated_rmsnorm(gdn_o_, z_, F(L.ssm_norm), gdn_n_, T, nv, S, c.rms_eps, st_);
        dbg(st_, il, "final_output", gdn_n_, (size_t) T * nv * S);
        gemv_auto(L.ssm_out, gdn_n_, nv * S, T, out_, E, false, act_, st_);
    }
    dbg(st_, il, "linear_attn_out", out_, (size_t) T * E);
    for (const Win & w : wins_)
        if (w.commit) shift_rows(w.q->conv_buf[si_], C, w.T, K - 1, st_);
}

// Keep the first c rows of the last verify window: replay the delta rule over them and shift the histories.
// shadow: the pending window applied to the slot's shadow state (a speculative commit) instead of its real one
void Engine::enqueue_commit(int cnt, bool shadow) {
    const Config & c = model_.cfg;
    const int C = c.conv_channels(), K = c.ssm_conv, S = c.ssm_state, nv = c.ssm_vheads;
    const size_t r0 = (size_t) cur_->last_r0;
    for (int s : states_) {
        if (c.is_attn(phys_[s])) continue;
        const int ln = cur_->last_lane;
        gdn_recurrence(gdn_co_[ln][s].p + r0 * C, C, gdn_g_[ln][s].p + r0 * nv, gdn_b_[ln][s].p + r0 * nv,
                       shadow ? cur_->ssm_shadow[s] : cur_->ssm_state[s], nullptr, cnt, c.ssm_groups, nv, S, cnt, st_);
    }
    if (n_gdn_) shift_rows_multi(shadow ? cur_->conv_ptrs_shadow : cur_->conv_ptrs, n_gdn_, C, cnt, K - 1, st_);
    if (cur_->ple_hist.p) shift_rows(shadow ? cur_->ple_shadow : cur_->ple_hist, c.hc_dim(), cnt, (c.ple_conv - 1) * c.ple_ngram, st_);
}

// ---------------------------------------------------------------------------------------------------- lookahead
void Engine::swap_shadow(Seq & q) {
    const Config & c = model_.cfg;
    for (int s : states_)
        if (!c.is_attn(phys_[s])) {
            std::swap(q.ssm_state[s].p, q.ssm_shadow[s].p);
            std::swap(q.conv_buf[s].p, q.conv_shadow[s].p);
        }
    std::swap(q.ple_hist.p, q.ple_shadow.p);
}

// The first stage: the shadow state becomes the real one with the pending window (the one the second stage is
// verifying) committed in full, and the window that would follow is run against it in `lane`, its
// intermediates in that lane's buffers. The real state and the pending window's intermediates stay untouched.
void Engine::spec_begin(Seq * q, const std::vector<int32_t> & tokens, int lane, cudaEvent_t after) {
    DeviceScope ds(dev_);
    join_commit_here();
    const Config & c = model_.cfg;
    if (q != cur_) throw std::runtime_error("lookahead: the speculative window must be the current slot's");
    if (!q->conv_ptrs_shadow.p) {   // the shadow conv buffers' pointer table, once (they never move)
        std::vector<float *> ptrs;
        for (int s : states_)
            if (!c.is_attn(phys_[s])) ptrs.push_back(q->conv_shadow[s].p);
        q->conv_ptrs_shadow.alloc(ptrs.size());
        CUDA_CHECK(cudaMemcpy(q->conv_ptrs_shadow.p, ptrs.data(), ptrs.size() * sizeof(float *), cudaMemcpyHostToDevice));
        if (!q->conv_ptrs.p) {   // commit_here builds the real one lazily too
            ptrs.clear();
            for (int s : states_)
                if (!c.is_attn(phys_[s])) ptrs.push_back(q->conv_buf[s].p);
            n_gdn_ = (int) ptrs.size();
            q->conv_ptrs.alloc(ptrs.size());
            CUDA_CHECK(cudaMemcpy(q->conv_ptrs.p, ptrs.data(), ptrs.size() * sizeof(float *), cudaMemcpyHostToDevice));
        }
    }
    // shadow := real (after the pending window's forward, which wrote the window rows into the conv buffers)
    for (int s : states_)
        if (!c.is_attn(phys_[s])) {
            CUDA_CHECK(cudaMemcpyAsync(q->ssm_shadow[s].p, q->ssm_state[s].p, q->ssm_state[s].n * 4, cudaMemcpyDeviceToDevice, st_));
            CUDA_CHECK(cudaMemcpyAsync(q->conv_shadow[s].p, q->conv_buf[s].p, q->conv_buf[s].n * 4, cudaMemcpyDeviceToDevice, st_));
        }
    if (q->ple_hist.p) CUDA_CHECK(cudaMemcpyAsync(q->ple_shadow.p, q->ple_hist.p, q->ple_hist.n * 4, cudaMemcpyDeviceToDevice, st_));
    enqueue_commit(q->pending_T, true);   // the pending window, every row kept, into the shadow
    // the speculative forward reads the shadow: captured (or run) with the pointers swapped
    swap_shadow(*q);
    try {
        const BatchWin w{current_slot(), tokens.data(), (int) tokens.size(), false};
        fwd_prepare({w}, lane, true);
        fwd_launch(after);
    } catch (...) {
        swap_shadow(*q);
        spec_ = false;
        throw;
    }
    swap_shadow(*q);
}

void Engine::forward_lookahead(const BatchWin & win, int lane, const std::function<int(std::vector<int32_t> &)> & chain,
                               bool stage0_done) {
    if (!lookahead_ok()) throw std::runtime_error("lookahead: needs a multi-stage pipeline with shadows");
    Seq * q = seqs_.at(win.slot).get();
    if (q != cur_) select(win.slot);
    if (q->spec_T) throw std::runtime_error("lookahead: a speculative window is still pending");
    const double t0 = now_ms();
    static const bool dbg = getenv("BNK_LA_DEBUG") != nullptr;
    auto say = [&](const char * what) { if (dbg) fprintf(stderr, "la %7.1f ms: %s (pos %d pending %d spec %d)\n", now_ms() - t0, what, pos(), cur_->pending_T, cur_->spec_T); };
    const int skip = stage0_done ? std::max(1, la_done_stages_) : 0;
    static const bool allow_2stage = !getenv("BNK_LA_2STAGE") || atoi(getenv("BNK_LA_2STAGE")) != 0;
    const bool can_2stage = allow_2stage && next_ && next_->next_ && !next_->seqs_[0]->ssm_shadow.empty() && lookahead_free();
    Engine * s1 = next_.get();
    Engine * s2 = s1 ? s1->next_.get() : nullptr;
    const std::vector<BatchWin> batch{win};
    {
        int idx = 0;
        for (Engine * s = this; s; s = s->next_.get(), ++idx)
            if (idx >= skip) s->fwd_prepare(batch, lane);
    }
    say("prepared");
    {
        int idx = 0;
        cudaEvent_t after = nullptr;
        for (Engine * s = this; s; s = s->next_.get(), ++idx) {
            if (idx < skip) continue;
            s->fwd_launch(after);
            after = s->ev_out_;
        }
    }
    say("launched");
    // the drafter chains ahead on a worker (last GPU's drafter stream), then the later stages' CPU experts
    std::vector<int32_t> spec;
    int nspec = 0;
    std::mutex mu;
    std::condition_variable cv;
    bool chained = false;
    if (!svc_) svc_ = std::make_unique<Worker>();
    if (!la_worker_) la_worker_ = std::make_unique<Worker>();
    static const bool seq_svc = getenv("BNK_LA_SEQ_SVC") != nullptr;
    // When 2-stage lookahead is active and stage 1 is running `win` (skip <= 1), the main thread finishes
    // stage 1 so it can immediately launch stage 1's speculative window behind stage 0; svc_ handles stages >= 2.
    const bool main_finishes_s1 = can_2stage && skip <= 1;
    Engine * svc_from = main_finishes_s1 ? s2 : (skip >= 2 ? s2 : s1);
    if (!seq_svc && svc_from)
        svc_->post([svc_from, &say]() {
            for (Engine * s = svc_from; s; s = s->next_.get()) s->fwd_service();
            say("worker: tail stages serviced");
        });
    la_worker_->post([&]() {
        say("chain: start");
        try {
            nspec = chain(spec);
        } catch (...) {
            nspec = 0;
        }
        say("chain: done");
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
            say("stage 0 serviced");
            fwd_end();   // the first stage's part is done: its rows wait in the hand-off buffer, the window is pending
            say("stage 0 done");
        }
        if (seq_svc && svc_from) for (Engine * s = svc_from; s; s = s->next_.get()) s->fwd_service();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return chained; });
        }
        say("chain received");
        if (nspec >= 2 && nspec <= kMaxWindow && pos() + nspec + kMaxWindow <= opt_.max_ctx) {
            spec.resize(nspec);
            spec_begin(q, spec, 1 - lane, nullptr);
            say("spec stage 0 launched");
            if (!spec_worker_) spec_worker_ = std::make_unique<Worker>();
            spec_inflight_ = true;
            spec_stages_ = 1;
            spec_worker_->post([this]() {
                fwd_service();
                fwd_end();   // records spec_T
                spec_ = false;
            });
        }
        if (main_finishes_s1) {
            s1->fwd_service();
            s1->fwd_end();   // stage 1's part of `win` is done (stage 2 already runs `win` on GPU 2)
            say("stage 1 done");
            if (spec_stages_ == 1) {
                s1->spec_begin(s1->cur_, spec, 1 - lane, ev_out_);
                say("spec stage 1 launched");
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
    if (!seq_svc && svc_from) svc_->wait();
    say("workers joined");
    if (err) {
        spec_join();
        std::rethrow_exception(err);
    }
    for (Engine * s = svc_from; s; s = s->next_.get()) s->fwd_end();
    say("tail stages done");
    times.total_ms += now_ms() - t0;
    times.calls++;
}

void Engine::spec_join() {
    for (Engine * s = this; s && !s->last_; s = s->next_.get()) {
        if (!s->spec_inflight_) continue;
        s->spec_worker_->wait();
        s->spec_inflight_ = false;
    }
}

// The speculation held: the shadow (the pending window committed in full, then the speculative window's inputs)
// is the real state now on every stage that speculated, and the remaining stages commit the window they verified.
void Engine::spec_confirm() {
    spec_join();
    if (spec_stages_ <= 0 || !cur_->spec_T) throw std::runtime_error("lookahead: nothing to confirm");
    const int n_spec = spec_stages_;
    int idx = 0;
    for (Engine * s = this; s; s = s->next_.get(), ++idx) {
        if (idx < n_spec) {
            Seq * q = s->cur_;
            DeviceScope ds(s->dev_);
            s->join_commit_here();
            const Config & c = s->model_.cfg;
            for (int st : s->states_)
                if (!c.is_attn(s->phys_[st])) {
                    CUDA_CHECK(cudaMemcpyAsync(q->ssm_state[st].p, q->ssm_shadow[st].p, q->ssm_state[st].n * 4, cudaMemcpyDeviceToDevice, s->st_));
                    CUDA_CHECK(cudaMemcpyAsync(q->conv_buf[st].p, q->conv_shadow[st].p, q->conv_buf[st].n * 4, cudaMemcpyDeviceToDevice, s->st_));
                }
            if (q->ple_hist.p) CUDA_CHECK(cudaMemcpyAsync(q->ple_hist.p, q->ple_shadow.p, q->ple_hist.n * 4, cudaMemcpyDeviceToDevice, s->st_));
            q->pending_T = q->spec_T;
            q->last_r0 = q->spec_r0;
            q->last_lane = q->spec_lane;
            q->spec_T = 0;
            q->spec_lane = -1;
        } else {
            s->commit_here(s->cur_->pending_T);
        }
    }
    la_done_stages_ = n_spec;
    spec_stages_ = 0;
}

void Engine::spec_abort() {
    spec_join();
    spec_discard();
    for (Engine * s = this; s && !s->last_; s = s->next_.get()) {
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

void Engine::spec_discard() {
    spec_join();
    for (Engine * s = this; s && !s->last_; s = s->next_.get()) {
        Seq * q = s->cur_;
        if (!q->spec_T) continue;
        DeviceScope ds(s->dev_);
        CUDA_CHECK(cudaStreamSynchronize(s->st_));
        q->history.resize(q->history.size() - q->spec_T);   // the speculative tokens; the real state was never touched
        q->spec_T = 0;
        q->spec_lane = -1;
    }
    spec_stages_ = 0;
    la_done_stages_ = 0;
}

void Engine::join_commit() {
    for (Engine * s = this; s; s = s->next_.get()) s->join_commit_here();
}

void Engine::join_commit_here() {
    if (!commit_inflight_) return;
    DeviceScope ds(dev_);
    CUDA_CHECK(cudaStreamWaitEvent(st_, ev_committed_, 0));
    commit_inflight_ = false;
}

void Engine::commit(int cnt) {
    for (Engine * s = this; s; s = s->next_.get()) s->commit_here(cnt);
}

void Engine::commit_here(int cnt) {
    DeviceScope ds(dev_);
    if (!cur_->conv_ptrs.p) {   // the GDN conv buffers never move: their pointer table once, before any capture
        const Config & c = model_.cfg;
        std::vector<float *> ptrs;
        for (int s : states_)
            if (!c.is_attn(phys_[s])) ptrs.push_back(cur_->conv_buf[s].p);
        n_gdn_ = (int) ptrs.size();
        cur_->conv_ptrs.alloc(ptrs.size());
        CUDA_CHECK(cudaMemcpy(cur_->conv_ptrs.p, ptrs.data(), ptrs.size() * sizeof(float *), cudaMemcpyHostToDevice));
    }
    if (cur_->pending_T == 0) throw std::runtime_error("commit: no verify window pending");
    if (cnt < 1 || cnt > cur_->pending_T) throw std::runtime_error("commit: count out of range");
    // The rejected tail rows stay in the KV cells/tags/stamps until positions after the
    // commit are re-stored, and that is safe: decode never addresses beyond the committed
    // end (sel blocks < pos0/ratio, the tail ends at pos0+1, cache hits require tag==pos),
    // so no cache invalidation is called here (tests/test_qwen4_kv rewind/truncate arms).
    // Accepted wart: the abandoned rows' pos%64 local-ring stores evict the exact FP16 ring
    // entries of the committed rows 64 earlier - a 6.6e-5..1.64e-3 accuracy dent in ultra/E8
    // only, measured gate-passing (truncate-<mode> arms).
    cur_->history.resize(cur_->history.size() - (cur_->pending_T - cnt));
    cur_->pending_T = 0;
    static const bool same_stream = getenv("BNK_COMMIT_SAME_STREAM") != nullptr;
    if (opt_.use_graphs && !same_stream) {
        cudaGraphExec_t & cg = cur_->commit_graphs[cur_->last_lane][cur_->last_r0][cnt];
        if (!cg) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            enqueue_commit(cnt);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&cg, g, 0));
            cudaGraphDestroy(g);
        }
        // on the commit stream, after the verify window: the drafter (main stream) runs meanwhile
        CUDA_CHECK(cudaEventRecord(ev_verified_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(st_commit_, ev_verified_, 0));
        CUDA_CHECK(cudaGraphLaunch(cg, st_commit_));
        CUDA_CHECK(cudaEventRecord(ev_committed_, st_commit_));
        commit_inflight_ = true;
    } else if (opt_.use_graphs) {
        cudaGraphExec_t & cg = cur_->commit_graphs[cur_->last_lane][cur_->last_r0][cnt];
        if (!cg) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            enqueue_commit(cnt);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&cg, g, 0));
            cudaGraphDestroy(g);
        }
        CUDA_CHECK(cudaGraphLaunch(cg, st_));
    } else {
        enqueue_commit(cnt);
    }
}

void Engine::attn(int il, int T) {
    const Config & c = model_.cfg;
    const LayerWeights & L = model_.layers[il];
    const int E = c.n_embd, H = c.n_head, Hkv = c.n_head_kv, D = c.head_dim;
    quantize_mixed(T);
    const bool qsa = wins_[0].q->kraw[si_].p != nullptr;
    cudaStream_t sb = nullptr;
    if (qsa) {   // the indexer's projections (and for single-window decode, the indexer prep/select) beside q / k / v
        sb = fork(0);
        if (L.idx_kq.valid()) gemv_mq(L.idx_kq, mixact_, mixed_, E, T, ik_, c.idx_dim, sb, GemvSplit{c.idx_dim, iq_, (int64_t) c.idx_heads * c.idx_dim});
        else {
            gemv_mq(L.idx_k, mixact_, mixed_, E, T, ik_, c.idx_dim, sb);
            gemv_mq(L.idx_q, mixact_, mixed_, E, T, iq_, c.idx_heads * c.idx_dim, sb);
        }
        if (wins_.size() == 1) {
            const Win & w = wins_[0];
            const int * pos0 = &d_par_[0].pos0;
            const MRope mr = mrope_of(w.q);
            qsa_store_keys(ik_.p, w.q->kraw[si_], w.T, c.idx_dim, pos0, sb);
            qsa_queries(iq_.p, F(L.idx_q_norm), w.T, qsh_, pos0, sb, mr);
            qsa_pool(w.q->kraw[si_], F(L.idx_k_norm), w.q->pooled[si_], w.T, qsh_, pos0, sb, mr);
            qsa_select(iq_.p, w.q->pooled[si_], qsa_scores_, max_blocks_, qsa_sel_, qsa_nsel_, w.T, qsh_, pos0, 0, sb);
        }
    }
    gemv_mq(L.wq, mixact_, mixed_, E, T, qfull_, H * D * 2, st_);
    if (L.wkv.valid()) gemv_mq(L.wkv, mixact_, mixed_, E, T, k_, Hkv * D, st_, GemvSplit{Hkv * D, v_, (int64_t) Hkv * D});
    else {
        gemv_mq(L.wk, mixact_, mixed_, E, T, k_, Hkv * D, st_);
        gemv_mq(L.wv, mixact_, mixed_, E, T, v_, Hkv * D, st_);
    }
    if (qsa && wins_.size() > 1) join(0);
    for (size_t wi = 0; wi < wins_.size(); ++wi) {
        const Win & w = wins_[wi];
        const int * pos0 = &d_par_[wi].pos0;
        const size_t r = (size_t) w.r0;
        float * qw = q_.p + r * H * D, * qf = qfull_.p + r * H * D * 2, * ao = attn_o_.p + r * H * D;
        const MRope mr = mrope_of(w.q);
        if (kv_bnkv()) {
            const BnkvLayerBuf & lb = w.q->bnkv[si_];
            attn_prep_bnkv(qf, k_.p + r * Hkv * D, F(L.q_norm), F(L.k_norm), qw, w.T, H, Hkv, D, c.n_rot, c.rope_base,
                           pos0, c.rms_eps, st_, mr);
            bnkv_store_kv(k_.p + r * Hkv * D, v_.p + r * Hkv * D, lb, w.T, Hkv, D, pos0, 0, st_);
            if (qsa) {
                if (wins_.size() == 1) {
                    join(0);
                } else {
                    float * iqw = iq_.p + r * c.idx_heads * c.idx_dim;
                    qsa_store_keys(ik_.p + r * c.idx_dim, w.q->kraw[si_], w.T, c.idx_dim, pos0, st_);
                    qsa_queries(iqw, F(L.idx_q_norm), w.T, qsh_, pos0, st_, mr);
                    qsa_pool(w.q->kraw[si_], F(L.idx_k_norm), w.q->pooled[si_], w.T, qsh_, pos0, st_, mr);
                    qsa_select(iqw, w.q->pooled[si_], qsa_scores_, max_blocks_, qsa_sel_, qsa_nsel_, w.T, qsh_, pos0, 0, st_);
                }
                bnkv_sparse_decode(qw, lb, qf, qsa_sel_, qsa_nsel_, ao, w.T, H, Hkv, D, qsh_.ratio, qsh_.top_blocks,
                                   true, pos0, 0, 1.f / sqrtf((float) D), bnkv_sc_, st_,
                                   BnkvBias{nullptr, 0, false, 0, true});
            } else {
                bnkv_attn_decode(qw, lb, qf, ao, w.T, H, Hkv, D, pos0, 0, 1.f / sqrtf((float) D), bnkv_sc_, st_,
                                 nullptr, 0, BnkvBias{nullptr, 0, false, 0, true});
            }
        } else {
            attn_prep(qf, k_.p + r * Hkv * D, v_.p + r * Hkv * D, F(L.q_norm), F(L.k_norm), qw, w.q->kc[si_], w.q->vc[si_],
                      w.T, H, Hkv, D, c.n_rot, c.rope_base, pos0, c.rms_eps, st_, mr);
            if (qsa) {
                if (wins_.size() == 1) {
                    join(0);
                } else {
                    // QSA: indexer keys and queries, pooled blocks, the per-query block selection, sparse attention
                    float * iqw = iq_.p + r * c.idx_heads * c.idx_dim;
                    qsa_store_keys(ik_.p + r * c.idx_dim, w.q->kraw[si_], w.T, c.idx_dim, pos0, st_);
                    qsa_queries(iqw, F(L.idx_q_norm), w.T, qsh_, pos0, st_, mr);
                    qsa_pool(w.q->kraw[si_], F(L.idx_k_norm), w.q->pooled[si_], w.T, qsh_, pos0, st_, mr);
                    qsa_select(iqw, w.q->pooled[si_], qsa_scores_, max_blocks_, qsa_sel_, qsa_nsel_, w.T, qsh_, pos0, 0, st_);
                }
                qsa_attention(qw, w.q->kc[si_], w.q->vc[si_], qf, qsa_sel_, qsa_nsel_, ao, w.T, qsh_, pos0,
                              1.f / sqrtf((float) D), attn_scratch_, st_);
            } else {
                attention(qw, w.q->kc[si_], w.q->vc[si_], qf, ao, w.T, H, Hkv, D, pos0, 1.f / sqrtf((float) D),
                          attn_scratch_, st_);
            }
            if (kv_xray_enabled()) {
                kv_xray_capture("qwen4", il, dev_, H, Hkv, D, c.n_rot, w.pos0, w.T, qw, (int64_t) H * D,
                                w.q->kc[si_], w.q->vc[si_], nullptr, nullptr, 0, nullptr, 0, nullptr, 0, 0, st_);
            }
        }
    }
    gemv_auto(L.wo, attn_o_, H * D, T, out_, E, false, act_, st_);
}

// Measurement only (BNK_PREDICT_STATS, eager mode): how well would layer il+1's router, run on layer il's MoE
// input, predict layer il+1's experts? Counted against the misses (non-resident experts) the CPU would compute.
void Engine::predict_stats(int il, int T) {
    const Config & c = model_.cfg;
    const int k = c.n_expert_used, P = 16;
    static std::vector<int32_t> prev;   // [T][P] predicted for this layer (from the previous one)
    static int prev_T = 0, prev_layer = -1;
    static int64_t miss = 0, hit10 = 0, hit16 = 0, extra10 = 0, extra16 = 0, layers = 0;
    std::vector<int32_t> ids((size_t) T * k);
    CUDA_CHECK(cudaMemcpy(ids.data(), rids_.p, ids.size() * 4, cudaMemcpyDeviceToHost));
    if (prev_layer == il && prev_T == T) {
        for (int Pn : {10, 16}) {
            std::vector<char> pred(c.n_expert, 0);   // the union over the window's tokens
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < Pn; ++j) pred[prev[(size_t) t * P + j]] = 1;
            std::vector<char> needed(c.n_expert, 0);
            for (int i = 0; i < T * k; ++i) {
                const int e = ids[i];
                if (cache_.slot_of(il, e) >= 0) continue;
                if (Pn == 10) ++miss;
                needed[e] = 1;
                (Pn == 10 ? hit10 : hit16) += pred[e];
            }
            for (int e = 0; e < c.n_expert; ++e)   // fetched for nothing: predicted, non-resident, not used
                if (pred[e] && !needed[e] && cache_.slot_of(il, e) < 0) (Pn == 10 ? extra10 : extra16)++;
        }
        ++layers;
    }
    prev_layer = -1;
    if (il + 1 < l1_) {
        if (!pred_logits_.p) {
            pred_logits_.alloc((size_t) kMaxWindow * c.n_expert);
            pred_ids_.alloc((size_t) kMaxWindow * 32);
            pred_w_.alloc((size_t) kMaxWindow * 32);
        }
        gemv_mq(model_.layers[il + 1].router, mixact_, mixed_, c.n_embd, T, pred_logits_, c.n_expert, st_);
        route_topk(pred_logits_, T, c.n_expert, P, pred_ids_, pred_w_, 1.f, st_);
        prev.resize((size_t) T * P);
        CUDA_CHECK(cudaMemcpyAsync(prev.data(), pred_ids_.p, prev.size() * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        prev_T = T;
        prev_layer = il + 1;
    }
    if (layers && layers % 2000 == 0)
        fprintf(stderr, "predict: %lld layer steps, %lld misses; next-layer router on this layer's input covers "
                        "%.1f%% (top-10 per token, %.1f extra experts fetched/layer) or %.1f%% (top-16, %.1f extra)\n",
                (long long) layers, (long long) miss, 100.0 * hit10 / std::max<int64_t>(1, miss),
                (double) extra10 / layers, 100.0 * hit16 / std::max<int64_t>(1, miss), (double) extra16 / layers);
}

bool Engine::all_res_fast() const {
    const int64_t total_exp = (int64_t) (l1_ - l0_) * model_.cfg.n_expert;
    static const bool svc_prof = getenv("BNK_SVC_PROF") != nullptr;
    static const bool pstats = getenv("BNK_PREDICT_STATS") != nullptr;
    static const bool force_mail = getenv("BNK_FORCE_MAILBOX") != nullptr;
    static const bool force_counts = getenv("BNK_FORCE_COUNTS") && atoi(getenv("BNK_FORCE_COUNTS")) != 0;
    // When 100% of this stage's experts are resident in VRAM, adaptive ranking/eviction is a no-op,
    // so skip host mailboxes even when --counts is passed by run.sh (unless BNK_FORCE_COUNTS=1).
    return total_exp > 0 && cache_.resident() == total_exp && !route_log_ && (!force_counts || opt_.counts_out.empty()) &&
           !svc_prof && !pstats && !force_mail;
}

void Engine::moe(int il, int T) {
    const Config & c = model_.cfg;
    const LayerWeights & L = model_.layers[il];
    const int E = c.n_embd, k = c.n_expert_used, FF = c.n_ff_shexp;
    const MoeLayerDesc d = cache_.desc(il);
    const bool no_mail = fwd_all_res_ && opt_.use_graphs && !dump_all;
    quantize_mixed(T);
    // the shared expert (and its gate) needs only mixed / mixact: beside the routed experts (act_ is its own: the
    // routed path does not touch it)
    {
        cudaStream_t sb = fork(0);
        if (L.sh_gu.valid()) gemv_mq(L.sh_gu, mixact_, mixed_, E, T, sg_, FF, sb, GemvSplit{FF, su_, FF});
        else {
            gemv_mq(L.sh_gate, mixact_, mixed_, E, T, sg_, FF, sb);
            gemv_mq(L.sh_up, mixact_, mixed_, E, T, su_, FF, sb);
        }
        // silu(gate) * up inside the quantization pass of sh_down's input; the gate's sigmoid in moe_reduce
        if (!is_float_format(L.sh_down.type) && !use_ref_gemv()) {
            quantize_act_silu_mul(sg_, su_, FF, T, FF, act_, sb);
            gemv(L.sh_down, &act_, nullptr, 0, T, shared_out_, E, false, sb);
        } else {
            silu_mul(sg_, su_, sh_, (int64_t) T * FF, sb);
            gemv_auto(L.sh_down, sh_, FF, T, shared_out_, E, false, act_, sb);
        }
        if (!L.router_sg.valid()) gemv_mq(L.shexp_gate_inp, mixact_, mixed_, E, T, sgate_, 1, sb);
    }
    if (L.router_sg.valid()) gemv_mq(L.router_sg, mixact_, mixed_, E, T, rlogits_, c.n_expert, st_, GemvSplit{c.n_expert, sgate_, 1});
    else gemv_mq(L.router, mixact_, mixed_, E, T, rlogits_, c.n_expert, st_);
    // the experts' choice and the hit list in one launch (BNK_FUSE_PLAN=0: two)
    static const bool fuse_plan = !getenv("BNK_FUSE_PLAN") || atoi(getenv("BNK_FUSE_PLAN")) != 0;
    if (fuse_plan) {
        moe_route_plan(rlogits_, c.n_expert, c.expert_weights_scale, rids_.p, rw_.p, T, k, d, moes_,
                       no_mail ? nullptr : msg(si_), mixed_, E, &d_par_->seq,
                       no_mail ? nullptr : counts_.p + (size_t) il * c.n_expert, st_);
    } else {
        route_topk(rlogits_, T, c.n_expert, k, rids_, rw_, c.expert_weights_scale, st_);
        moe_plan(rids_, rw_, T, k, d, moes_, no_mail ? nullptr : msg(si_), mixed_, E, &d_par_->seq,
                 no_mail ? nullptr : counts_.p + (size_t) il * c.n_expert, st_);
    }
    if (route_log_)
        CUDA_CHECK(cudaMemcpyAsync(route_dev_.p + (size_t) il * kMaxWindow * k, rids_.p, (size_t) T * k * 4,
                                   cudaMemcpyDeviceToDevice, st_));
    if (!opt_.use_graphs || dump_all) {  // eager mode: answer the CPU part right here
        CUDA_CHECK(cudaStreamSynchronize(st_));
        static const bool pstats = getenv("BNK_PREDICT_STATS") != nullptr;
        if (pstats) predict_stats(il, T);
        MoeMsg * m = msg(si_);
        tasks_.clear();
        for (int i = 0; i < m->n_miss; ++i) tasks_.push_back({m->miss_t[i], 0, m->miss_e[i], m->miss_w[i]});
        if (!tasks_.empty()) cpu_->run(il, T, m->x(), tasks_, m->out(E));
        head_->times.misses += m->n_miss;
        head_->times.routed += (int64_t) T * k;
        head_->layer_misses[il] += m->n_miss;
        head_->layer_routed[il] += (int64_t) T * k;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        m->seq_done = m->seq_req;
    }
    {
        const int ng = cache_.n_cold_groups(il);
        if (!ng) {
            moe_hits(d, moes_, mixact_, T, k, E, c.n_ff_exp, st_);
        } else {   // the hot region and the cold bands in one launch per phase (docs/EXPERT-MIX.md)
            std::vector<MoeLayerDesc> descs{d};
            for (int g = 0; g < ng; ++g) descs.push_back(cache_.desc_cold(il, g));
            moe_hits_regions(moe_regions(descs.data(), (int) descs.size()), d.scales, c.n_expert, moes_, mixact_, T, k, E, c.n_ff_exp, st_);
        }
    }
    join(0);
    moe_reduce(moes_, no_mail ? nullptr : msg(si_), shared_out_, sgate_, moe_out_, T, k, E, st_,
               no_mail ? nullptr : &d_par_->seq, true);   // (waits for the CPU too when mailbox is active)
}

void Engine::head(int T) {
    const Config & c = model_.cfg;
    hc_pre(model_.hc_head, T, false);
    quantize_mixed(T);
    gemv_q(model_.output, mixact_, mixed_, c.n_embd, T, logits_, c.n_vocab, st_);
}

void Engine::layer_forward(int il, int T, bool last_step) {
    const Config & c = model_.cfg;
    const LayerWeights & L = model_.layers[il];
    if (il == c.ple_layer && si_ == il) {   // the PLE adds into res_ (its first pass only): a pending combine first
        if (pend_out_) hc_combine(res_, pend_out_, inj_, T, c.hc, c.n_embd, st_);
        pend_out_ = nullptr;
        ple(il, T);
    }
    hc_pre(L.hc_attn, T, true);
    if (L.attn) attn(il, T); else gdn(il, T);
    if (fwd_any_ablit_ && ablit_has_layer(il))
        project_out_rows_per_row(out_, ablit_vec_for(il), d_ablit_scales_, T, c.n_embd, st_);
    // the combines go into the next norm's pass (hc_pre) where one follows: after the attention always, after the
    // MoE unless this is the stage's last layer (the residual leaves the stage) or layers are being dumped
    static const bool defer = (!getenv("BNK_FUSE_QUANT") || atoi(getenv("BNK_FUSE_QUANT")) != 0) && !getenv("BNK_DUMP_DIR");
    const bool dfr = defer && !head_->dump_all;
    if (dfr) pend_out_ = out_;
    else hc_combine(res_, out_, inj_, T, c.hc, c.n_embd, st_);
    dbg(st_, il, "hc_combine", res_, (size_t) T * c.hc_dim());
    hc_pre(L.hc_ffn, T, true);
    dbg(st_, il, "hc_mixed_ffn", mixed_, (size_t) T * c.n_embd);
    dbg(st_, il, "hc_inject_ffn", inj_, (size_t) T * c.hc);
    moe(il, T);
    if (fwd_any_ablit_ && ablit_has_layer(il))
        project_out_rows_per_row(moe_out_, ablit_vec_for(il), d_ablit_scales_, T, c.n_embd, st_);
    dbg(st_, il, "ffn_out", moe_out_, (size_t) T * c.n_embd);
    if (dfr && !last_step) pend_out_ = moe_out_;
    else hc_combine(res_, moe_out_, inj_, T, c.hc, c.n_embd, st_);
    dbg(st_, il, "l_last", res_, (size_t) T * c.hc_dim());
    if (head_->dump_all) {
        auto & dl = head_->dumped_layers;
        dl.resize(c.n_layer);
        dl[il].resize((size_t) T * c.hc_dim());
        CUDA_CHECK(cudaMemcpyAsync(dl[il].data(), res_.p, dl[il].size() * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
    }
}

// This stage's part of a forward: the token embeddings (first stage) or the previous stage's residual rows, its
// layers, then the head (last stage) or the residual rows out to the next stage.
void Engine::enqueue_forward(int T) {
    const Config & c = model_.cfg;
    const size_t rows = (size_t) T * c.hc_dim() * 4;
    CUDA_CHECK(cudaMemcpyAsync(d_par_, h_par_, wins_.size() * sizeof(WinParams), cudaMemcpyHostToDevice, st_));
    if (fwd_any_ablit_)
        CUDA_CHECK(cudaMemcpyAsync(d_ablit_scales_, h_ablit_scales_, (size_t) T * sizeof(float), cudaMemcpyHostToDevice, st_));
    if (first()) {
        dequant_gather(model_.tok_embd, h_tok_, T, x_, st_);
        hc_init(x_, res_, T, c.hc, c.n_embd, st_);
    } else if (p2p_prev_) {
        CUDA_CHECK(cudaMemcpyAsync(res_.p, xfer_dev_in_[lane_].p, rows, cudaMemcpyDeviceToDevice, st_));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(res_.p, xfer_in_[lane_], rows, cudaMemcpyHostToDevice, st_));
    }
    pend_out_ = nullptr;
    for (size_t k = 0; k < steps_.size(); ++k) {
        si_ = steps_[k].second;
        layer_forward(steps_[k].first, T, k + 1 == steps_.size());
    }
    si_ = 0;
    if (last_) head(T);
    else CUDA_CHECK(cudaMemcpyAsync(xfer_out_[lane_], res_.p, rows,
                                    p2p_next_ ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, st_));
}

void Engine::write_route_log(int T, int pos0, bool commit_all, double t0, double t1) {
    const Config & c = model_.cfg;
    const int L = c.n_layer, k = c.n_expert_used;
    std::vector<int32_t> ids((size_t) L * kMaxWindow * k);
    CUDA_CHECK(cudaMemcpy(ids.data(), route_dev_.p, ids.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<uint64_t> ts((size_t) 64 * 3);
    moe_debug_times((uint64_t (*)[3]) ts.data(), L);
    // the conversation: a hash of its first tokens
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < std::min<size_t>(cur_->history.size(), 256); ++i) h = (h ^ (uint32_t) cur_->history[i]) * 16777619u;
    const int32_t hdr[6] = {0x54554f52, T, pos0, commit_all ? 1 : 0, (int32_t) h, L};
    const double tt[2] = {t0, t1};
    fwrite(hdr, 4, 6, route_log_);
    fwrite(tt, 8, 2, route_log_);
    fwrite(ts.data(), 8, (size_t) L * 3, route_log_);
    fwrite(cpu_us_.data(), 4, L, route_log_);
    std::vector<int16_t> out((size_t) L * T * k);
    for (int il = 0; il < L; ++il)
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < k; ++j) {
                const int e = ids[((size_t) il * kMaxWindow + t) * k + j];
                out[((size_t) il * T + t) * k + j] = (int16_t) (cache_.slot_of(il, e) >= 0 ? e : -(e + 1));
            }
    fwrite(out.data(), 2, out.size(), route_log_);
    fflush(route_log_);
    std::fill(cpu_us_.begin(), cpu_us_.end(), 0.f);
}

void Engine::service_cpu(uint32_t seq, int T) {
    const Config & c = model_.cfg;
    const int E = c.n_embd;
    for (const auto & [il, st] : steps_) {
        MoeMsg * m = msg(st);
        const double t0 = now_ms();
        while (__atomic_load_n(&m->seq_req, __ATOMIC_ACQUIRE) != seq) __builtin_ia32_pause();
        const double t1 = now_ms();
        head_->times.wait_ms += t1 - t0;
        const int n = m->n_miss;
        head_->times.misses += n;
        head_->times.routed += (int64_t) T * c.n_expert_used;
        head_->layer_misses[il] += n;
        head_->layer_routed[il] += (int64_t) T * c.n_expert_used;
        if (n > 0) {
            tasks_.clear();
            for (int i = 0; i < n; ++i) tasks_.push_back({m->miss_t[i], 0, m->miss_e[i], m->miss_w[i]});
            cpu_->run(il, T, m->x(), tasks_, m->out(E));
            __atomic_thread_fence(__ATOMIC_RELEASE);
            m->seq_done = seq;
            const double t2 = now_ms();
            head_->times.cpu_experts_ms += t2 - t1;
            if (route_log_) cpu_us_[il] = (float) ((t2 - t1) * 1e3);
            static const bool prof = getenv("BNK_SVC_PROF") != nullptr;
            if (prof) fprintf(stderr, "svc L%02d n=%d wait %.1f us  cpu %.1f us\n", il, n, (t1 - t0) * 1e3, (t2 - t1) * 1e3);
        }
    }
}

void Engine::forward(const int32_t * tokens, int T, bool commit_all) {
    forward_batch({BatchWin{current_slot(), tokens, T, commit_all}});
}

int Engine::row0_of(int slot) const {
    return seqs_.at(slot)->last_r0;
}

void Engine::forward_batch(const std::vector<BatchWin> & batch_in) {
    // windows in slot order, whatever order the caller lists them in: one graph per layout, not per permutation
    std::vector<BatchWin> batch = batch_in;
    std::sort(batch.begin(), batch.end(), [](const BatchWin & a, const BatchWin & b) { return a.slot < b.slot; });
    if (batch.empty() || batch.size() > (size_t) kMaxSlots) throw std::runtime_error("forward: bad batch");
    const double t0 = now_ms();
    // Every stage books the windows and captures its graph if this layout is new; only then are the graphs queued
    // (each stage's after the one before), and the host answers the CPU experts of each stage's layers in turn
    // while the GPUs work through them. Nothing may wait on a launched graph before its CPU part is answered: a
    // capture (which can synchronize its stream, e.g. when the expert cache gives up VRAM) comes first.
    for (Engine * s = this; s; s = s->next_.get()) s->fwd_prepare(batch);
    cudaEvent_t after = nullptr;
    for (Engine * s = this; s; s = s->next_.get()) {
        s->fwd_launch(after);
        after = s->ev_out_;
    }
    for (Engine * s = this; s; s = s->next_.get()) s->fwd_service();
    for (Engine * s = this; s; s = s->next_.get()) s->fwd_end();
    times.total_ms += now_ms() - t0;
    times.calls++;
}

void Engine::fwd_prepare(const std::vector<BatchWin> & batch, int lane, bool spec) {
    DeviceScope ds(dev_);
    join_commit_here();
    spec_ = spec;
    if (lane < 0 || lane >= kLanes || !gdn_co_[lane].size() || (l1_ > l0_ && lane > 0 && first() && last_))
        throw std::runtime_error("forward: no lane " + std::to_string(lane));
    lane_ = lane;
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
    for (const auto & b : batch) {
        Seq * q = seqs_.at(b.slot).get();
        if (q->pending_T && !spec) throw std::runtime_error("forward: the previous verify window was not committed");
        if (spec && (q->spec_T || !q->pending_T)) throw std::runtime_error("forward: a speculative window needs a pending one and no other");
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
        // Freeze the running mean mu only once the COMMITTED position crosses the warmup:
        // pos() = history.size() also counts the rows of an uncommitted verify window
        // (pending_T) or an in-flight speculative lookahead (spec_T). A rejected draft row
        // inside [kBnkvSinks, kBnkvMeanWarmup) must never enter mu - mu cannot be refrozen
        // (a second bnkv_freeze_mean_and_repack re-applies the DiagBW/residual packing and
        // corrupts ultra/E8, tests/test_qwen4_kv probe 2026-12-28). After a rewind the next
        // window re-stores the committed rows, so every stored row below the committed end
        // is committed content; pinned by the mean-<mode>-aftercommit arms.
        const int committed = pos() - q->pending_T - q->spec_T;
        if (kv_bnkv() && committed >= kBnkvMeanWarmup) {
            const Config & c = model_.cfg;
            for (int s : states_) {
                if (!c.is_attn(phys_[s]) || q->bnkv[s].mu_frozen) continue;
                // repack_end = pos() may span past the committed end into pending/speculative
                // rows; safe because bnkv_freeze_mean_and_repack is single-pass over cells:
                // within this one call each row's CURRENT cell bytes get mu subtracted exactly
                // once. It is NOT idempotent - a second freeze would re-subtract mu from rows
                // already packed against it (measured relL2 ~0.6), which is why the latch at
                // the bottom of this loop must never be cleared once the cells are packed.
                bnkv_freeze_mean_and_repack(q->bnkv[s], c.n_head_kv, c.head_dim, kBnkvSinks, kBnkvMeanWarmup, pos(), st_);
                q->bnkv[s].mu_frozen = true;
            }
        }
        const int r0 = wins_.empty() ? 0 : wins_.back().r0 + wins_.back().T;
        wins_.push_back(Win{q, r0, b.T, pos(), b.commit_all});
        q->history.insert(q->history.end(), b.tokens, b.tokens + b.T);
        if (spec) {
            q->spec_r0 = r0;
            q->spec_lane = lane;
        } else {
            q->last_r0 = r0;
            q->last_lane = lane;
        }
        for (int j = 0; j < b.T; ++j) {
            h_tok_[r0 + j] = vocab_id(b.tokens[j]);   // an image id never indexes the embeddings
            h_ablit_scales_[r0 + j] = q->ablit_alpha;
        }
        h_par_[wins_.size() - 1] = WinParams{wins_.back().pos0, b.T, seq_, 0};
        key.insert(key.end(), {b.slot, b.T, b.commit_all ? 1 : 0});
    }
    key.push_back(lane);
    key.push_back(spec ? 1 : 0);
    key.push_back(any_ablit ? 1 : 0);
    fwd_any_ablit_ = any_ablit;
    use(keep);
    last_T = R;
    ple_gather();
    fwd_graph_ = opt_.use_graphs && !head_->dump_all;
    fwd_exec_ = nullptr;
    fwd_all_res_ = false;
    if (fwd_graph_) {
        const bool want_res = all_res_fast();
        FwdGraph & fg = fwd_graphs_[key];
        if (fg.exec && fg.all_res && !want_res) {   // cache evicted an expert since capture: rebuild with mailbox
            cudaGraphExecDestroy(fg.exec);
            fg.exec = nullptr;
            fg.all_res = false;
        }
        if (!fg.exec) {
            while ((int) fwd_graphs_.size() > max_fwd_graphs_) {   // the least recently used layout goes
                auto lru = fwd_graphs_.end();
                for (auto it = fwd_graphs_.begin(); it != fwd_graphs_.end(); ++it)
                    if (it->second.exec && (lru == fwd_graphs_.end() || it->second.used < lru->second.used)) lru = it;
                if (lru == fwd_graphs_.end()) break;
                // no refund: the driver keeps a destroyed graph's memory and builds the next graph in it (its
                // measured size is then ~0), so what the graphs hold is the high-water mark charged so far
                cudaGraphExecDestroy(lru->second.exec);
                fwd_graphs_.erase(lru);
            }
            // an instantiated graph holds device memory: the expert cache gives it up (charged to the budget,
            // at the measured size), so the reserve for cuBLAS and the other graphs stays intact
            budget_.make_room(kGraphBytesEst);
            // re-check after make_room (which may have shrunk the expert cache!)
            fwd_all_res_ = all_res_fast();
            size_t f0 = 0, f1 = 0, tot = 0;
            cudaMemGetInfo(&f0, &tot);
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            enqueue_forward(R);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&fg.exec, g, 0));
            cudaGraphDestroy(g);
            cudaMemGetInfo(&f1, &tot);
            fg.bytes = f0 > f1 ? f0 - f1 : 0;
            fg.all_res = fwd_all_res_;
            fg.has_ablit = any_ablit;
            budget_.charge(fg.bytes);
            graph_bytes_ += fg.bytes;
            ++graph_captures_;
        }
        fg.used = ++fwd_graph_age_;
        fwd_exec_ = fg.exec;
        fwd_all_res_ = fg.all_res;
    }
}

void Engine::fwd_launch(cudaEvent_t after) {
    DeviceScope ds(dev_);
    if (disjoint_experts_) cache_.wait_exchanges(st_);
    if (after) CUDA_CHECK(cudaStreamWaitEvent(st_, after, 0));   // the previous stage's residual rows
    CUDA_CHECK(cudaEventRecord(ev_t0_, st_));
    if (fwd_graph_) {
        if (route_log_) moe_debug_reset(st_);
        CUDA_CHECK(cudaGraphLaunch(fwd_exec_, st_));
    } else {
        enqueue_forward(last_T);   // eager: the CPU experts are answered inside
    }
    CUDA_CHECK(cudaEventRecord(ev_out_, st_));
    CUDA_CHECK(cudaEventRecord(ev_t1_, st_));
}

void Engine::forward_pipe(const std::vector<BatchWin> & first_in, int first_lane, const std::vector<BatchWin> & second_in,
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
    // the second batch's rows came from the first GPU in the previous call (already finished): no event to wait on
    if (!a.empty()) fwd_prepare(a, first_lane);
    if (!b.empty()) for (Engine * s = next_.get(); s; s = s->next_.get()) s->fwd_prepare(b, second_lane);
    if (!a.empty()) fwd_launch(nullptr);
    if (!b.empty()) {
        cudaEvent_t after = nullptr;
        for (Engine * s = next_.get(); s; s = s->next_.get()) {
            s->fwd_launch(after);
            after = s->ev_out_;
        }
    }
    // stage 0 and tail stages' CPU experts answered at the same time: tail stages on a helper thread
    if (!b.empty()) {
        if (!svc_) svc_ = std::make_unique<Worker>();
        svc_->post([this]() {
            for (Engine * s = next_.get(); s; s = s->next_.get()) s->fwd_service();
        });
    }
    std::exception_ptr err;
    try {
        if (!a.empty()) fwd_service();
    } catch (...) {
        err = std::current_exception();
    }
    if (!b.empty()) svc_->wait();
    if (err) std::rethrow_exception(err);
    if (!a.empty()) fwd_end();
    if (!b.empty()) for (Engine * s = next_.get(); s; s = s->next_.get()) s->fwd_end();
    times.total_ms += now_ms() - t0;
    times.calls++;
}

void Engine::forward_pipe_overlap(const std::function<std::vector<BatchWin>()> & build_first, int first_lane,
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
    // 1. Launch Stage 1 (GPU 1) on `second` IMMEDIATELY while GPU 2 (last stage) is completely idle and its
    //    res_ (which MTP reads) is untouched!
    Engine * s1 = next_.get();
    s1->fwd_prepare(b, second_lane);
    s1->fwd_launch(nullptr);
    if (!svc_) svc_ = std::make_unique<Worker>();
    svc_->post([s1]() { s1->fwd_service(); });
    // 2. Concurrently with GPU 1 running Stage 1: run deferred MTP drafting on GPU 2 and assemble `first`.
    std::vector<BatchWin> a;
    try {
        a = sorted(build_first ? build_first() : std::vector<BatchWin>{});
    } catch (...) {
        svc_->wait();
        s1->fwd_end();
        throw;
    }
    for (const auto & w : a)
        for (const auto & v : b)
            if (w.slot == v.slot) {
                svc_->wait();
                s1->fwd_end();
                throw std::runtime_error("forward_pipe_overlap: a slot in both batches");
            }
    // 3. MTP is done reading GPU 2's res_: now launch Stage 0 (GPU 0) on `first` AND Stage 2..N-1 (GPU 2+) on `second`!
    if (!a.empty()) fwd_prepare(a, first_lane);
    for (Engine * s = s1->next_.get(); s; s = s->next_.get()) s->fwd_prepare(b, second_lane);
    if (!a.empty()) fwd_launch(nullptr);
    {
        cudaEvent_t after = s1->ev_out_;
        for (Engine * s = s1->next_.get(); s; s = s->next_.get()) {
            s->fwd_launch(after);
            after = s->ev_out_;
        }
    }
    // 4. Wait for Stage 1 service, then service Stage 0 (main thread) and Stage 2..N-1 (worker) concurrently.
    svc_->wait();
    svc_->post([s1]() {
        for (Engine * s = s1->next_.get(); s; s = s->next_.get()) s->fwd_service();
    });
    std::exception_ptr err;
    try {
        if (!a.empty()) fwd_service();
    } catch (...) {
        err = std::current_exception();
    }
    svc_->wait();
    if (err) std::rethrow_exception(err);
    if (!a.empty()) fwd_end();
    for (Engine * s = s1; s; s = s->next_.get()) s->fwd_end();
    times.total_ms += now_ms() - t0;
    times.calls++;
}

void Engine::fwd_service() {
    if (!fwd_graph_) return;
    if (fwd_all_res_) {
        const int64_t r = (int64_t) last_T * model_.cfg.n_expert_used;
        for (const auto & [il, st] : steps_) {
            head_->times.routed += r;
            head_->layer_routed[il] += r;
        }
        return;
    }
    DeviceScope ds(dev_);
    service_cpu(seq_, last_T);
    static const bool prof = getenv("BNK_SVC_PROF") != nullptr;
    if (prof) {
        CUDA_CHECK(cudaStreamSynchronize(st_));
        uint64_t ts[64][3];
        moe_debug_times(ts, model_.cfg.n_layer);
        for (int il = l0_; il < l1_; ++il)
            fprintf(stderr, "gpu L%02d plan->wait %.1f us  wait %.1f us\n", il, (ts[il][1] - ts[il][0]) / 1e3,
                    (ts[il][2] - ts[il][1]) / 1e3);
    }
}

void Engine::fwd_end() {
    DeviceScope ds(dev_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    float ms = 0.f;
    if (cudaEventElapsedTime(&ms, ev_t0_, ev_t1_) == cudaSuccess) {
        gpu_ms_ += ms;
        gpu_forwards_++;
    } else {
        cudaGetLastError();
    }
    if (route_log_ && fwd_graph_) write_route_log(last_T, wins_[0].pos0, wins_[0].commit, fwd_t0_, now_ms());
    for (const Win & w : wins_) {
        if (spec_) w.q->spec_T = w.T;
        else w.q->pending_T = w.commit ? 0 : w.T;
    }
    // slots a prompt gave back (grow_async) are filled first, a batch a forward; the adaptive swaps wait for them
    // skip adapt() when 100% of this stage's experts are already resident (avoids D2H+sync and ~60 MiB swap_stage_)
    const int total_exp = (l1_ - l0_) * model_.cfg.n_expert;
    if (!disjoint_experts_ && cache_.has_empty()) cache_.fill_empty(st_, std::max(1, opt_.adapt_swaps));
    else if (opt_.adapt_every > 0 && cache_.resident() < total_exp && ++fwd_count_ % opt_.adapt_every == 0) {
        if (disjoint_experts_) cache_.adapt_exchange(counts_, st_, opt_.adapt_swaps, *store_);
        else cache_.adapt(counts_, st_, opt_.adapt_swaps);
    }
}

// The MTP layer's K/V for rows just processed: each row pairs with the token after it; the last row waits
// for its successor (the next chunk's first token, or the first generated token).
void Engine::mtp_feed(const float * R_rows, const int32_t * tokens, int n, int pos0) {
    if (!mtp_.loaded()) return;
    DeviceScope ds(dev_);
    // image cells: the drafter sees the image token (its embedding row; the encoder's rows are the main model's)
    std::vector<int32_t> mapped;
    if (std::any_of(tokens, tokens + n, is_image_id)) {
        mapped.assign(tokens, tokens + n);
        for (auto & t : mapped) t = vocab_id(t);
        tokens = mapped.data();
    }
    const int HC = model_.cfg.hc_dim();
    if (!cur_->mtp_R) CUDA_CHECK(cudaMalloc(&cur_->mtp_R, (size_t) HC * 4));
    if (cur_->mtp_cell >= 0 && cur_->mtp_cell == pos0 - 1) mtp_.run(cur_->mtp_R, tokens, 1, cur_->mtp_cell, false, nullptr);
    static const bool old_feed = getenv("BNK_MTP_FEED_OLD") != nullptr;
    if (!old_feed && n - 1 > kMaxWindow && pf_max_ >= n && pf_.qfull.p && pf_.qfull.n >= (size_t) HC) {
        MtpLayer::PromptScratch sc;
        sc.tok = pf_.tok.p;
        sc.emb = pf_.x.p;
        sc.en = pf_.out.p;
        sc.e2 = pf_.moe.p;
        sc.hn = pf_.xn.p;
        sc.R = pf_.qfull.p;
        sc.gpre = pf_.gpre.p;
        sc.lo = pf_.lo.p;
        sc.mixed = pf_.mixed.p;
        sc.k = pf_.k.p;
        sc.v = pf_.v.p;
        sc.ik = pf_.ik.p;
        sc.max_rows = std::min(pf_max_, (int) (pf_.qfull.n / HC));
        mtp_.feed_prompt(R_rows, tokens + 1, n - 1, pos0, gemm_, sc, st_);
    } else {
        for (int r0 = 0; r0 < n - 1; r0 += kMaxWindow) {
            const int rr = std::min(kMaxWindow, n - 1 - r0);
            mtp_.run(R_rows + (size_t) r0 * HC, tokens + r0 + 1, rr, pos0 + r0, false, nullptr);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(cur_->mtp_R, R_rows + (size_t) (n - 1) * HC, (size_t) HC * 4, cudaMemcpyDeviceToDevice, st_));
    cur_->mtp_cell = pos0 + n - 1;
}

size_t Engine::kv_bytes_mapped() const {
    size_t b = 0;
    for (const auto & q : seqs_) {
        for (size_t il = 0; il < q->kv_k.size(); ++il)
            b += q->kv_k[il].mapped() + q->kv_v[il].mapped() + q->kv_k_qh[il].mapped() + q->kv_v_qh[il].mapped() +
                 q->kv_k_sc[il].mapped() + q->kv_v_sc[il].mapped() +
                 q->kv_raw[il].mapped() + q->kv_pool[il].mapped();
        for (size_t il = 0; il < q->bnkv_cache_k.size(); ++il)
            b += q->bnkv_cache_k[il].n * 2 + q->bnkv_cache_v[il].n * 2 + q->bnkv_cache_tag[il].n * 4 + q->bnkv_cache_stamp[il].n * 4;
    }
    return b + (next_ ? next_->kv_bytes_mapped() : 0);
}

void Engine::sync_positions(const std::vector<int32_t> & tokens) {
    if (!mrope_) return;
    const auto & h = cur_->history;
    const bool img = std::any_of(h.begin(), h.end(), is_image_id) || std::any_of(tokens.begin(), tokens.end(), is_image_id);
    if (!img && cur_->rpos_plain) return;   // every stage holds the same history, so the same flag
    std::vector<int32_t> pos;
    if (img) {
        std::vector<int32_t> seq(h);
        seq.insert(seq.end(), tokens.begin(), tokens.end());
        images_->positions(seq, opt_.max_ctx, pos);
    } else {
        pos.resize((size_t) opt_.max_ctx * 3);
        for (size_t k = 0; k < pos.size(); ++k) pos[k] = (int32_t) (k / 3);
    }
    for (Engine * s = this; s; s = s->next_.get()) {
        DeviceScope d2(s->dev_);
        CUDA_CHECK(cudaMemcpy(s->cur_->rpos.p, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice));
        s->cur_->rpos_plain = !img;
    }
}

// Whether a read from tokens[from] goes in layer-major groups: groups on (BNK_PF_GROUP_TOKENS > 0 on every stage),
// whole-layer staging on every stage, some stage with non-resident experts (else nothing is staged twice: IQ3_S
// keeps every expert in VRAM), and no image in it (image rows enter through the chunk path)
bool Engine::group_wanted(const std::vector<int32_t> & tokens, size_t from) const {
    // groups trade the GPUs' overlap (a group is handed on whole) for fewer copies, so they pay only when a large
    // share of the experts is outside VRAM: Q8 on two V100s (64K: 958 -> 1,607 tok/s), not IQ3_S, which keeps all
    // but a few (64K: 2,948 -> 2,353 with groups). BNK_PF_GROUP_MIN_OUTSIDE: the share of a stage's experts
    static const double min_out = env_double("BNK_PF_GROUP_MIN_OUTSIDE", 0.5);
    double worst = 0;
    for (const Engine * s = this; s; s = s->next_.get()) {
        if (s->pf_group_tokens_ <= 0 || !s->pf_full_ || s->pf_group_tokens_ < 2 * opt_.prefill_min) return false;
        int64_t out = 0, all = 0;
        for (int il = s->l0_; il < s->l1_; ++il) { out += s->cache_.unmapped(il); all += model_.cfg.n_expert; }
        worst = std::max(worst, all ? (double) out / all : 0.0);
    }
    if (opt_.verbose) fprintf(stderr, "bnk: prompt read: %.0f%% of a stage's experts outside VRAM: %s\n", 100 * worst,
                              worst >= min_out ? "layer-major groups" : "chunk by chunk");
    if (worst < min_out) return false;
    for (size_t k = from; k < tokens.size(); ++k)
        if (is_image_id(tokens[k])) return false;
    return true;
}

void Engine::group_xfer_ensure() {
    const size_t bytes = (size_t) pf_group_tokens_ * model_.cfg.hc_dim() * 4;
    for (Engine * s = this; s && s->next_; s = s->next_.get()) {
        Engine * n = s->next_.get();
        for (int b = 0; b < kPfBufs; ++b) {
            if (!n->pf_gxfer_in_[b]) CUDA_CHECK(cudaHostAlloc((void **) &n->pf_gxfer_in_[b], bytes, cudaHostAllocPortable));
            s->pf_gxfer_out_[b] = n->pf_gxfer_in_[b];
        }
    }
}

void Engine::pf_mirror_release() {
    for (Engine * s = this; s; s = s->next_.get()) {
        DeviceScope d2(s->dev_);
        if (s->pf_mirror_cap_ > 0) {
            for (auto & eb : s->pf_mirror_k_) eb.shrink_to(0);
            for (auto & eb : s->pf_mirror_v_) eb.shrink_to(0);
            s->pf_mirror_cap_ = 0;
        }
    }
}

bool Engine::other_busy() const {
    const int cur = current_slot();
    for (int i = 0; i < (int) busy_.size(); ++i)
        if (i != cur && busy_[i]) return true;
    return false;
}

void Engine::pf_wait_all() {
    for (Engine * s = next_.get(); s; s = s->next_.get())
        if (s->worker_) s->worker_->wait();
}

void Engine::pf_post_chunk(const int32_t * tokens, int N, int pos0, int buf, double c0, bool final_chunk) {
    static const bool old_feed = getenv("BNK_MTP_FEED_OLD") != nullptr;
    const bool skip_sync = !next_ && !old_feed && mtp_.loaded() && (N - 1 > kMaxWindow) && pf_max_ >= N &&
                           pf_.qfull.p && pf_.qfull.n >= (size_t) model_.cfg.hc_dim();
    prefill_chunk_here(tokens, N, buf, final_chunk, !skip_sync);
    if (next_) {
        next_->worker_->wait();
        next_->worker_->post([next = next_.get(), tokens, N, pos0, buf, c0, final_chunk]() {
            next->pf_post_chunk(tokens, N, pos0, buf, c0, final_chunk);
        });
    } else {
        mtp_feed(pf_.res, tokens, N, pos0);
        if (skip_sync) {
            DeviceScope ds(dev_);
            CUDA_CHECK(cudaStreamSynchronize(st_));
        }
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        head_->pstats.ms += now_ms() - c0;
        head_->pstats.tokens += N;
        head_->pstats.chunks++;
    }
}

void Engine::pf_post_group(const int32_t * tokens, const std::vector<int> & sizes, int total, int pos0, int buf, double c0) {
    prefill_group_here(tokens, sizes, buf);
    if (next_) {
        next_->worker_->wait();
        next_->worker_->post([next = next_.get(), tokens, sizes, total, pos0, buf, c0]() {
            next->pf_post_group(tokens, sizes, total, pos0, buf, c0);
        });
    } else {
        const int HCg = model_.cfg.hc_dim();
        for (int o = 0, k = 0; k < (int) sizes.size(); o += sizes[k++])
            mtp_feed(pf_group_.as<float>() + (size_t) o * HCg, tokens + o, sizes[k], pos0 + o);
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        head_->pstats.ms += now_ms() - c0;
        head_->pstats.tokens += total;
        head_->pstats.chunks += (int64_t) sizes.size();
    }
}

void Engine::prefill(const std::vector<int32_t> & tokens) {
    DeviceScope ds(dev_);
    join_commit();
    sync_positions(tokens);
    // image cells go through prompt chunks however few they are (their embeddings are put in there)
    size_t img_end = 0;
    for (size_t k = tokens.size(); k > 0 && !img_end; --k)
        if (is_image_id(tokens[k - 1])) img_end = k;
    if (img_end && (opt_.prefill_chunk <= 0 || !images_)) throw std::runtime_error("images need the prompt path and a vision encoder (--mmproj)");
    size_t i = 0;
    static const bool pf_timing = getenv("BNK_PF_TIMING") != nullptr;   // a line per read: setup, read, give-back
    const double pt0 = now_ms();
    double pt_lay = pt0;
    ensure_ctx(pos() + (int) tokens.size() + kMaxWindow);
    const double pt_ctx = now_ms();
    // the chunk layout for this read, borrowing VRAM from the expert cache meanwhile: a short turn keeps the
    // small layout and stage; longer reads get bigger chunks and a stage that holds a whole layer's outside experts.
    // Every stage reads the same chunks: the largest layout all of them fit.
    const int n = (int) tokens.size();
    if (pf_base_ > 0) {
        // the cache's pieces freed for this read's buffers are mapped again rather than created anew (VramBudget pool)
        for (Engine * s = this; s; s = s->next_.get()) s->budget_.begin_pool();
        int want = (pf_big_ > pf_base_ && n >= 2 * pf_base_) ? pf_big_ : n > pf_small_ ? pf_base_ : pf_small_;
        // several GPUs: the pipeline is full only from the second chunk on, so a read in few big chunks leaves the
        // GPUs taking turns. Smaller chunks for shorter reads, bigger ones (more efficient per token) for long ones
        // (two V100s, cold reads: 16K 1,374 -> 1,616 tok/s with 4,096-token chunks; 8,192 stays best from ~48K)
        static const bool pipe_chunks = !getenv("BNK_PIPE_CHUNKS") || atoi(getenv("BNK_PIPE_CHUNKS")) != 0;
        if (next_ && pipe_chunks && want > pf_base_)
            want = n < 4 * pf_base_ ? pf_base_ : n < 24 * pf_base_ ? std::min(want, 2 * pf_base_) : want;
        // smaller chunks when VRAM is short (long contexts in every slot): slower, but the read goes through;
        // conversations are moved off the GPU only when even the smallest layout does not fit
        auto fits = [&](int N) {
            for (Engine * s = this; s; s = s->next_.get()) {
                DeviceScope d2(s->dev_);
                if (!s->try_layout(N)) return false;
            }
            return true;
        };
        int lay = 0;
        for (int pass = 0; pass < 2 && !lay; ++pass) {
            for (int N : {want, pf_base_, pf_small_})
                if (N <= want && fits(N)) { lay = N; break; }
            if (lay) break;
            bool room = pass == 0;
            for (Engine * s = this; s && room; s = s->next_.get()) {
                DeviceScope d2(s->dev_);
                if (!s->try_layout(pf_small_)) room = s->evict_idle(s->prefill_arena_bytes(pf_small_));
            }
            if (!room) throw std::runtime_error("not enough VRAM for the prompt buffers (" + budget_.describe() + ")");
        }
        if (lay < want && opt_.verbose)
            fprintf(stderr, "bnk: VRAM is short: reading this prompt in chunks of %d tokens (not %d)\n", lay, want);
        pt_lay = now_ms();
        for (Engine * s = this; s; s = s->next_.get()) {
            DeviceScope d2(s->dev_);
            s->pf_full_ = !s->disjoint_experts_ && (n >= opt_.stage_full_min || std::min(lay, n) >= opt_.prefetch_min);
            s->staging_fit();
            if (opt_.prefill_selective) s->pf_.prefetch_used.assign(model_.cfg.n_layer, {});
        }
        for (Engine * s = this; s; s = s->next_.get()) {
            DeviceScope d2(s->dev_);
            s->budget_.drain_pool();
        }
    }
    const double pt1 = now_ms();
    Engine * t = tail();
    // several stages: each non-head stage has its own worker so all N stages & PCIe links overlap concurrently
    static const bool pipe = !getenv("BNK_PIPE_PROMPT") || atoi(getenv("BNK_PIPE_PROMPT")) != 0;
    if (next_ && pipe) {
        for (Engine * s = next_.get(); s; s = s->next_.get())
            if (!s->worker_) s->worker_ = std::make_unique<Worker>();
    }
    // Chunks of even size: a read of a chunk and a bit would leave the later stages a tiny last chunk to overlap
    // with (2,100 tokens: 1,050 + 1,050 rather than 2,048 + 52). A read that fits one chunk stays whole: with the
    // experts on the tensor cores, a 603-token follow-up split in two measured 617-631 ms against 604 ms whole
    // (each chunk pays for its dense weights' dequantization); BNK_PIPE_PARTS=2 splits it anyway (it was worth
    // 14% with the grouped-GEMM expert path). BNK_PIPE_SPLIT=0 turns the even sizing off, N sets the shortest read.
    static const int split_min = getenv("BNK_PIPE_SPLIT") ? atoi(getenv("BNK_PIPE_SPLIT")) : 256;
    static const int min_parts = getenv("BNK_PIPE_PARTS") ? atoi(getenv("BNK_PIPE_PARTS")) : 1;
    // Parts of about n / 8 tokens (from 1,024 up to the usual chunk), at least 2, so that a read of one or a few
    // chunks' worth still overlaps the two stages: with the weights read in place (no per-chunk dequantization)
    // smaller chunks cost little. Qwen4-35B-A3B warm follow-ups: 1K -11%, 2K -20%, 4K -11%, 8K -13%, 16K -5%;
    // from 32K on the parts are the usual chunk (2,048 at 64K was 3% slower) (bench/qwen4/PLAN.md E8).
    // BNK_PIPE_TARGET=T: parts of at most T tokens instead; 0: off (one part per pf_max_ tokens, as before).
    static const int target = getenv("BNK_PIPE_TARGET") ? atoi(getenv("BNK_PIPE_TARGET")) : -1;
    int chunk = pf_max_;
    if (next_ && pipe && split_min > 0 && pf_max_ > 0 && n >= split_min && n >= 2 * opt_.prefill_min) {
        int parts = std::max(min_parts, (n + pf_max_ - 1) / pf_max_);
        // (automatic only where the dense weights are F16, read in place: a quantized model's chunks each pay their
        // dense weights' dequantization, which is why Flash-Next keeps whole chunks)
        const QMat & w0 = model_.layers[l0_].attn ? model_.layers[l0_].wq : model_.layers[l0_].wqkv;
        const bool f16_dense = w0.type == 1 /* GGML_TYPE_F16 */ && w0.layout == 0;
        const int tgt = target >= 0 ? target : f16_dense ? std::min(pf_max_, std::max(1024, n / 8)) : 0;
        if (tgt > 0) parts = std::max({parts, target < 0 ? 2 : 1, (n + tgt - 1) / tgt});
        chunk = std::max(opt_.prefill_min, (n + parts - 1) / parts);
    }
    // Elastic Temporary FP16 Prefill Mirror for long cold bnkv prompts (> kQsaBnkvStageToks = 32K, where bnkv
    // otherwise falls back to tiled staged dequant; for <= 32K bnkv_single_stage is already faster than VMM).
    static const bool allow_mirror = !getenv("BNK_NO_PF_MIRROR") || atoi(getenv("BNK_NO_PF_MIRROR")) == 0;
    static const int mirror_min = getenv("BNK_PF_MIRROR_MIN") ? atoi(getenv("BNK_PF_MIRROR_MIN")) : (kQsaBnkvStageToks + 1);
    if (allow_mirror && kv_bnkv() && pos() == 0 && pf_max_ > 0 && n >= mirror_min) {
        const Config & c = model_.cfg;
        const size_t row_b = (size_t) c.n_head_kv * c.head_dim * sizeof(half);
        const size_t layer_b = vmem_round((size_t) n * row_b);
        bool all_ok = true;
        for (Engine * s = this; s; s = s->next_.get()) {
            int n_att = 0;
            for (int st_i : s->states_) if (c.is_attn(s->phys_[st_i])) ++n_att;
            const size_t need = (size_t) n_att * 2 * layer_b;
            if (need == 0 || s->budget_.free() < need + (1536ull << 20)) { all_ok = false; break; }
        }
        if (all_ok) {
            try {
                for (Engine * s = this; s; s = s->next_.get()) {
                    DeviceScope d2(s->dev_);
                    if ((int) s->pf_mirror_k_.size() != s->n_state_) {
                        s->pf_mirror_k_.resize(s->n_state_);
                        s->pf_mirror_v_.resize(s->n_state_);
                        for (int st_i : s->states_)
                            if (c.is_attn(s->phys_[st_i])) {
                                s->pf_mirror_k_[st_i].reserve((size_t) opt_.max_ctx * row_b, &s->budget_, "bnkv prefill mirror");
                                s->pf_mirror_v_[st_i].reserve((size_t) opt_.max_ctx * row_b, &s->budget_, "bnkv prefill mirror");
                            }
                    }
                    for (int st_i : s->states_)
                        if (c.is_attn(s->phys_[st_i])) {
                            s->pf_mirror_k_[st_i].ensure((size_t) n * row_b);
                            s->pf_mirror_v_[st_i].ensure((size_t) n * row_b);
                        }
                    s->pf_mirror_cap_ = n;
                }
            } catch (...) {
                pf_mirror_release();
            }
        }
    }
    // layer-major groups of chunks when the read streams whole layers of non-resident experts (docs/
    // FLASH-NEXT-PREFILL-PLAN.md: a 64K Q8 read copied 1,386 GB, 94% of it an expert already copied for an earlier
    // chunk at the same layer): up to pf_group_tokens_ tokens a group, each layer's experts staged once for it
    const bool grouping = pf_max_ > 0 && group_wanted(tokens, i);
    if (grouping) group_xfer_ensure();
    const int HCg = model_.cfg.hc_dim();
    // the next group's chunk sizes from token i: chunks of `ch` while at least prefill_min tokens remain
    auto group_sizes = [&](size_t from, int ch) {
        std::vector<int> sz;
        size_t acc = 0;
        while (sz.size() < (size_t) kMaxGroupChunks && from + acc < tokens.size()) {
            const size_t left = tokens.size() - from - acc;
            if ((int) left < opt_.prefill_min) break;
            const int N = (int) std::min<size_t>(ch, left);
            if ((int) (acc + N) > pf_group_tokens_) break;
            sz.push_back(N);
            acc += N;
        }
        return sz;
    };
    size_t handed = 0;     // tokens given to the later stages so far
    bool posted = false;   // a chunk is with the worker (its progress not reported yet)
    int buf = 0;
    auto drain = [&]() {
        if (!posted) return;
        pf_wait_all();
        posted = false;
        if (on_prefill_progress && handed < tokens.size()) on_prefill_progress(handed, tokens.size());
    };
    // an error on this thread waits for all workers first: the caller resets the conversation on every stage next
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
        if (grouping && pf_max_ > 0 && chunked && i >= img_end) {
            const std::vector<int> sizes = group_sizes(i, next_ && pipe ? chunk : pf_max_);
            if (sizes.size() >= 2) {
                int total = 0;
                for (int N : sizes) total += N;
                const int32_t * tk = tokens.data() + i;
                const double c0 = now_ms();
                if (next_ && pipe) {
                    prefill_group_here(tk, sizes, buf);
                    if (interleave_decode) pf_wait_all();
                    else next_->worker_->wait();
                    if (posted && on_prefill_progress) on_prefill_progress(handed, tokens.size());
                    const int b = buf;
                    next_->worker_->post([next = next_.get(), tk, sizes, total, pos0, b, c0]() {
                        next->pf_post_group(tk, sizes, total, pos0, b, c0);
                    });
                    posted = true;
                    buf = (buf + 1) % kPfBufs;
                } else {
                    drain();
                    for (Engine * s = this; s; s = s->next_.get()) s->prefill_group_here(tk, sizes, 0);
                    for (int o = 0, k = 0; k < (int) sizes.size(); o += sizes[k++])
                        t->mtp_feed(t->pf_group_.as<float>() + (size_t) o * HCg, tk + o, sizes[k], pos0 + o);
                    pstats.ms += now_ms() - c0;
                    pstats.tokens += total;
                    pstats.chunks += (int64_t) sizes.size();
                }
                i += total;
                handed = i;
                if (!(next_ && pipe) && on_prefill_progress) on_prefill_progress(i, tokens.size());
                continue;
            }
        }
        if (pf_max_ > 0 && chunked && next_ && pipe) {
            const int N = (int) std::min<size_t>(chunk, left);
            const bool final_chunk = i + N >= tokens.size();
            const int32_t * tk = tokens.data() + i;
            const double c0 = now_ms();
            prefill_chunk_here(tk, N, buf, false);
            if (interleave_decode) pf_wait_all();
            else next_->worker_->wait();
            if (posted && on_prefill_progress) on_prefill_progress(handed, tokens.size());
            const int b = buf;
            next_->worker_->post([next = next_.get(), tk, N, pos0, b, c0, final_chunk]() {
                next->pf_post_chunk(tk, N, pos0, b, c0, final_chunk);
            });
            posted = true;
            buf = (buf + 1) % kPfBufs;
            i += N;
            handed = i;
            continue;
        }
        drain();   // a short tail or no pipeline: every stage idle first
        if (pf_max_ > 0 && chunked) {
            const int N = (int) std::min<size_t>(pf_max_, left);
            prefill_chunk(tokens.data() + i, N, i + N >= tokens.size());
            t->mtp_feed(t->pf_.res, tokens.data() + i, N, pos0);
            i += N;
        } else {
            const int T = (int) std::min<size_t>(kMaxWindow, left);
            forward(tokens.data() + i, T);
            t->mtp_feed(t->res_, tokens.data() + i, T, pos0);
            i += T;
        }
        handed = i;
        if (on_prefill_progress) on_prefill_progress(i, tokens.size());
    } catch (...) {
        settle();
        pf_mirror_release();
        throw;
    }
    if (posted) {
        pf_wait_all();
        if (on_prefill_progress) on_prefill_progress(handed, tokens.size());
    }
    pf_mirror_release();
    // the first token's logits are the last stage's last rows: other conversations decoded between the chunks may
    // have run through the first stages after this read's last chunk did
    for (Engine * s = this; s; s = s->next_.get()) s->last_T = t->last_T;
    if (grouping)   // the group rows' VRAM back to the expert cache
        for (Engine * s = this; s; s = s->next_.get()) {
            DeviceScope d2(s->dev_);
            s->pf_group_.shrink_to(0);
        }
    const double r0 = now_ms();
    rebalance();
    last_rebalance_ms = now_ms() - r0;
    if (pf_timing)
        fprintf(stderr, "bnk: read %zu tokens: setup %.0f ms (context %.0f, layout %.0f, staging %.0f), read %.0f ms, give-back %.0f ms "
                        "(%s), cache %.2f GiB\n", tokens.size(), pt1 - pt0, pt_ctx - pt0, pt_lay - pt_ctx, pt1 - pt_lay, r0 - pt1,
                last_rebalance_ms, rebalance_detail_.c_str(), cache_.bytes() / 1073741824.0);
    if (pf_timing) fprintf(stderr, "bnk:   VMM (both GPUs, ms): %s\n", vmem_timing_report().c_str());
}

int Engine::argmax(int t) {
    if (next_) return next_->argmax(t);
    DeviceScope ds(dev_);
    argmax_rows(logits_.p + (size_t) t * model_.cfg.n_vocab, 1, model_.cfg.n_vocab, argmax_dev_, st_);
    int32_t r;
    CUDA_CHECK(cudaMemcpyAsync(&r, argmax_dev_.p, 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    return r;
}

void Engine::argmax_all(int T, int32_t * out, int row0) {
    if (next_) return next_->argmax_all(T, out, row0);
    DeviceScope ds(dev_);
    argmax_rows(logits_.p + (size_t) row0 * model_.cfg.n_vocab, T, model_.cfg.n_vocab, argmax_dev_, st_);
    CUDA_CHECK(cudaMemcpyAsync(out, argmax_dev_.p, T * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void Engine::topk_rows_host(int row0, int T, int K, int32_t * ids, float * vals, double * z, float temp) {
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

void Engine::logits_rows_host(int T, float * out, int row0) {
    if (next_) return next_->logits_rows_host(T, out, row0);
    DeviceScope ds(dev_);
    CUDA_CHECK(cudaMemcpy(out, logits_.p + (size_t) row0 * model_.cfg.n_vocab, (size_t) T * model_.cfg.n_vocab * 4,
                          cudaMemcpyDeviceToHost));
}

void Engine::set_mtp_pending(const float * R_row_dev, int cell) {
    if (next_) return next_->set_mtp_pending(R_row_dev, cell);
    if (!mtp_.loaded()) return;
    DeviceScope ds(dev_);
    if (!cur_->mtp_R) CUDA_CHECK(cudaMalloc(&cur_->mtp_R, (size_t) model_.cfg.hc_dim() * 4));
    CUDA_CHECK(cudaMemcpyAsync(cur_->mtp_R, R_row_dev, (size_t) model_.cfg.hc_dim() * 4, cudaMemcpyDeviceToDevice, st_));
    cur_->mtp_cell = cell;
}

std::vector<float> Engine::logits_host(int t) {
    if (next_) return next_->logits_host(t);
    DeviceScope ds(dev_);
    std::vector<float> v(model_.cfg.n_vocab);
    CUDA_CHECK(cudaMemcpy(v.data(), logits_.p + (size_t) t * model_.cfg.n_vocab, v.size() * 4,
                          cudaMemcpyDeviceToHost));
    return v;
}

}  // namespace bnk
