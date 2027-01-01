#include "core/expert_cache.h"
#include "core/gguf_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <sys/mman.h>

#include "core/util.h"
#include "ggml.h"
#include "kernels/rfmt.h"
#include "kernels/rfmt_impl.h"

namespace bnk {

// The expert ranking from a routing-counts file (bnk's BNKC; empty when there is none).
Ranking load_ranking(const std::string & path, int n_layer, int n_expert) {
    Ranking r;
    if (path.empty()) return r;
    auto counts = load_counts(path, n_layer, n_expert);
    if (!counts.empty()) r = ranking_from_counts(counts, n_layer, n_expert);
    return r;
}

Ranking load_resident(const std::string & path, int n_layer, int n_expert) {
    Ranking r;
    FILE * f = path.empty() ? nullptr : fopen(path.c_str(), "rb");
    if (!f) return r;
    char magic[4];
    uint32_t h[4];
    if (fread(magic, 1, 4, f) == 4 && !memcmp(magic, "BNKR", 4) && fread(h, 4, 4, f) == 4 && h[0] == 1 &&
        h[1] == (uint32_t) n_layer && h[2] == (uint32_t) n_expert && h[3] <= (uint32_t) n_layer * n_expert) {
        std::vector<uint16_t> p((size_t) h[3] * 2);
        if (fread(p.data(), 2, p.size(), f) == p.size())
            for (size_t i = 0; i < h[3]; ++i)
                if (p[2 * i] < n_layer && p[2 * i + 1] < n_expert) r.emplace_back(p[2 * i], p[2 * i + 1]);
    }
    fclose(f);
    return r;
}

bool save_resident(const std::string & path, const Ranking & r, int n_layer, int n_expert) {
    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const uint32_t h[4] = {1, (uint32_t) n_layer, (uint32_t) n_expert, (uint32_t) r.size()};
    std::vector<uint16_t> p;
    p.reserve(r.size() * 2);
    for (auto [l, e] : r) { p.push_back((uint16_t) l); p.push_back((uint16_t) e); }
    bool ok = fwrite("BNKR", 1, 4, f) == 4 && fwrite(h, 4, 4, f) == 4 && fwrite(p.data(), 2, p.size(), f) == p.size();
    ok = fclose(f) == 0 && ok;
    return ok && rename(tmp.c_str(), path.c_str()) == 0;
}

Ranking warm_ranking(const std::string & counts_path, int n_layer, int n_expert, bool * warm) {
    if (warm) *warm = false;
    const std::vector<uint32_t> cvec = counts_path.empty() ? std::vector<uint32_t>{} : load_counts(counts_path, n_layer, n_expert);
    Ranking counts = cvec.empty() ? Ranking{} : ranking_from_counts(cvec, n_layer, n_expert);
    static const int warm_mode = getenv("BNK_WARM_START") ? atoi(getenv("BNK_WARM_START")) : 1;
    if (warm_mode == 0 || counts_path.empty()) return counts;
    Ranking r = load_resident(resident_path(counts_path), n_layer, n_expert);
    if (r.empty()) return counts;
    if (warm) *warm = true;
    r.insert(r.end(), counts.begin(), counts.end());
    return r;
}

Ranking ExpertCache::resident_ranking() const {
    Ranking r;
    for (int il = l0_; il < l1_; ++il)
        for (int e : slot_expert_[il])
            if (e >= 0) r.emplace_back(il, e);
    std::stable_sort(r.begin(), r.end(), [&](const auto & a, const auto & b) {
        return value(a.first, a.second) > value(b.first, b.second);
    });
    return r;
}

Ranking ranking_from_counts(const std::vector<uint32_t> & counts, int n_layer, int n_expert) {
    std::vector<int> idx((size_t) n_layer * n_expert);
    std::iota(idx.begin(), idx.end(), 0);
    // stable on (count desc, rank-within-layer asc, layer asc): equal counts interleave across layers
    std::vector<int> within((size_t) n_layer * n_expert);
    for (int il = 0; il < n_layer; ++il) {
        std::vector<int> e(n_expert);
        std::iota(e.begin(), e.end(), 0);
        std::stable_sort(e.begin(), e.end(), [&](int a, int b) {
            return counts[(size_t) il * n_expert + a] > counts[(size_t) il * n_expert + b];
        });
        for (int i = 0; i < n_expert; ++i) within[(size_t) il * n_expert + e[i]] = i;
    }
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (counts[a] != counts[b]) return counts[a] > counts[b];
        if (within[a] != within[b]) return within[a] < within[b];
        return a < b;
    });
    Ranking r;
    for (int i : idx) r.emplace_back(i / n_expert, i % n_expert);
    return r;
}

void merge_counts(std::vector<uint32_t> & delta, const std::vector<uint32_t> & old) {
    if (old.size() == delta.size())
        for (size_t i = 0; i < delta.size(); ++i) delta[i] += old[i];
    static const uint64_t cap = getenv("BNK_COUNTS_CAP") ? strtoull(getenv("BNK_COUNTS_CAP"), nullptr, 10) : (1ull << 28);
    if (!cap) return;
    for (;;) {
        uint64_t total = 0;
        for (uint32_t v : delta) total += v;
        if (total <= cap) break;
        for (auto & v : delta) v >>= 1;
    }
}

bool save_counts(const std::string & path, const std::vector<uint32_t> & counts, int n_layer, int n_expert) {
    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const uint32_t h[3] = {1, (uint32_t) n_layer, (uint32_t) n_expert};
    fwrite("BNKC", 1, 4, f);
    fwrite(h, 4, 3, f);
    fwrite(counts.data(), 4, counts.size(), f);
    fclose(f);
    return rename(tmp.c_str(), path.c_str()) == 0;
}

std::vector<uint32_t> load_counts(const std::string & path, int n_layer, int n_expert) {
    std::vector<uint32_t> c;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return c;
    char magic[4];
    uint32_t h[3];
    if (fread(magic, 1, 4, f) == 4 && !memcmp(magic, "BNKC", 4) && fread(h, 4, 3, f) == 3 &&
        (int) h[1] == n_layer && (int) h[2] == n_expert) {
        c.resize((size_t) n_layer * n_expert);
        if (fread(c.data(), 4, c.size(), f) != c.size()) c.clear();
    }
    fclose(f);
    return c;
}

// DMA the blobs of (slot, expert) pairs into their R slots. Layers already stored in R-layout in the host store
// copy directly into the destination VRAM slot with zero staging buffer and zero GPU repack kernel; ggml blobs
// stage and repack in batches.
void ExpertCache::fill(int il, const std::vector<int> & slots, const std::vector<int> & experts, cudaStream_t s) {
    const LayerWeights & L = m_->layers[il];
    const Config & c = m_->cfg;
    const size_t bb = st_->blob_bytes(il);
    const bool direct_rlay = st_->is_rlay(il);
    std::vector<uint8_t *> dst(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) dst[i] = layer_base_[il] + (size_t) slots[i] * sb_[il];
    // Fast path: host store already holds R-layout blobs -> direct PCIe DMA straight into cache slots;
    // identity BF16 rows without a host copy also copy straight from the mapped file with zero repack.
    const bool direct_bf16 = (L.gate_type == GGML_TYPE_BF16 && L.up_type == GGML_TYPE_BF16 && L.down_type == GGML_TYPE_BF16);
    std::vector<size_t> staged_idx;
    if (direct_rlay) {
        if (direct_bf16 && fast_read()) {
            std::vector<std::pair<const void *, size_t>> ranges;
            for (size_t i = 0; i < slots.size(); ++i) {
                const int e = experts[i];
                if (!st_->blob(il, e)) {
                    ranges.push_back({L.gate_src + (size_t) e * L.gate_bytes, L.gate_bytes});
                    ranges.push_back({L.up_src + (size_t) e * L.up_bytes, L.up_bytes});
                    ranges.push_back({L.down_src + (size_t) e * L.down_bytes, L.down_bytes});
                }
            }
            if (!ranges.empty()) prefetch_mapped(ranges, 8);
        }
        for (size_t i = 0; i < slots.size(); ++i) {
            if (const uint8_t * src = st_->blob(il, experts[i])) {
                CUDA_CHECK(cudaMemcpyAsync(dst[i], src, sb_[il], cudaMemcpyHostToDevice, s));
            } else if (direct_bf16) {
                const int e = experts[i];
                CUDA_CHECK(cudaMemcpyAsync(dst[i], L.gate_src + (size_t) e * L.gate_bytes, L.gate_bytes, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(dst[i] + L.gate_bytes, L.up_src + (size_t) e * L.up_bytes, L.up_bytes, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(dst[i] + L.gate_bytes + L.up_bytes, L.down_src + (size_t) e * L.down_bytes, L.down_bytes,
                                           cudaMemcpyHostToDevice, s));
            } else {
                staged_idx.push_back(i);
            }
        }
        if (staged_idx.empty()) {
            CUDA_CHECK(cudaStreamSynchronize(s));
            return;
        }
    } else {
        staged_idx.resize(slots.size());
        std::iota(staged_idx.begin(), staged_idx.end(), 0);
    }
    if (bb > stage_bytes_ || !stage_) throw std::runtime_error("expert cache: a blob larger than the stage");
    const size_t grb = ggml_row_size((ggml_type) L.gate_type, c.n_embd), drb = ggml_row_size((ggml_type) L.down_type, c.n_ff_exp);
    // VRAM-only experts are read from the mapping, which is MADV_RANDOM (4 KiB faults, no readahead: DeepSeek's cold
    // start spent ~400 s here): read their file ranges into the page cache in bulk first
    if (fast_read()) {
        std::vector<std::pair<const void *, size_t>> ranges;
        for (size_t idx : staged_idx) {
            const int e = experts[idx];
            if (!st_->blob(il, e)) {
                ranges.push_back({L.gate_src + (size_t) e * L.gate_bytes, L.gate_bytes});
                ranges.push_back({L.up_src + (size_t) e * L.up_bytes, L.up_bytes});
                ranges.push_back({L.down_src + (size_t) e * L.down_bytes, L.down_bytes});
            }
        }
        if (!ranges.empty()) prefetch_mapped(ranges, 8);
    }
    std::vector<uint8_t *> batch_dst(stage_n_);
    for (size_t i0 = 0; i0 < staged_idx.size(); i0 += stage_n_) {
        const int n = (int) std::min<size_t>(stage_n_, staged_idx.size() - i0);
        for (int j = 0; j < n; ++j) {
            const size_t idx = staged_idx[i0 + j];
            const int e = experts[idx];
            batch_dst[j] = dst[idx];
            uint8_t * sg = stage_ + (size_t) j * bb;
            if (const uint8_t * src = st_->blob(il, e)) {
                CUDA_CHECK(cudaMemcpyAsync(sg, src, bb, cudaMemcpyHostToDevice, s));
            } else {   // no host copy (a VRAM-only expert): the three matrices straight from the mapped file
                CUDA_CHECK(cudaMemcpyAsync(sg, L.gate_src + (size_t) e * L.gate_bytes, L.gate_bytes, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(sg + L.gate_bytes, L.up_src + (size_t) e * L.up_bytes, L.up_bytes, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(sg + L.gate_bytes + L.up_bytes, L.down_src + (size_t) e * L.down_bytes, L.down_bytes,
                                           cudaMemcpyHostToDevice, s));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(dst_ptrs_, batch_dst.data(), n * sizeof(uint8_t *), cudaMemcpyHostToDevice, s));
        moe_repack_blobs(stage_, bb, dst_ptrs_, n, c.n_ff_exp, c.n_embd, L.gate_type, grb, L.down_type, drb, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
}

void ExpertCache::fill_blobs(const std::vector<uint8_t *> & dst, const std::vector<const uint8_t *> & src, size_t bb,
                             int gate_type, int down_type, cudaStream_t s) {
    const Config & c = m_->cfg;
    if (bb > stage_bytes_) throw std::runtime_error("expert cache: a blob larger than the stage");
    const size_t grb = ggml_row_size((ggml_type) gate_type, c.n_embd), drb = ggml_row_size((ggml_type) down_type, c.n_ff_exp);
    for (size_t i0 = 0; i0 < dst.size(); i0 += stage_n_) {
        const int n = (int) std::min<size_t>(stage_n_, dst.size() - i0);
        for (int j = 0; j < n; ++j)
            CUDA_CHECK(cudaMemcpyAsync(stage_ + (size_t) j * bb, src[i0 + j], bb, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(dst_ptrs_, dst.data() + i0, n * sizeof(uint8_t *), cudaMemcpyHostToDevice, s));
        moe_repack_blobs(stage_, bb, dst_ptrs_, n, c.n_ff_exp, c.n_embd, gate_type, grb, down_type, drb, s);
        // the stage is reused by the next batch: let this one finish first
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
}

ExpertCache::LentSet::~LentSet() {
    if (pool) {
        if (pinned) cudaHostUnregister(pool);
        munmap(pool, cap);
        pool = nullptr;
        cap = 0;
        pinned = false;
    }
}

bool ExpertCache::LentSet::prealloc(size_t bytes, bool pin) {
    if (bytes == 0) return true;
    const size_t alloc_b = (bytes + (16ull << 20) - 1) & ~((16ull << 20) - 1);
    if (pool && cap >= alloc_b && (!pin || pinned)) return true;
    if (pool) {
        if (pinned) cudaHostUnregister(pool);
        munmap(pool, cap);
        pool = nullptr;
        cap = 0;
        pinned = false;
    }
    void * p = mmap(nullptr, alloc_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return false;
    madvise(p, alloc_b, MADV_NOHUGEPAGE);
    constexpr int kTouchTh = 16;
    std::vector<std::thread> th;
    th.reserve(kTouchTh);
    for (int t = 0; t < kTouchTh; ++t) {
        const size_t a = (alloc_b * (size_t) t / kTouchTh) & ~(size_t) 4095;
        const size_t b = (alloc_b * (size_t) (t + 1) / kTouchTh) & ~(size_t) 4095;
        th.emplace_back([p, a, b]() {
            volatile uint8_t * q = (volatile uint8_t *) p;
            for (size_t off = a; off < b; off += 4096) q[off] = 0;
        });
    }
    for (auto & t : th) t.join();
    pool = (uint8_t *) p;
    cap = alloc_b;
    pinned = false;
    if (pin) {
        if (cudaHostRegister(pool, cap, cudaHostRegisterPortable) == cudaSuccess) pinned = true;
        else cudaGetLastError();
    }
    return true;
}

ExpertCache::~ExpertCache() {
    if (copier_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(hq_mu_);
            hq_stop_ = true;
        }
        hq_cv_.notify_all();
        copier_.join();
    }
    if (copy_) cudaStreamSynchronize(copy_);
    if (copy_d2h_) cudaStreamSynchronize(copy_d2h_);
    if (xchg_done_) cudaEventDestroy(xchg_done_);
    for (auto & x : xs_) {
        if (x->d2h_done) cudaEventDestroy(x->d2h_done);
        if (x->done) cudaEventDestroy(x->done);
    }
    if (counts_host_) cudaFreeHost(counts_host_);
    for (int i = 0; i < 2; ++i) {
        if (lend_bounce_[i]) cudaFreeHost(lend_bounce_[i]);
        if (lend_ev_[i]) cudaEventDestroy(lend_ev_[i]);
    }
    if (swap_stage_) cudaFree(swap_stage_);
    if (swap_ptrs_) cudaFree(swap_ptrs_);
    if (stage_) cudaFree(stage_);
    if (dst_ptrs_) cudaFree(dst_ptrs_);
    for (auto & p : pending_) cudaEventDestroy(p.done);
    if (copy_d2h_) cudaStreamDestroy(copy_d2h_);
    if (copy_) cudaStreamDestroy(copy_);
    if (slot_of_dev_) cudaFree(slot_of_dev_);
}

size_t ExpertCache::bytes() const {
    size_t b = 0;
    for (const auto & lb : layer_buf_) b += lb.mapped();
    return b + cold_bytes_;
}

static constexpr float kCacheNFast = 450.f;     // ~75 tokens x 6 experts: fast local working set
static constexpr float kCacheNSlow = 16000.f;   // ~2700 tokens x 6 experts: long-term global frequency
static constexpr float kCacheWFast = 0.65f;     // responsive local-shift weight while keeping long-term memory

float ExpertCache::value(int il, int e) const {
    const size_t i = (size_t) il * n_expert_ + e;
    const float r = rank_value_.empty() ? 0.f : rank_value_[i];
    if (score_.empty()) return r;
    if (dual_scores_ && !slow_score_.empty())
        return (slow_score_[i] / kCacheNSlow) + kCacheWFast * (score_[i] / kCacheNFast) + 1e-6f * r;
    return score_[i] + 1e-3f * r;  // legacy routing frequency, the initial ranking breaking ties
}

void ExpertCache::seed_counts(const std::vector<uint32_t> & counts) {
    dual_scores_ = env_int("BNK_CACHE_DUAL", 0) != 0;
    if (!dual_scores_ || counts.size() < (size_t) n_layer_ * n_expert_) return;
    const size_t NN = (size_t) n_layer_ * n_expert_;
    score_.assign(NN, 0.f);
    slow_score_.assign(NN, 0.f);
    // Respect the loaded warm resident set: anchor resident experts to at least the layer's average resident prior
    // so historical BNKC counts never trigger churn against a live BNKR working set, while still providing relative
    // ordering among cold/resident experts.
    const float res_floor = kCacheNSlow / (float) std::max(1, n_expert_);
    for (int il = 0; il < n_layer_; ++il) {
        const uint32_t * lc = counts.data() + (size_t) il * n_expert_;
        double tot = 0.0;
        for (int e = 0; e < n_expert_; ++e) tot += (double) lc[e];
        const double inv = tot > 0.0 ? (1.0 / tot) : 0.0;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * n_expert_ + e;
            const float seeded = (float) ((double) lc[e] * inv * kCacheNSlow);
            const bool is_res = !slot_of_host_.empty() && slot_of_host_[i] >= 0;
            slow_score_[i] = is_res ? std::max(seeded, res_floor) : std::min(seeded, res_floor * 0.75f);
            score_[i] = 0.f;
        }
    }
}

void ExpertCache::ingest_prompt_counts(const std::vector<uint32_t> & counts) {
    if (counts.size() < (size_t) n_layer_ * n_expert_) return;
    const size_t NN = (size_t) n_layer_ * n_expert_;
    if (score_.size() != NN) score_.assign(NN, 0.f);
    if (dual_scores_ && slow_score_.size() != NN) slow_score_.assign(NN, 0.f);
    for (int il = l0_; il < l1_; ++il) {
        const uint32_t * lc = counts.data() + (size_t) il * n_expert_;
        uint64_t R = 0;
        for (int e = 0; e < n_expert_; ++e) R += lc[e];
        if (R == 0) continue;
        if (dual_scores_) {
            // Feed prompt counts into the fast window (capped to 1.5*kCacheNFast) and gently into slow_score_
            // (capped to 1500 routings) so prompt-hot experts promote quickly without overwriting the long-term set.
            const float R_fast = std::min((float) R, 1.5f * kCacheNFast);
            const float fast_scale = R_fast / (float) R;
            const float df = expf(-R_fast / kCacheNFast);
            const float R_slow = std::min((float) R, 1500.f);
            const float slow_scale = R_slow / (float) R;
            const float ds = expf(-R_slow / kCacheNSlow);
            for (int e = 0; e < n_expert_; ++e) {
                const size_t i = (size_t) il * n_expert_ + e;
                const float d = (float) lc[e];
                score_[i] = score_[i] * df + d * fast_scale;
                slow_score_[i] = slow_score_[i] * ds + d * slow_scale;
            }
        } else {
            const float scale = std::min(1.f, 200.f / (float) R);
            for (int e = 0; e < n_expert_; ++e) {
                const size_t i = (size_t) il * n_expert_ + e;
                score_[i] = score_[i] * 0.5f + (float) lc[e] * scale;
            }
        }
    }
}

// Maps the experts whose swap copies finished (with `wait`, waits for every in-flight copy first).
void ExpertCache::finish_pending(cudaStream_t s, bool wait) {
    if (wait && copy_) CUDA_CHECK(cudaStreamSynchronize(copy_));
    for (size_t i = 0; i < pending_.size();) {
        Pending & p = pending_[i];
        if (cudaEventQuery(p.done) != cudaSuccess) { ++i; continue; }
        int32_t sl = p.slot;
        CUDA_CHECK(cudaMemcpyAsync(slot_of_dev_ + (size_t) p.il * n_expert_ + p.expert, &sl, 4, cudaMemcpyHostToDevice, s));
        slot_of_host_[(size_t) p.il * n_expert_ + p.expert] = p.slot;
        busy_[(size_t) p.il * n_expert_ + p.expert] = 0;
        if (p.was_empty) {
            ++resident_;
            ++resident_l_[p.il];
        }
        cudaEventDestroy(p.done);
        pending_[i] = pending_.back();
        pending_.pop_back();
        ++swaps_done;
    }
}

void ExpertCache::adapt_init(int max_swaps) {
    if (copy_) return;
    const size_t NN = (size_t) n_layer_ * n_expert_;
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_d2h_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaHostAlloc((void **) &counts_host_, NN * sizeof(uint32_t), cudaHostAllocDefault));
    // the staging for swaps in flight is allocated outside the VRAM budget: skipped completely when every owned
    // layer is already stored in R-layout inside st_ (zero-repack direct DMA into the cache slot)
    swap_n_ = std::max(max_swaps, 1);
    if (!all_rlay_) {
        while (cudaMalloc(&swap_stage_, stage_bytes_ * swap_n_) != cudaSuccess) {
            cudaGetLastError();
            if (swap_n_ == 1) throw std::runtime_error("expert cache: no VRAM for swap staging");
            swap_n_ = std::max(1, swap_n_ / 2);
        }
        CUDA_CHECK(cudaMalloc(&swap_ptrs_, sizeof(uint8_t *) * swap_n_));
    }
    for (int i = swap_n_ - 1; i >= 0; --i) stage_free_.push_back(i);
    last_counts_.assign(NN, 0);
    dual_scores_ = env_int("BNK_CACHE_DUAL", 0) != 0;
    if (score_.size() != NN) score_.assign(NN, 0.f);
    if (dual_scores_ && slow_score_.size() != NN) {
        slow_score_.assign(NN, 0.f);
        // If no BNKC counts were seeded, give a mild tie-break prior from rank_value_
        if (!rank_value_.empty())
            for (size_t i = 0; i < NN; ++i) slow_score_[i] = rank_value_[i] * 12.f;
    }
    busy_.assign(NN, 0);
}

// Dual-timescale routing-normalized EMA: invariant to verify window size T and immune to 2-hit cold thrashing.
void ExpertCache::update_scores(const uint32_t * counts_dev, cudaStream_t s) {
    const size_t NN = (size_t) n_layer_ * n_expert_;
    CUDA_CHECK(cudaMemcpyAsync(counts_host_, counts_dev, NN * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (!dual_scores_) {
        for (size_t i = 0; i < NN; ++i) {
            const uint32_t v = counts_host_[i];
            const uint32_t d = v - last_counts_[i];
            score_[i] = score_[i] * 0.97f + (float) d;
            last_counts_[i] = v;
        }
        return;
    }
    for (int il = l0_; il < l1_; ++il) {
        const size_t base = (size_t) il * n_expert_;
        uint64_t R = 0;
        for (int e = 0; e < n_expert_; ++e) R += (uint32_t) (counts_host_[base + e] - last_counts_[base + e]);
        if (R == 0) continue;
        const float df = expf(-(float) R / kCacheNFast);
        const float ds = expf(-(float) R / kCacheNSlow);
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = base + e;
            const uint32_t v = counts_host_[i];
            const uint32_t d = v - last_counts_[i];
            score_[i] = score_[i] * df + (float) d;
            slow_score_[i] = slow_score_[i] * ds + (float) d;
            last_counts_[i] = v;
        }
    }
}

// per layer: the hottest non-resident expert vs the coldest resident one (an empty slot first), best gains first
std::vector<ExpertCache::Cand> ExpertCache::plan_swaps() const {
    std::vector<Cand> cands;
    for (int il = l0_; il < l1_; ++il) {
        if (slot_expert_[il].empty()) continue;
        int best = -1, worst_slot = -1;
        float best_v = -1.f, worst_v = 0.f;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t idx = (size_t) il * n_expert_ + e;
            if (slot_of_host_[idx] < 0 && !busy_[idx]) {
                const float v = dual_scores_ ? value(il, e) : score_[idx];
                if (best < 0 || v > best_v) { best = e; best_v = v; }
            }
        }
        for (int sl = 0; sl < (int) slot_expert_[il].size(); ++sl) {
            const int e = slot_expert_[il][sl];
            if (e >= 0 && busy_[(size_t) il * n_expert_ + e]) continue;
            const float v = e < 0 ? -1.f : (dual_scores_ ? value(il, e) : score_[(size_t) il * n_expert_ + e]);
            if (worst_slot < 0 || v < worst_v) {
                worst_slot = sl;
                worst_v = v;
            }
        }
        if (best < 0 || worst_slot < 0) continue;
        const bool empty = slot_expert_[il][worst_slot] < 0;
        if (dual_scores_) {
            const size_t bi = (size_t) il * n_expert_ + best;
            if (empty) {
                if (best_v > 0.f) cands.push_back({best_v + 1e6f, il, worst_slot, best});
                continue;
            }
            // Admission hysteresis: block 1-hit noise (< 2.0) while adapting rapidly on genuine topic shifts.
            if (score_[bi] >= 2.0f && best_v > worst_v * 1.12f + 0.0002f)
                cands.push_back({best_v - worst_v, il, worst_slot, best});
        } else {
            const float gain = best_v - (empty ? 0.f : worst_v);
            if (gain > 1.5f || (empty && best_v > 0.f)) cands.push_back({gain + (empty ? 1e6f : 0.f), il, worst_slot, best});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) { return a.gain > b.gain; });
    return cands;
}

int ExpertCache::adapt(const uint32_t * counts_dev, cudaStream_t s, int max_swaps) {
    adapt_init(max_swaps);
    // 1. map the experts whose copies finished
    finish_pending(s, false);
    // 2. decayed routing frequency
    update_scores(counts_dev, s);
    if (max_swaps <= 0 || !pending_.empty()) return 0;
    // 3. per layer: the hottest non-resident vs the coldest resident (an empty slot first)
    const std::vector<Cand> cands = plan_swaps();
    int started = 0;
    for (const Cand & c : cands) {
        if (started >= max_swaps || started >= swap_n_) break;
        const int old = slot_expert_[c.il][c.slot];
        if (old >= 0) {
            int32_t minus1 = -1;
            CUDA_CHECK(cudaMemcpyAsync(slot_of_dev_ + (size_t) c.il * n_expert_ + old, &minus1, 4, cudaMemcpyHostToDevice, s));
            slot_of_host_[(size_t) c.il * n_expert_ + old] = -1;
        }
        cudaEvent_t unmapped;
        CUDA_CHECK(cudaEventCreateWithFlags(&unmapped, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(unmapped, s));
        CUDA_CHECK(cudaStreamWaitEvent(copy_, unmapped, 0));
        cudaEventDestroy(unmapped);
        {
            uint8_t * dst = layer_base_[c.il] + (size_t) c.slot * sb_[c.il];
            if (st_->is_rlay(c.il)) {
                moe_copy_direct(dst, st_->blob(c.il, c.in), sb_[c.il], copy_);
            } else {
                const Config & cf = m_->cfg;
                const LayerWeights & L = m_->layers[c.il];
                const size_t bb = st_->blob_bytes(c.il);
                uint8_t * stg = swap_stage_ + (size_t) started * stage_bytes_;
                CUDA_CHECK(cudaMemcpyAsync(stg, st_->blob(c.il, c.in), bb, cudaMemcpyHostToDevice, copy_));
                CUDA_CHECK(cudaMemcpyAsync(swap_ptrs_ + started, &dst, sizeof(uint8_t *), cudaMemcpyHostToDevice, copy_));
                moe_repack_blobs(stg, bb, swap_ptrs_ + started, 1, cf.n_ff_exp, cf.n_embd, L.gate_type,
                                 ggml_row_size((ggml_type) L.gate_type, cf.n_embd), L.down_type,
                                 ggml_row_size((ggml_type) L.down_type, cf.n_ff_exp), copy_);
            }
        }
        Pending p{c.il, c.slot, c.in, old < 0, nullptr};
        CUDA_CHECK(cudaEventCreateWithFlags(&p.done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(p.done, copy_));
        pending_.push_back(p);
        slot_expert_[c.il][c.slot] = c.in;
        busy_[(size_t) c.il * n_expert_ + c.in] = 1;
        ++started;
    }
    return started;
}

void ExpertCache::wait_exchanges(cudaStream_t s) {
    if (xchg_done_) CUDA_CHECK(cudaStreamWaitEvent(s, xchg_done_, 0));
}

// the helper thread: a leaving expert's three matrices from the mapped model file into its spare blob
void ExpertCache::copier_main() {
    for (;;) {
        Exchange * x;
        {
            std::unique_lock<std::mutex> lk(hq_mu_);
            hq_cv_.wait(lk, [&] { return hq_stop_ || !hq_.empty(); });
            if (hq_stop_ && hq_.empty()) return;
            x = hq_.front();
            hq_.pop_front();
        }
        const LayerWeights & L = m_->layers[x->il];
        uint8_t * dst = xstore_->blob_mut(x->il, x->blob);
        if (xstore_->is_rlay(x->il)) {
            const Config & cf = m_->cfg;
            const RLayout & gl = xstore_->gate_layout(x->il);
            const RLayout & dl = xstore_->down_layout(x->il);
            const size_t grb = L.gate_bytes / (size_t) cf.n_ff_exp, drb = L.down_bytes / (size_t) cf.n_embd;
            const uint8_t * gs = L.gate_src + (size_t) x->out * L.gate_bytes;
            const uint8_t * us = L.up_src + (size_t) x->out * L.up_bytes;
            const uint8_t * ds = L.down_src + (size_t) x->out * L.down_bytes;
            uint8_t * ud = dst + xstore_->gate_bytes(x->il);
            uint8_t * dd = ud + xstore_->up_bytes(x->il);
            for (int r = 0; r < cf.n_ff_exp; ++r) {
                rfmt_repack_row(gl, gs + (size_t) r * grb, dst + (size_t) r * gl.row_bytes);
                rfmt_repack_row(gl, us + (size_t) r * grb, ud + (size_t) r * gl.row_bytes);
            }
            for (int r = 0; r < cf.n_embd; ++r)
                rfmt_repack_row(dl, ds + (size_t) r * drb, dd + (size_t) r * dl.row_bytes);
        } else {
            memcpy(dst, L.gate_src + (size_t) x->out * L.gate_bytes, L.gate_bytes);
            memcpy(dst + L.gate_bytes, L.up_src + (size_t) x->out * L.up_bytes, L.up_bytes);
            memcpy(dst + L.gate_bytes + L.up_bytes, L.down_src + (size_t) x->out * L.down_bytes, L.down_bytes);
        }
        x->host_done.store(1, std::memory_order_release);
    }
}

void ExpertCache::advance_exchanges(cudaStream_t s, ExpertStore & store) {
    if (lent_depth_ > 0 || xs_.empty()) return;
    // 1. exchanges whose GPU copy finished: map incoming expert and release its host blob
    for (size_t i = 0; i < xs_.size();) {
        Exchange & x = *xs_[i];
        if (!x.gpu_started || cudaEventQuery(x.done) != cudaSuccess) { ++i; continue; }
        int32_t sl = x.slot;
        CUDA_CHECK(cudaMemcpyAsync(slot_of_dev_ + (size_t) x.il * n_expert_ + x.in, &sl, 4, cudaMemcpyHostToDevice, s));
        slot_of_host_[(size_t) x.il * n_expert_ + x.in] = x.slot;
        store.release(x.il, x.in);
        busy_[(size_t) x.il * n_expert_ + x.in] = 0;
        if (x.out >= 0) busy_[(size_t) x.il * n_expert_ + x.out] = 0;
        else { ++resident_; ++resident_l_[x.il]; }
        stage_free_.push_back(x.stage);
        cudaEventDestroy(x.done);
        xs_[i] = std::move(xs_.back());
        xs_.pop_back();
        ++swaps_done;
    }
    // 2. exchanges whose leaving expert finished D2H: unmap it and start H2D copy into the slot
    for (auto & xp : xs_) {
        Exchange & x = *xp;
        if (x.gpu_started || stage_free_.empty()) continue;
        if (x.d2h_done) {
            if (cudaEventQuery(x.d2h_done) != cudaSuccess) continue;
            cudaEventDestroy(x.d2h_done);
            x.d2h_done = nullptr;
            x.host_done.store(1, std::memory_order_release);
        }
        if (!x.host_done.load(std::memory_order_acquire)) continue;
        if (x.out >= 0) {
            store.assign(x.il, x.out, x.blob);
            int32_t minus1 = -1;
            CUDA_CHECK(cudaMemcpyAsync(slot_of_dev_ + (size_t) x.il * n_expert_ + x.out, &minus1, 4, cudaMemcpyHostToDevice, s));
            slot_of_host_[(size_t) x.il * n_expert_ + x.out] = -1;
        }
        cudaEvent_t unmapped;
        CUDA_CHECK(cudaEventCreateWithFlags(&unmapped, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(unmapped, s));
        CUDA_CHECK(cudaStreamWaitEvent(copy_, unmapped, 0));
        cudaEventDestroy(unmapped);
        x.stage = stage_free_.back();
        stage_free_.pop_back();
        const uint8_t * src = store.blob(x.il, x.in);
        if (!src) throw std::runtime_error("expert cache: the incoming expert has no host copy");
        uint8_t * dst = layer_base_[x.il] + (size_t) x.slot * sb_[x.il];
        if (store.is_rlay(x.il)) {
            CUDA_CHECK(cudaMemcpyAsync(dst, src, sb_[x.il], cudaMemcpyHostToDevice, copy_));
        } else {
            const Config & cf = m_->cfg;
            const LayerWeights & L = m_->layers[x.il];
            const size_t bb = store.blob_bytes(x.il);
            uint8_t * stg = swap_stage_ + (size_t) x.stage * stage_bytes_;
            CUDA_CHECK(cudaMemcpyAsync(stg, src, bb, cudaMemcpyHostToDevice, copy_));
            CUDA_CHECK(cudaMemcpyAsync(swap_ptrs_ + x.stage, &dst, sizeof(uint8_t *), cudaMemcpyHostToDevice, copy_));
            moe_repack_blobs(stg, bb, swap_ptrs_ + x.stage, 1, cf.n_ff_exp, cf.n_embd, L.gate_type,
                             ggml_row_size((ggml_type) L.gate_type, cf.n_embd), L.down_type,
                             ggml_row_size((ggml_type) L.down_type, cf.n_ff_exp), copy_);
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&x.done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(x.done, copy_));
        slot_expert_[x.il][x.slot] = x.in;
        x.gpu_started = true;
        if (!xchg_done_) CUDA_CHECK(cudaEventCreateWithFlags(&xchg_done_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(xchg_done_, copy_));
    }
}

int ExpertCache::adapt_exchange(const uint32_t * counts_dev, cudaStream_t s, int max_swaps, ExpertStore & store) {
    if (lent_depth_ > 0) throw std::runtime_error("expert cache: adapt_exchange called while cache pages are lent");
    adapt_init(max_swaps);
    xstore_ = &store;
    if (!copier_.joinable()) copier_ = std::thread([this] { copier_main(); });
    advance_exchanges(s, store);
    // 3. new exchanges from the routing counts, each with a spare host blob for its leaving expert
    update_scores(counts_dev, s);
    if (max_swaps <= 0) return 0;
    int started = 0;
    for (const Cand & c : plan_swaps()) {
        if ((int) xs_.size() >= max_swaps || (int) xs_.size() >= swap_n_) break;
        const int out = slot_expert_[c.il][c.slot];
        int blob = -1;
        if (out >= 0 && (blob = store.take_blob(c.il)) < 0) continue;   // no spare blob in this layer right now
        auto x = std::make_unique<Exchange>();
        x->il = c.il; x->slot = c.slot; x->in = c.in; x->out = out; x->blob = blob; x->stage = -1;
        busy_[(size_t) c.il * n_expert_ + c.in] = 1;
        if (out >= 0) {
            busy_[(size_t) c.il * n_expert_ + out] = 1;
            if (store.is_rlay(c.il)) {
                // Direct VRAM -> pinned RAM D2H copy on dedicated copy_d2h_ stream (full-duplex with Step 2 H2D!).
                const uint8_t * vsrc = layer_base_[c.il] + (size_t) c.slot * sb_[c.il];
                uint8_t * hdst = store.blob_mut(c.il, blob);
                CUDA_CHECK(cudaMemcpyAsync(hdst, vsrc, sb_[c.il], cudaMemcpyDeviceToHost, copy_d2h_));
                CUDA_CHECK(cudaEventCreateWithFlags(&x->d2h_done, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventRecord(x->d2h_done, copy_d2h_));
            } else {
                std::lock_guard<std::mutex> lk(hq_mu_);
                hq_.push_back(x.get());
                ++started;
            }
        } else {
            x->host_done.store(1);   // an empty slot: nothing leaves
        }
        xs_.push_back(std::move(x));
    }
    if (started) hq_cv_.notify_all();
    return (int) xs_.size();
}

// the ranking's pairs of layers [l0, l1), completed with every remaining pair of those layers
static Ranking complete_ranking(const Ranking & rank, int n_layer, int n_expert, int l0 = 0, int l1 = -1) {
    if (l1 < 0) l1 = n_layer;
    std::vector<char> seen((size_t) n_layer * n_expert, 0);
    Ranking full;
    for (auto [l, e] : rank)
        if (l >= l0 && l < l1 && e >= 0 && e < n_expert && !seen[(size_t) l * n_expert + e]) {
            seen[(size_t) l * n_expert + e] = 1;
            full.emplace_back(l, e);
        }
    for (int e = 0; e < n_expert; ++e)
        for (int l = l0; l < l1; ++l)
            if (!seen[(size_t) l * n_expert + e]) full.emplace_back(l, e);
    return full;
}

size_t ExpertCache::slot_bytes(const Model & m, int il) {
    const LayerWeights & L = m.layers[il];
    return slot_bytes_for(m, L.gate_type, L.down_type);
}

size_t ExpertCache::slot_bytes_for(const Model & m, int gate_type, int down_type) {
    const RLayout gl = r_layout(gate_type, m.cfg.n_embd), dl = r_layout(down_type, m.cfg.n_ff_exp);
    return ((size_t) 2 * m.cfg.n_ff_exp * gl.row_bytes + (size_t) m.cfg.n_embd * dl.row_bytes + 63) / 64 * 64;
}

Ranking complete_ranking_public(const Ranking & rank, int n_layer, int n_expert, int l0, int l1) {
    return complete_ranking(rank, n_layer, n_expert, l0, l1);
}

// pairs in ranking order while they fit; a layer's region is mapped in whole granules
static std::vector<int> plan_slots(const Model & m, size_t budget, const Ranking & full) {
    std::vector<int> slots(m.cfg.n_layer, 0);
    std::vector<size_t> sb(m.cfg.n_layer);
    for (int l = 0; l < m.cfg.n_layer; ++l) sb[l] = ExpertCache::slot_bytes(m, l);
    size_t used = 0;
    for (auto [l, e] : full) {
        (void) e;
        const size_t add = vmem_round((slots[l] + 1) * sb[l]) - vmem_round(slots[l] * sb[l]);
        if (used + add > budget) continue;
        used += add;
        slots[l]++;
    }
    return slots;
}

std::vector<int> ExpertCache::plan(const Model & m, const ExpertStore & st, size_t budget, const Ranking & rank,
                                   int l0, int l1) {
    (void) st;
    return plan_slots(m, budget, complete_ranking(rank, m.cfg.n_layer, m.cfg.n_expert, l0, l1));
}

void ExpertCache::init(const Model & m, const ExpertStore & st, size_t budget, Ranking rank, cudaStream_t s,
                       bool verbose, VramBudget * vb, int l0, int l1, const ColdStore * cs) {
    m_ = &m;
    st_ = &st;
    cs_ = cs && !cs->empty() ? cs : nullptr;
    n_layer_ = m.cfg.n_layer;
    n_expert_ = m.cfg.n_expert;
    l0_ = l0;
    l1_ = l1 < 0 ? n_layer_ : l1;
    // the cold bands: their regions come off the budget first, every cold expert resident; the hot ranking
    // (the other experts) fills the rest
    cold_buf_.assign(n_layer_, {});
    cold_base_.assign(n_layer_, {});
    cold_sb_.assign(n_layer_, {});
    cold_bytes_ = 0;
    int n_cold = 0;
    if (cs_) {   // a budget too small for the bands (a CPU-only tier, --cache-gib 0): the file is ignored, the store has every expert
        size_t need = 0;
        for (int l = l0_; l < l1_; ++l)
            for (const auto & g : m.layers[l].cold) need += vmem_round(slot_bytes_for(m, g.gate_type, g.down_type) * g.experts.size());
        if (need > budget) {
            if (verbose) fprintf(stderr, "bnk: the cold experts need %.2f GiB of VRAM, the cache has %.2f: running without them\n", need / 1073741824.0, budget / 1073741824.0);
            cs_ = nullptr;
        }
    }
    if (cs_) {
        for (int l = l0_; l < l1_; ++l) {
            const LayerWeights & L = m.layers[l];
            for (const auto & g : L.cold) {
                const size_t sb = slot_bytes_for(m, g.gate_type, g.down_type);
                cold_sb_[l].push_back(sb);
                const size_t region = vmem_round(sb * g.experts.size());
                budget -= region;
                cold_bytes_ += region;
                n_cold += (int) g.experts.size();
            }
        }
        // the hot ranking leaves the cold experts out
        Ranking hot;
        for (auto [l, e] : rank)
            if (l < 0 || l >= n_layer_ || m.layers[l].cold_of.empty() || m.layers[l].cold_of[e] < 0) hot.push_back({l, e});
        rank = std::move(hot);
    }
    Ranking full = complete_ranking(rank, n_layer_, n_expert_, l0_, l1_);
    if (cs_) {
        Ranking hot;
        for (auto [l, e] : full)
            if (m.layers[l].cold_of.empty() || m.layers[l].cold_of[e] < 0) hot.push_back({l, e});
        full = std::move(hot);
    }
    rank_value_.assign((size_t) n_layer_ * n_expert_, 0.f);
    for (size_t i = 0; i < full.size(); ++i)
        rank_value_[(size_t) full[i].first * n_expert_ + full[i].second] = (float) (full.size() - i) / full.size();

    // staging for ggml blobs on their way into R slots (skipped when every owned layer is already R-layout in RAM).
    // Cap to <= 128 MiB per GPU and deduct from budget before planning slots so large MXFP4/Q8_0/IQ2 blobs
    // cannot allocate 1-2 GiB outside the VRAM reserve and OOM on load.
    stage_bytes_ = std::max(st.max_blob_bytes(), cs_ ? cs_->max_blob_bytes() : (size_t) 0);   // a cold band's blobs may be larger (Q8_0)
    stage_n_ = stage_bytes_ > 0 ? std::max(1, std::min(64, (int) ((128u << 20) / stage_bytes_))) : 1;
    all_rlay_ = true;
    bool need_stage = (cs_ != nullptr);
    for (int l = l0_; l < l1_; ++l) {
        if (!st.is_rlay(l)) { all_rlay_ = false; need_stage = true; }
    }
    if (!need_stage) {
        for (int l = l0_; l < l1_ && !need_stage; ++l) {
            const LayerWeights & Lw = m.layers[l];
            if (Lw.gate_type == GGML_TYPE_BF16 && Lw.up_type == GGML_TYPE_BF16 && Lw.down_type == GGML_TYPE_BF16) continue;
            for (int e = 0; e < n_expert_; ++e)
                if (!st.blob(l, e)) { need_stage = true; break; }
        }
    }
    if (need_stage && stage_bytes_ > 0) {
        const size_t stage_mem = stage_bytes_ * (size_t) stage_n_;
        budget = budget > stage_mem ? budget - stage_mem : 0;
    }

    const std::vector<int> nslots = plan_slots(m, budget, full);
    slot_expert_.assign(n_layer_, {});
    {
        std::vector<int> left = nslots;
        for (auto [l, e] : full)
            if (left[l] > 0) {
                slot_expert_[l].push_back(e);
                --left[l];
            }
    }
    sb_.resize(n_layer_);
    layer_buf_ = std::vector<ElasticBuf>(n_layer_);
    layer_base_.assign(n_layer_, nullptr);
    resident_l_.assign(n_layer_, 0);
    slot_of_host_.assign((size_t) n_layer_ * n_expert_, -1);
    if (need_stage && stage_bytes_ > 0) {
        CUDA_CHECK(cudaMalloc(&stage_, stage_bytes_ * stage_n_));
        CUDA_CHECK(cudaMalloc(&dst_ptrs_, sizeof(uint8_t *) * stage_n_));
    }
    resident_ = 0;
    if (cs_) {   // the cold regions: mapped whole, filled from the cold store, numbered after the hot slots
        for (int l = l0_; l < l1_; ++l) {
            const LayerWeights & L = m.layers[l];
            cold_buf_[l] = std::vector<ElasticBuf>(L.cold.size());
            cold_base_[l].assign(L.cold.size(), nullptr);
            for (size_t g = 0; g < L.cold.size(); ++g) {
                const auto & cg = L.cold[g];
                const size_t sb = cold_sb_[l][g];
                cold_buf_[l][g].reserve(sb * cg.experts.size(), vb, "cold experts", false);
                cold_buf_[l][g].ensure(sb * cg.experts.size());
                cold_base_[l][g] = cold_buf_[l][g].as<uint8_t>();
                std::vector<uint8_t *> dst(cg.experts.size());
                std::vector<const uint8_t *> src(cg.experts.size());
                for (size_t i = 0; i < cg.experts.size(); ++i) {
                    slot_of_host_[(size_t) l * n_expert_ + cg.experts[i]] = n_expert_ * (1 + (int) g) + (int) i;
                    dst[i] = cold_base_[l][g] + i * sb;
                    src[i] = cs_->blob(l, (int) g, (int) i);
                }
                fill_blobs(dst, src, cs_->blob_bytes(l, (int) g), cg.gate_type, cg.down_type, s);
                resident_l_[l] += (int) cg.experts.size();
                resident_ += (int) cg.experts.size();
            }
        }
    }
    const bool profile_fill = verbose && env_int("BNK_CACHE_LOAD_PROF", 0);
    const double fill_start = profile_fill ? now_ms() : 0;
    for (int l = 0; l < n_layer_; ++l) {
        sb_[l] = slot_bytes(m, l);
        if (!owns(l)) continue;
        // pieces of BNK_CACHE_PIECE_MIB (default 16): a prompt borrows and gives back gigabytes of the cache, and the
        // VMM calls cost per piece (2 MiB pieces: ~0.5 s a GPU per borrow and give-back of 4.5 GiB)
        static const size_t cache_piece = (size_t) std::max(2, env_int("BNK_CACHE_PIECE_MIB", 16)) << 20;
        layer_buf_[l].reserve((size_t) n_expert_ * sb_[l], vb, "expert cache", false, cache_piece);
        layer_buf_[l].ensure(slot_expert_[l].size() * sb_[l]);
        layer_base_[l] = layer_buf_[l].as<uint8_t>();
        std::vector<int> sl, ex;
        for (size_t i = 0; i < slot_expert_[l].size(); ++i) {
            const int e = slot_expert_[l][i];
            slot_of_host_[(size_t) l * n_expert_ + e] = (int) i;
            sl.push_back((int) i);
            ex.push_back(e);
        }
        resident_l_[l] += (int) ex.size();
        resident_ += (int) ex.size();
        fill(l, sl, ex, s);
    }
    CUDA_CHECK(cudaMalloc(&slot_of_dev_, slot_of_host_.size() * 4));
    CUDA_CHECK(cudaMemcpyAsync(slot_of_dev_, slot_of_host_.data(), slot_of_host_.size() * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    active_slots_.resize(n_layer_, 0);
    lent_blob_of_.assign(n_layer_, {});
    lent_pinned_of_.assign(n_layer_, {});
    for (int l = 0; l < n_layer_; ++l) {
        active_slots_[l] = (int) slot_expert_[l].size();
        lent_blob_of_[l].assign(slot_expert_[l].size(), nullptr);
        lent_pinned_of_[l].assign(slot_expert_[l].size(), 0);
    }
    if (profile_fill)
        fprintf(stderr, "bnk: expert cache fill layers %d-%d: %.3f s\n",
                l0_, l1_ - 1, (now_ms() - fill_start) / 1000.0);
    const int n = (l1_ - l0_) * n_expert_;
    if (verbose)
        fprintf(stderr, "bnk: VRAM expert cache%s: %d of %d experts (%.1f%%), %.2f GiB%s\n",
                n == n_layer_ * n_expert_ ? "" : (" for layers " + std::to_string(l0_) + "-" + std::to_string(l1_ - 1)).c_str(),
                resident_, n, 100.0 * resident_ / n, bytes() / 1073741824.0,
                n_cold ? (" (" + std::to_string(n_cold) + " cold in " + std::to_string(cold_bytes_ >> 20) + " MiB)").c_str() : "");
}

void ExpertCache::release_init_stage() {
    if (stage_) { cudaFree(stage_); stage_ = nullptr; }
    if (dst_ptrs_) { cudaFree(dst_ptrs_); dst_ptrs_ = nullptr; }
    stage_n_ = 0;
}

MoeLayerDesc ExpertCache::desc_cold(int il, int g) const {
    const LayerWeights::ColdGroup & cg = m_->layers[il].cold.at(g);
    const Config & c = m_->cfg;
    const RLayout gl = r_layout(cg.gate_type, c.n_embd), dl = r_layout(cg.down_type, c.n_ff_exp);
    MoeLayerDesc d;
    d.slot_of = slot_of_dev_ + (size_t) il * n_expert_;
    d.base = cold_base_[il][g];
    d.blob = cold_sb_[il][g];
    d.gate_bytes = (size_t) c.n_ff_exp * gl.row_bytes;
    d.up_bytes = (size_t) c.n_ff_exp * gl.row_bytes;
    d.gate_type = cg.gate_type;
    d.down_type = cg.down_type;
    d.grow = gl.row_bytes;
    d.drow = dl.row_bytes;
    d.rlay = 1;
    d.slot_lo = n_expert_ * (1 + g);
    d.slot_hi = d.slot_lo + (int) cg.experts.size();
    d.scales = ExpScales{};   // the global scale is folded into the cold blocks
    const uint32_t g5[5] = {gl.off_a, gl.off_b, gl.off_c, gl.off_d, gl.off_e}, d5[5] = {dl.off_a, dl.off_b, dl.off_c, dl.off_d, dl.off_e};
    for (int i = 0; i < 5; ++i) { d.go[i] = g5[i]; d.dof[i] = d5[i]; }
    return d;
}

size_t ExpertCache::shrink(size_t need, cudaStream_t s) {
    if (lent_depth_ > 0) throw std::runtime_error("expert cache: shrink called while cache pages are lent");
    static const bool tm = getenv("BNK_PF_TIMING") != nullptr;
    const double t0 = tm ? now_ms() : 0;
    finish_pending(s, true);
    const double t1 = tm ? now_ms() : 0;
    const int L = n_layer_;
    // per layer: its slots, coldest first (empty slots before any expert)
    std::vector<std::vector<std::pair<float, int>>> order(L);
    for (int l = 0; l < L; ++l) {
        for (int sl = 0; sl < (int) slot_expert_[l].size(); ++sl) {
            const int e = slot_expert_[l][sl];
            order[l].push_back({e < 0 ? -1e30f : value(l, e), sl});
        }
        std::sort(order[l].begin(), order[l].end());
    }
    std::vector<int> cut(L, 0);
    auto freed_of = [&](int l) {
        const size_t n = slot_expert_[l].size() - cut[l];
        return layer_buf_[l].mapped() - layer_buf_[l].mapped_after_shrink(n * sb_[l]);   // whole pieces only
    };
    size_t freed = 0;
    while (freed < need) {
        int bl = -1;
        float bv = 0.f;
        for (int l = 0; l < L; ++l)
            if (cut[l] < (int) order[l].size() && (bl < 0 || order[l][cut[l]].first < bv)) {
                bl = l;
                bv = order[l][cut[l]].first;
            }
        if (bl < 0) break;
        freed -= freed_of(bl);
        cut[bl]++;
        freed += freed_of(bl);
    }
    for (int l = 0; l < L; ++l) {
        if (!cut[l]) continue;
        const int n = (int) slot_expert_[l].size(), nn = n - cut[l];
        std::vector<char> evict(n, 0);
        for (int i = 0; i < cut[l]; ++i) evict[order[l][i].second] = 1;
        // kept experts past the new end move into evicted slots below it (there are as many of each)
        std::vector<int> holes, movers;
        for (int sl = 0; sl < nn; ++sl)
            if (evict[sl]) holes.push_back(sl);
        for (int sl = nn; sl < n; ++sl)
            if (!evict[sl]) movers.push_back(sl);
        for (int sl = 0; sl < n; ++sl) {
            const int e = slot_expert_[l][sl];
            if (evict[sl] && e >= 0) {
                slot_of_host_[(size_t) l * n_expert_ + e] = -1;
                --resident_;
                --resident_l_[l];
            }
        }
        for (size_t i = 0; i < movers.size(); ++i) {
            const int from = movers[i], to = holes[i], e = slot_expert_[l][from];
            CUDA_CHECK(cudaMemcpyAsync(layer_base_[l] + (size_t) to * sb_[l], layer_base_[l] + (size_t) from * sb_[l],
                                       sb_[l], cudaMemcpyDeviceToDevice, s));
            slot_expert_[l][to] = e;
            if (e >= 0) slot_of_host_[(size_t) l * n_expert_ + e] = to;
        }
        slot_expert_[l].resize(nn);
    }
    const double t2 = tm ? now_ms() : 0;
    CUDA_CHECK(cudaMemcpyAsync(slot_of_dev_, slot_of_host_.data(), slot_of_host_.size() * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double t3 = tm ? now_ms() : 0;
    size_t done = 0;
    for (int l = 0; l < L; ++l) {
        const size_t before = layer_buf_[l].mapped();
        layer_buf_[l].shrink_to(slot_expert_[l].size() * sb_[l]);
        done += before - layer_buf_[l].mapped();
    }
    if (tm)
        fprintf(stderr, "bnk: cache shrink %.2f GiB: pending %.0f, plan+moves %.0f, slot table %.0f, unmap %.0f ms\n",
                done / 1073741824.0, t1 - t0, t2 - t1, t3 - t2, now_ms() - t3);
    if (getenv("BNK_VMEM_LOG"))
        fprintf(stderr, "bnk: expert cache shrank by %.2f GiB to %d experts\n", done / 1073741824.0, resident_);
    return done;
}

// the VRAM one more slot after n costs a layer: none while it falls inside pieces already mapped (a shrink keeps the
// piece it lands in)
size_t ExpertCache::slot_add(int l, size_t n) const {
    const size_t end = vmem_round((n + 1) * sb_[l]), base = std::max(vmem_round(n * sb_[l]), layer_buf_[l].mapped());
    return end > base ? end - base : 0;
}

size_t ExpertCache::grow(size_t avail, cudaStream_t s) { return grow_impl(avail, s, false); }
size_t ExpertCache::grow_async(size_t avail, cudaStream_t s) { return grow_impl(avail, s, true); }

size_t ExpertCache::grow_impl(size_t avail, cudaStream_t s, bool async) {
    static const bool tm = getenv("BNK_PF_TIMING") != nullptr;
    const double g0 = tm ? now_ms() : 0;
    finish_pending(s, true);
    const double g1 = tm ? now_ms() : 0;
    const int L = n_layer_;
    // per layer: its non-resident experts, hottest first
    std::vector<std::vector<std::pair<float, int>>> cand(L);
    for (int l = l0_; l < l1_; ++l) {
        for (int e = 0; e < n_expert_; ++e)
            if (slot_of_host_[(size_t) l * n_expert_ + e] < 0 && (busy_.empty() || !busy_[(size_t) l * n_expert_ + e]))
                cand[l].push_back({-value(l, e), e});
        std::sort(cand[l].begin(), cand[l].end());
    }
    const double g2 = tm ? now_ms() : 0;
    std::vector<int> take(L, 0);
    size_t used = 0;
    for (;;) {
        int bl = -1;
        float bv = 0.f;
        for (int l = 0; l < L; ++l) {
            // room for one more slot: empty slots (left by grow_async, still to be filled) already stand for
            // non-resident experts, so a layer never plans more slots than it has experts
            if (take[l] >= (int) cand[l].size() || (int) slot_expert_[l].size() + take[l] >= n_expert_) continue;
            const size_t n = slot_expert_[l].size() + take[l];
            const size_t add = slot_add(l, n);
            if (used + add > avail) continue;
            const float v = -cand[l][take[l]].first;
            if (bl < 0 || v > bv) {
                bl = l;
                bv = v;
            }
        }
        if (bl < 0) break;
        const size_t n = slot_expert_[bl].size() + take[bl];
        used += slot_add(bl, n);
        take[bl]++;
    }
    size_t done = 0;
    for (int l = 0; l < L; ++l) {
        if (!take[l]) continue;
        const int n0 = (int) slot_expert_[l].size();
        const size_t before = layer_buf_[l].mapped();
        // Growing is opportunistic (the give-back after a prompt): failing to map the planned slots
        // only leaves the cache smaller, it must not fail the request that just finished reading.
        try {
            layer_buf_[l].ensure((size_t) (n0 + take[l]) * sb_[l]);
        } catch (const std::runtime_error & e) {
            if (getenv("BNK_VMEM_LOG"))
                fprintf(stderr, "bnk: expert cache grow stopped at layer %d: %s\n", l, e.what());
            break;
        }
        done += layer_buf_[l].mapped() - before;
        std::vector<int> sl, ex;
        if (async) {   // empty slots: fill_empty() picks their experts when it copies
            for (int i = 0; i < take[l]; ++i) slot_expert_[l].push_back(-1);
            empty_slots_ = true;
            continue;
        }
        for (int i = 0; i < take[l]; ++i) {
            const int e = cand[l][i].second;
            slot_expert_[l].push_back(e);
            slot_of_host_[(size_t) l * n_expert_ + e] = n0 + i;
            sl.push_back(n0 + i);
            ex.push_back(e);
        }
        fill(l, sl, ex, s);
        resident_l_[l] += take[l];
        resident_ += take[l];
    }
    CUDA_CHECK(cudaMemcpyAsync(slot_of_dev_, slot_of_host_.data(), slot_of_host_.size() * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (tm)
        fprintf(stderr, "bnk: cache grow %.2f GiB: pending %.0f, candidates %.0f, plan+map+fill+table %.0f ms\n", done / 1073741824.0,
                g1 - g0, g2 - g1, now_ms() - g2);
    if (getenv("BNK_VMEM_LOG") && done)
        fprintf(stderr, "bnk: expert cache grew by %.2f GiB to %d experts\n", done / 1073741824.0, resident_);
    return done;
}

int ExpertCache::fill_empty(cudaStream_t s, int max_fills) {
    if (!empty_slots_) return 0;
    adapt_init(max_fills);
    finish_pending(s, false);
    if (!pending_.empty()) return 0;
    // every empty slot with the hottest non-resident expert of its layer, hottest pairs first across layers
    struct C { float v; int il, slot, e; };
    std::vector<C> cands;
    for (int l = l0_; l < l1_; ++l) {
        std::vector<int> empties;
        for (int sl = 0; sl < (int) slot_expert_[l].size(); ++sl)
            if (slot_expert_[l][sl] < 0) empties.push_back(sl);
        if (empties.empty()) continue;
        std::vector<std::pair<float, int>> out;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) l * n_expert_ + e;
            if (slot_of_host_[i] < 0 && !busy_[i] && st_->blob(l, e)) out.push_back({-value(l, e), e});
        }
        const size_t k = std::min(empties.size(), out.size());
        std::partial_sort(out.begin(), out.begin() + k, out.end());
        for (size_t j = 0; j < k; ++j) cands.push_back({-out[j].first, l, empties[j], out[j].second});
    }
    if (cands.empty()) {
        empty_slots_ = false;
        return 0;
    }
    std::sort(cands.begin(), cands.end(), [](const C & a, const C & b) { return a.v > b.v; });
    const Config & cf = m_->cfg;
    int started = 0;
    for (const C & c : cands) {
        if (started >= max_fills || started >= swap_n_) break;
        uint8_t * dst = layer_base_[c.il] + (size_t) c.slot * sb_[c.il];
        if (st_->is_rlay(c.il)) {
            moe_copy_direct(dst, st_->blob(c.il, c.e), sb_[c.il], copy_);
        } else {
            const LayerWeights & L = m_->layers[c.il];
            const size_t bb = st_->blob_bytes(c.il);
            uint8_t * stg = swap_stage_ + (size_t) started * stage_bytes_;
            CUDA_CHECK(cudaMemcpyAsync(stg, st_->blob(c.il, c.e), bb, cudaMemcpyHostToDevice, copy_));
            CUDA_CHECK(cudaMemcpyAsync(swap_ptrs_ + started, &dst, sizeof(uint8_t *), cudaMemcpyHostToDevice, copy_));
            moe_repack_blobs(stg, bb, swap_ptrs_ + started, 1, cf.n_ff_exp, cf.n_embd, L.gate_type,
                             ggml_row_size((ggml_type) L.gate_type, cf.n_embd), L.down_type,
                             ggml_row_size((ggml_type) L.down_type, cf.n_ff_exp), copy_);
        }
        Pending p{c.il, c.slot, c.e, true, nullptr};
        CUDA_CHECK(cudaEventCreateWithFlags(&p.done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(p.done, copy_));
        pending_.push_back(p);
        slot_expert_[c.il][c.slot] = c.e;
        busy_[(size_t) c.il * n_expert_ + c.e] = 1;
        ++started;
    }
    return started;
}

void ExpertCache::reserve_spare(int il, int n) {
    if (!owns(il) || n <= 0) return;
    if (slot_expert_[il].size() + n > (size_t) n_expert_) throw std::runtime_error("expert cache: no room for spare slots");
    layer_buf_[il].ensure((slot_expert_[il].size() + n) * sb_[il]);
}

size_t ExpertCache::lend(size_t need, LentSet & out, cudaStream_t s) {
    if (need == 0) return 0;
    wait_exchanges(s);
    finish_pending(s, true);
    if (copy_) CUDA_CHECK(cudaStreamSynchronize(copy_));
    if (copy_d2h_) CUDA_CHECK(cudaStreamSynchronize(copy_d2h_));
    CUDA_CHECK(cudaStreamSynchronize(s));
    size_t freed = 0, total_save = 0;
    const size_t piece = vmem_bulk_piece();
    // Always lend from l1_-1 down:
    //  - GPU 0 (0..13): lends from layers 13, 12 (helper GPU 1's slack layers), keeping bottleneck layers 0..7 100% resident!
    //  - GPU 1 (14..27) & GPU 2 (28..39): lends exclusively from skipped layers (21..39), zero active prefill layers touched!
    for (int il = l1_ - 1; il >= l0_ && freed < need; --il) {
        const size_t mapped = layer_buf_[il].mapped();
        const size_t keep_min = vmem_round(sb_[il]);
        if (mapped <= keep_min) continue;
        const size_t remain = need - freed;
        const size_t target_kept = mapped > keep_min + remain ? mapped - remain : keep_min;
        size_t actual_kept = layer_buf_[il].mapped_after_shrink(target_kept);
        if (actual_kept > target_kept) {
            if (target_kept >= keep_min + piece) actual_kept = layer_buf_[il].mapped_after_shrink(target_kept - piece);
            else actual_kept = layer_buf_[il].mapped_after_shrink(keep_min);
        }
        if (actual_kept >= mapped) continue;
        const size_t want = mapped - actual_kept;
        const int new_active = std::min(active_slots_[il], (int) (actual_kept / sb_[il]));
        const size_t save_from = std::min(actual_kept, (size_t) new_active * sb_[il]);
        const size_t save_len = mapped - save_from;
        out.layers.push_back(LentLayer{il, mapped, actual_kept, save_from, save_len, total_save, active_slots_[il]});
        freed += want;
        total_save += save_len;
    }
    if (freed == 0) return 0;
    if (total_save > out.cap) {
        if (!out.prealloc(total_save, out.pinned)) {
            out.layers.clear();
            return 0;
        }
    }
    if (out.pinned) {
        // Fast path: pre-pinned pool -> direct 12.5 GB/s GPU->Host DMA with zero bounce memcpy!
        for (const LentLayer & L : out.layers) {
            const uint8_t * dbase = layer_buf_[L.il].as<uint8_t>() + L.save_from;
            CUDA_CHECK(cudaMemcpyAsync(out.pool + L.buf_off, dbase, L.save_len, cudaMemcpyDeviceToHost, s));
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
    } else {
        // Fallback: unpinned anonymous mmap streamed through a tiny 2x16 MiB pinned DMA bounce buffer.
        constexpr size_t kBounce = 16ull << 20;
        for (int i = 0; i < 2; ++i) {
            if (!lend_bounce_[i]) CUDA_CHECK(cudaHostAlloc((void **) &lend_bounce_[i], kBounce, cudaHostAllocPortable));
            if (!lend_ev_[i]) CUDA_CHECK(cudaEventCreateWithFlags(&lend_ev_[i], cudaEventDisableTiming));
        }
        struct Seg { uint8_t * dst; const uint8_t * src; size_t len; };
        std::vector<Seg> segs;
        for (const LentLayer & L : out.layers) {
            const uint8_t * dbase = layer_buf_[L.il].as<uint8_t>() + L.save_from;
            for (size_t off = 0; off < L.save_len; off += kBounce) {
                const size_t n = std::min(kBounce, L.save_len - off);
                segs.push_back({out.pool + L.buf_off + off, dbase + off, n});
            }
        }
        for (size_t i = 0; i < segs.size(); ++i) {
            const int b = (int) (i & 1);
            CUDA_CHECK(cudaMemcpyAsync(lend_bounce_[b], segs[i].src, segs[i].len, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaEventRecord(lend_ev_[b], s));
            if (i > 0) {
                const int pb = (int) ((i - 1) & 1);
                CUDA_CHECK(cudaEventSynchronize(lend_ev_[pb]));
                memcpy(segs[i - 1].dst, lend_bounce_[pb], segs[i - 1].len);
            }
        }
        if (!segs.empty()) {
            const int lb = (int) ((segs.size() - 1) & 1);
            CUDA_CHECK(cudaEventSynchronize(lend_ev_[lb]));
            memcpy(segs.back().dst, lend_bounce_[lb], segs.back().len);
        }
    }
    for (const LentLayer & L : out.layers) {
        layer_buf_[L.il].shrink_to(L.kept);
        const int new_active = (int) (L.save_from / sb_[L.il]);
        for (int sl = new_active; sl < L.prev_active; ++sl) {
            lent_blob_of_[L.il][sl] = out.pool + L.buf_off + ((size_t) sl * sb_[L.il] - L.save_from);
            lent_pinned_of_[L.il][sl] = out.pinned ? 1 : 0;
        }
        active_slots_[L.il] = new_active;
    }
    ++lent_depth_;
    return freed;
}

void ExpertCache::restore_lent(LentSet & in, cudaStream_t s) {
    if (in.layers.empty()) return;
    if (in.pinned) {
        for (auto it = in.layers.rbegin(); it != in.layers.rend(); ++it) {
            const LentLayer & L = *it;
            layer_buf_[L.il].ensure(L.orig);
            const size_t off_in_save = L.kept - L.save_from;
            const size_t copy_len = L.orig - L.kept;
            uint8_t * dbase = layer_buf_[L.il].as<uint8_t>() + L.kept;
            const uint8_t * sbase = in.pool + L.buf_off + off_in_save;
            CUDA_CHECK(cudaMemcpyAsync(dbase, sbase, copy_len, cudaMemcpyHostToDevice, s));
            const int old_active = (int) (L.save_from / sb_[L.il]);
            for (int sl = old_active; sl < L.prev_active; ++sl) {
                lent_blob_of_[L.il][sl] = nullptr;
                lent_pinned_of_[L.il][sl] = 0;
            }
            active_slots_[L.il] = L.prev_active;
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        in.layers.clear();
        if (lent_depth_ > 0) --lent_depth_;
        return;
    }
    constexpr size_t kBounce = 16ull << 20;
    struct Seg { uint8_t * dst; const uint8_t * src; size_t len; };
    std::vector<Seg> segs;
    for (auto it = in.layers.rbegin(); it != in.layers.rend(); ++it) {
        const LentLayer & L = *it;
        layer_buf_[L.il].ensure(L.orig);
        const size_t off_in_save = L.kept - L.save_from;
        const size_t copy_len = L.orig - L.kept;
        uint8_t * dbase = layer_buf_[L.il].as<uint8_t>() + L.kept;
        const uint8_t * sbase = in.pool + L.buf_off + off_in_save;
        for (size_t off = 0; off < copy_len; off += kBounce) {
            const size_t n = std::min(kBounce, copy_len - off);
            segs.push_back({dbase + off, sbase + off, n});
        }
        const int old_active = (int) (L.save_from / sb_[L.il]);
        for (int sl = old_active; sl < L.prev_active; ++sl) {
            lent_blob_of_[L.il][sl] = nullptr;
            lent_pinned_of_[L.il][sl] = 0;
        }
        active_slots_[L.il] = L.prev_active;
    }
    for (size_t i = 0; i < segs.size(); ++i) {
        const int b = (int) (i & 1);
        if (i >= 2) CUDA_CHECK(cudaEventSynchronize(lend_ev_[b]));
        memcpy(lend_bounce_[b], segs[i].src, segs[i].len);
        CUDA_CHECK(cudaMemcpyAsync(segs[i].dst, lend_bounce_[b], segs[i].len, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaEventRecord(lend_ev_[b], s));
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    in.layers.clear();
    if (lent_depth_ > 0) --lent_depth_;
}

int ExpertCache::warmup_from_counts(const std::vector<uint32_t> & counts, int max_per_layer, cudaStream_t s,
                                    ExpertStore & store, std::mutex * store_mu) {
    if (lent_depth_ > 0) throw std::runtime_error("expert cache: warmup_from_counts called while cache pages are lent");
    if (max_per_layer <= 0 || counts.size() < (size_t) n_layer_ * n_expert_) return 0;
    wait_exchanges(s);
    finish_pending(s, true);
    CUDA_CHECK(cudaStreamSynchronize(s));
    const bool drained_any = !xs_.empty();
    while (!xs_.empty()) {
        for (size_t i = 0; i < xs_.size();) {
            Exchange & x = *xs_[i];
            if (x.d2h_done) {
                CUDA_CHECK(cudaEventSynchronize(x.d2h_done));
                cudaEventDestroy(x.d2h_done);
                x.d2h_done = nullptr;
                x.host_done.store(1, std::memory_order_release);
            }
            if (!x.gpu_started && x.host_done.load(std::memory_order_acquire) && !stage_free_.empty()) {
                if (x.out >= 0) {
                    if (store_mu) { std::lock_guard<std::mutex> lk(*store_mu); store.assign(x.il, x.out, x.blob); }
                    else store.assign(x.il, x.out, x.blob);
                    slot_of_host_[(size_t) x.il * n_expert_ + x.out] = -1;
                }
                x.stage = stage_free_.back();
                stage_free_.pop_back();
                const uint8_t * src = store.blob(x.il, x.in);
                uint8_t * dst = layer_base_[x.il] + (size_t) x.slot * sb_[x.il];
                if (store.is_rlay(x.il)) {
                    moe_copy_direct(dst, src, sb_[x.il], copy_);
                } else {
                    const Config & cf = m_->cfg;
                    const LayerWeights & L = m_->layers[x.il];
                    const size_t bb = store.blob_bytes(x.il);
                    uint8_t * stg = swap_stage_ + (size_t) x.stage * stage_bytes_;
                    CUDA_CHECK(cudaMemcpyAsync(stg, src, bb, cudaMemcpyHostToDevice, copy_));
                    CUDA_CHECK(cudaMemcpyAsync(swap_ptrs_ + x.stage, &dst, sizeof(uint8_t *), cudaMemcpyHostToDevice, copy_));
                    moe_repack_blobs(stg, bb, swap_ptrs_ + x.stage, 1, cf.n_ff_exp, cf.n_embd, L.gate_type,
                                     ggml_row_size((ggml_type) L.gate_type, cf.n_embd), L.down_type,
                                     ggml_row_size((ggml_type) L.down_type, cf.n_ff_exp), copy_);
                }
                CUDA_CHECK(cudaEventCreateWithFlags(&x.done, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventRecord(x.done, copy_));
                slot_expert_[x.il][x.slot] = x.in;
                x.gpu_started = true;
            }
            if (x.gpu_started) {
                CUDA_CHECK(cudaEventSynchronize(x.done));
                slot_of_host_[(size_t) x.il * n_expert_ + x.in] = x.slot;
                if (store_mu) { std::lock_guard<std::mutex> lk(*store_mu); store.release(x.il, x.in); }
                else store.release(x.il, x.in);
                busy_[(size_t) x.il * n_expert_ + x.in] = 0;
                if (x.out >= 0) busy_[(size_t) x.il * n_expert_ + x.out] = 0;
                else { ++resident_; ++resident_l_[x.il]; }
                stage_free_.push_back(x.stage);
                cudaEventDestroy(x.done);
                xs_[i] = std::move(xs_.back());
                xs_.pop_back();
                ++swaps_done;
            } else {
                ++i;
            }
        }
    }
    struct SwapPlan { int il, slot, out, in; };
    std::vector<std::vector<SwapPlan>> rounds(max_per_layer);
    for (int il = l0_; il < l1_; ++il) {
        if (!store.is_rlay(il) || store.spare(il) < 1 || slot_expert_[il].empty()) continue;
        const uint32_t * lc = counts.data() + (size_t) il * n_expert_;
        uint64_t layer_tot = 0;
        for (int e = 0; e < n_expert_; ++e) layer_tot += lc[e];
        if (layer_tot == 0) continue;
        std::vector<std::pair<uint32_t, int>> hot_nr, cold_res;
        hot_nr.reserve(n_expert_);
        cold_res.reserve(slot_expert_[il].size());
        for (int e = 0; e < n_expert_; ++e) {
            if (slot_of_host_[(size_t) il * n_expert_ + e] < 0 && lc[e] > 0 && store.blob(il, e))
                hot_nr.push_back({lc[e], e});
        }
        for (int sl = 0; sl < (int) slot_expert_[il].size(); ++sl) {
            const int e = slot_expert_[il][sl];
            if (e >= 0) cold_res.push_back({lc[e], sl});
        }
        const int lim = std::min({max_per_layer, (int) hot_nr.size(), (int) cold_res.size()});
        if (lim <= 0) continue;
        std::partial_sort(hot_nr.begin(), hot_nr.begin() + lim, hot_nr.end(),
                          [](const auto & a, const auto & b) { return a.first > b.first; });
        std::partial_sort(cold_res.begin(), cold_res.begin() + lim, cold_res.end(),
                          [](const auto & a, const auto & b) { return a.first < b.first; });
        const uint32_t min_in = layer_tot >= 4096 ? 16u : 2u;
        for (int r = 0; r < lim; ++r) {
            const uint32_t cin = hot_nr[r].first, cout = cold_res[r].first;
            if (cin < min_in || cin <= cout * 2 + 1) break;
            const int sl = cold_res[r].second;
            rounds[r].push_back(SwapPlan{il, sl, slot_expert_[il][sl], hot_nr[r].second});
        }
    }
    int total_swaps = 0;
    for (int r = 0; r < max_per_layer; ++r) {
        const auto & batch = rounds[r];
        if (batch.empty()) continue;
        std::vector<int> blobs(batch.size(), -1);
        for (size_t i = 0; i < batch.size(); ++i) {
            const SwapPlan & sp = batch[i];
            int b = -1;
            if (store_mu) { std::lock_guard<std::mutex> lk(*store_mu); b = store.take_blob(sp.il); }
            else b = store.take_blob(sp.il);
            if (b < 0) continue;
            blobs[i] = b;
            CUDA_CHECK(cudaMemcpyAsync(store.blob_mut(sp.il, b), layer_base_[sp.il] + (size_t) sp.slot * sb_[sp.il],
                                       sb_[sp.il], cudaMemcpyDeviceToHost, s));
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (size_t i = 0; i < batch.size(); ++i) {
            if (blobs[i] < 0) continue;
            const SwapPlan & sp = batch[i];
            if (store_mu) { std::lock_guard<std::mutex> lk(*store_mu); store.assign(sp.il, sp.out, blobs[i]); }
            else store.assign(sp.il, sp.out, blobs[i]);
            slot_of_host_[(size_t) sp.il * n_expert_ + sp.out] = -1;
            const uint8_t * src = store.blob(sp.il, sp.in);
            CUDA_CHECK(cudaMemcpyAsync(layer_base_[sp.il] + (size_t) sp.slot * sb_[sp.il], src, sb_[sp.il],
                                       cudaMemcpyHostToDevice, s));
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (size_t i = 0; i < batch.size(); ++i) {
            if (blobs[i] < 0) continue;
            const SwapPlan & sp = batch[i];
            if (store_mu) { std::lock_guard<std::mutex> lk(*store_mu); store.release(sp.il, sp.in); }
            else store.release(sp.il, sp.in);
            slot_expert_[sp.il][sp.slot] = sp.in;
            slot_of_host_[(size_t) sp.il * n_expert_ + sp.in] = sp.slot;
            if (!score_.empty()) {
                if (dual_scores_ && !slow_score_.empty()) {
                    const float res_floor = kCacheNSlow / (float) std::max(1, n_expert_);
                    slow_score_[(size_t) sp.il * n_expert_ + sp.in] =
                        std::max(slow_score_[(size_t) sp.il * n_expert_ + sp.in], res_floor);
                    slow_score_[(size_t) sp.il * n_expert_ + sp.out] *= 0.5f;
                    score_[(size_t) sp.il * n_expert_ + sp.out] = 0.f;
                } else {
                    score_[(size_t) sp.il * n_expert_ + sp.in] = std::max(score_[(size_t) sp.il * n_expert_ + sp.in], 8.f);
                    score_[(size_t) sp.il * n_expert_ + sp.out] = 0.f;
                }
            }
            ++swaps_done;
            ++total_swaps;
        }
    }
    if (total_swaps > 0 || drained_any) {
        CUDA_CHECK(cudaMemcpyAsync(slot_of_dev_, slot_of_host_.data(), slot_of_host_.size() * 4, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    return total_swaps;
}

MoeLayerDesc ExpertCache::desc(int il) const {
    const LayerWeights & L = m_->layers[il];
    const Config & c = m_->cfg;
    const RLayout gl = r_layout(L.gate_type, c.n_embd), dl = r_layout(L.down_type, c.n_ff_exp);
    MoeLayerDesc d;
    d.slot_of = slot_of_dev_ + (size_t) il * n_expert_;
    d.base = layer_base_[il];
    d.blob = slot_bytes(*m_, il);
    d.gate_bytes = (size_t) c.n_ff_exp * gl.row_bytes;
    d.up_bytes = (size_t) c.n_ff_exp * gl.row_bytes;
    d.gate_type = L.gate_type;
    d.down_type = L.down_type;
    d.grow = gl.row_bytes;
    d.drow = dl.row_bytes;
    d.rlay = 1;
    d.slot_lo = 0;
    d.slot_hi = n_expert_;
    d.scales = L.exp_scales;
    const uint32_t g5[5] = {gl.off_a, gl.off_b, gl.off_c, gl.off_d, gl.off_e}, d5[5] = {dl.off_a, dl.off_b, dl.off_c, dl.off_d, dl.off_e};
    for (int i = 0; i < 5; ++i) { d.go[i] = g5[i]; d.dof[i] = d5[i]; }
    return d;
}

}  // namespace bnk
