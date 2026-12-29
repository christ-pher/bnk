// Routed experts in host RAM and the CPU worker pool that computes them.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "core/model.h"
#include "kernels/rfmt.h"

namespace bnk {

// Every routed expert of every layer as one contiguous blob [gate rows | up rows | down rows] in one
// page-locked arena, so the GPU can DMA blobs into its cache and the CPU computes them in place.
class ExpertStore {
public:
    ~ExpertStore();
    // skip (optional, [n_layer * n_expert]): experts that get no host copy (they are resident in VRAM instead);
    // blob() returns nullptr for them
    // spare: unassigned blobs per layer, numbered after the kept experts, for the adaptive exchange
    // (ExpertCache::adapt_exchange moves an expert leaving VRAM into one, then points the expert at it)
    void build(const Model & m, int threads, bool verbose = true, const std::vector<char> * skip = nullptr, int spare = 0);
    // the blob sizes alone (no arena, blob() returns nullptr): what the VRAM cache needs to plan and fill from the file
    void layout(const Model & m);
    const uint8_t * blob(int il, int e) const {
        if (!base_) return nullptr;
        const int b = index_.empty() ? e : index_[il][e];
        return b < 0 ? nullptr : base_ + layer_off_[il] + (size_t) b * blob_[il];
    }
    int blob_index(int il, int e) const { return !base_ ? -1 : index_.empty() ? e : index_[il][e]; }
    size_t blob_bytes(int il) const { return blob_[il]; }
    size_t max_blob_bytes() const { return max_blob_; }
    size_t total_bytes() const { return total_; }
    int kept() const { return n_kept_; }
    bool pinned() const { return pinned_; }
    uint8_t * base() const { return base_; }
    size_t layer_offset(int il) const { return layer_off_[il]; }
    // Separated / R-layout per layer (e.g. Q8_0 stored directly in RLayout for aligned AVX2 SIMD + zero-repack DMA)
    bool is_rlay(int il) const { return (size_t) il < rlay_.size() && rlay_[il] != 0; }
    const RLayout & gate_layout(int il) const { return gl_[il]; }
    const RLayout & down_layout(int il) const { return dl_[il]; }
    size_t gate_bytes(int il) const { return gate_bytes_[il]; }
    size_t up_bytes(int il) const { return up_bytes_[il]; }
    size_t down_bytes(int il) const { return down_bytes_[il]; }
    // the exchange's bookkeeping (one thread at a time, never while the pool or a prefill reads the layer)
    int take_blob(int il);                 // a free blob number of layer il, -1 when none
    uint8_t * blob_mut(int il, int b) { return base_ + layer_off_[il] + (size_t) b * blob_[il]; }
    void assign(int il, int e, int b) {   // expert e now has the host copy in blob b
        index_[il][e] = b;
        if (idx_map_) idx_map_[(size_t) il * n_expert_ + e] = b;
    }
    // GPUs computing experts straight from this arena over PCIe (DeepSeek's host share, docs/CEILINGS.md): the arena's
    // device address (null unless it is page-locked and mapped) and each layer's blob index table in mapped host memory,
    // kept in step with assign / release (which run between forwards, never while a forward reads it)
    const uint8_t * dev_base() const { return dev_base_; }
    const int32_t * dev_index(int il) const { return dev_idx_ ? dev_idx_ + (size_t) il * n_expert_ : nullptr; }
    void release(int il, int e);           // expert e's blob back to the free list: no host copy afterwards
    int spare(int il) const { return free_.empty() ? 0 : (int) free_[il].size(); }

private:
    uint8_t * base_ = nullptr;
    size_t total_ = 0, max_blob_ = 0;
    int n_kept_ = 0;
    bool pinned_ = false;
    std::vector<size_t> layer_off_, blob_;
    std::vector<uint8_t> rlay_;
    std::vector<RLayout> gl_, dl_;
    std::vector<size_t> gate_bytes_, up_bytes_, down_bytes_;
    std::vector<std::vector<int>> index_;
    std::vector<std::vector<int>> free_;   // per layer: blob numbers no expert owns
    int n_expert_ = 0;
    int32_t * idx_map_ = nullptr;          // mapped host mirror of index_ [n_layer][n_expert]
    const int32_t * dev_idx_ = nullptr;
    const uint8_t * dev_base_ = nullptr;
};

// the CPU experts' SwiGLU clamp (DeepSeek-V4: up to [-limit, limit], gate to <= limit), 0 = none
void cpu_experts_set_swiglu_limit(float limit);

// The cold experts' blobs (model.h ColdGroup), pinned host memory like the store's: per layer and group, each
// expert's gate | up | down ggml blocks, 64-byte aligned; blob(il, g, i) is the i-th expert of the group.
class ColdStore {
public:
    ~ColdStore();
    void build(const Model & m, int threads, bool verbose = true);
    bool empty() const { return total_ == 0; }
    const uint8_t * blob(int il, int g, int i) const { return base_ + off_[il][g] + (size_t) i * blob_[il][g]; }
    size_t blob_bytes(int il, int g) const { return blob_[il][g]; }
    size_t max_blob_bytes() const { return max_blob_; }
    size_t total_bytes() const { return total_; }
private:
    uint8_t * base_ = nullptr;
    size_t total_ = 0, max_blob_ = 0;
    bool pinned_ = false;
    std::vector<std::vector<size_t>> off_, blob_;
};

// A fixed set of spinning workers. run() calls fn(part, nparts) once on every thread (the caller is
// part 0); each part takes a static share of the work, so dispatch needs no shared counter.
class SpinPool {
public:
    explicit SpinPool(int n_workers = 0, int first_cpu = -1);
    ~SpinPool();
    int size() const { return (int) workers_.size() + 1; }
    void run(const std::function<void(int, int)> & fn);

private:
    struct alignas(64) Flag { std::atomic<uint64_t> v{0}; };
    void loop(int id);
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<uint64_t> gen_{0};
    std::unique_ptr<Flag[]> done_;
    std::atomic<bool> stop_{false};
    std::atomic<int> sleepers_{0};   // workers asleep on gen_ (BNK_CPU_WAIT=1)
    const std::function<void(int, int)> * fn_ = nullptr;
};

struct ExpertTask {
    int t;       // token in window
    int slot;    // which of the k selections
    int expert;
    float w;     // routing weight
};

class CpuExpertPool {
public:
    // pin_default: pin one worker per physical core of the allowed set (cpu_order) unless BNK_CPU_PIN says otherwise
    void init(const Model & m, const ExpertStore & st, int n_threads, bool pin_default = false);
    // out[t][E] = sum over tasks of w * expert(x[t]); `out` is zeroed first. x: [T][E] host. One caller at a
    // time (pipeline stages reading a prompt run on two threads).
    void run(int il, int T, const float * x, const std::vector<ExpertTask> & tasks, float * out, int x_fmt = 0);
    // the same over another model's experts in another store (the DSpark drafter's stages), on these threads
    void run(const Model & m, const ExpertStore & st, int il, int T, const float * x, const std::vector<ExpertTask> & tasks, float * out, int x_fmt = 0);
    int threads() const { return pool_ ? pool_->size() : 0; }
    // fn(part, nparts) once on every pool thread (the caller's included): host work that must not wait for a scheduler
    // slice - a thread spawned per token lands beside a spinning worker and waits for one (the Engram gather measured
    // 2 ms or 50 ms a token by placement luck); the workers are spinning and ready. One caller at a time, as run().
    void parallel(const std::function<void(int, int)> & fn) {
        std::lock_guard<std::mutex> lk(mu_);
        if (pool_) pool_->run(fn); else fn(0, 1);
    }
    // work ranges per thread, claimed dynamically (an engine's default; BNK_CPU_CHUNKS in the environment wins). The
    // DeepSeek experts (9.4 MiB, 2-bit) measured 0.91 -> 0.64 ms per 3-expert decode step going from 1 to 8: the
    // static split leaves cores idle while the slowest finishes.
    void set_chunks(int n);
    double last_ms = 0;

private:
    const Model * m_ = nullptr;
    const ExpertStore * st_ = nullptr;
    std::unique_ptr<SpinPool> pool_;
    // scratch
    std::vector<uint8_t> xq_;      // per used token: x quantized for the gate/up vec_dot type
    std::vector<int8_t> xq_sep_;   // separated Q8_0 activations: contiguous int8 quants [nu * E]
    std::vector<float> xd_sep_;    // separated Q8_0 activations: pre-converted fp32 scales [nu * (E/32)]
    std::vector<int32_t> xs12_sep_;// separated Q8_0 bias-12 block sums [nu * (E/32)] for MXFP4
    std::vector<int> tok_slot_;    // token -> its row of xq_ (-1: no task)
    std::vector<float> gu_;        // per task: [2*n_ff]
    std::vector<uint8_t> hq_;      // per task: h quantized for the down product
    std::vector<int8_t> hq_sep_;   // separated Q8_0 hidden activations [nt * F]
    std::vector<float> hd_sep_;    // separated Q8_0 hidden scales [nt * (F/32)]
    std::vector<int32_t> hs12_sep_;// separated Q8_0 hidden bias-12 block sums [nt * (F/32)] for MXFP4
    std::unique_ptr<std::atomic<int>[]> rows_done_;
    std::vector<std::vector<int>> groups_;   // tasks of the same expert
    std::vector<int> exp_grp_;               // expert -> group index (-1 when absent), O(1) grouping
    std::vector<int> g_off_;                 // contiguous group-local slot offset for each group
    std::vector<int> task_slot_;             // task index -> contiguous group-local slot
    int chunks_per_thread_ = 1;
    bool chunks_env_ = false;
    int rows_done_n_ = 0;
    std::mutex mu_;
};

}  // namespace bnk
