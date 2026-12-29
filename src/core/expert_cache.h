// The VRAM tier of the routed experts: per-layer slot regions holding the most-used experts' blobs.
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/model.h"
#include "core/vmem.h"
#include "cpu/expert_pool.h"
#include "kernels/moe.h"

namespace bnk {

using Ranking = std::vector<std::pair<int, int>>;  // (layer, expert), hottest first

// The expert ranking from bnk's routing-counts file (BNKC); empty when unreadable.
Ranking load_ranking(const std::string & path, int n_layer, int n_expert);
// Ranking from routing counts [n_layer][n_expert]: most routed first, ties interleaved across layers.
Ranking ranking_from_counts(const std::vector<uint32_t> & counts, int n_layer, int n_expert);
bool save_counts(const std::string & path, const std::vector<uint32_t> & counts, int n_layer, int n_expert);
// `rank` restricted to layers [l0, l1) and completed with every missing pair (the order plan()/init() fill in)
Ranking complete_ranking_public(const Ranking & rank, int n_layer, int n_expert, int l0, int l1);
std::vector<uint32_t> load_counts(const std::string & path, int n_layer, int n_expert);
// delta += old, then halved (all of it) while the total exceeds the cap (BNK_COUNTS_CAP routings, default 2^28): the
// file ranks by a sliding window of the recent workload rather than everything ever served
void merge_counts(std::vector<uint32_t> & delta, const std::vector<uint32_t> & old);
// The warm start: the experts that were in VRAM at the last save (`<counts>.resident`, BNKR), hottest first. The
// counts file ranks by a long window of routings while the adaptive tier follows the recent ones, so after a
// restart the counts ranking alone rebuilds an older placement and the cache has to adapt again.
Ranking load_resident(const std::string & path, int n_layer, int n_expert);
bool save_resident(const std::string & path, const Ranking & r, int n_layer, int n_expert);
inline std::string resident_path(const std::string & counts_path) { return counts_path + ".resident"; }
// The load-time ranking from a counts file: the saved resident set first (unless BNK_WARM_START=0), then the
// counts' ranking (init() completes it and drops repeats). `warm` reports whether a resident set was used.
Ranking warm_ranking(const std::string & counts_path, int n_layer, int n_expert, bool * warm = nullptr);

class ExpertCache {
public:
    ~ExpertCache();
    // Fills up to `budget` bytes of VRAM following `rank` (completed with every remaining pair). Each layer's
    // slots live in an elastic region charged to `vb`, so the cache can later shrink() and grow().
    // A pipeline stage (several GPUs) caches only layers [l0, l1) (l1 < 0: every layer).
    // `cs`: the cold experts' blobs (model.h ColdGroup); every cold expert gets a slot of its own region first,
    // the hot ranking fills what is left of the budget.
    void init(const Model & m, const ExpertStore & st, size_t budget, Ranking rank, cudaStream_t s, bool verbose,
              VramBudget * vb, int l0 = 0, int l1 = -1, const ColdStore * cs = nullptr);
    // The per-layer slot counts init() would choose, without allocating.
    static std::vector<int> plan(const Model & m, const ExpertStore & st, size_t budget, const Ranking & rank,
                                 int l0 = 0, int l1 = -1);
    bool owns(int il) const { return il >= l0_ && il < l1_; }
    // Gives back at least `need` bytes: drops the coldest slots (moving any hot expert out of a layer's tail
    // first) and unmaps the freed pages. Synchronizes `s`. Returns the bytes freed.
    size_t shrink(size_t need, cudaStream_t s);
    // Takes up to `avail` bytes: new slots for the hottest non-resident experts, filled now. Returns bytes used.
    size_t grow(size_t avail, cudaStream_t s);
    // grow() without the wait: the new slots are mapped and left empty, and fill_empty() fills them a batch per call
    // (the copy stream, like the adaptive swaps), hottest experts first. The turn that gave the VRAM back does not
    // wait for gigabytes of copies; decoding meanwhile treats the empty slots' experts as misses.
    size_t grow_async(size_t avail, cudaStream_t s);
    // starts up to `max_fills` copies into empty slots (none while earlier swaps are still in flight); returns how many
    int fill_empty(cudaStream_t s, int max_fills);
    bool has_empty() const { return empty_slots_; }
    // how hot expert e of layer il is (the adaptive routing frequency, the initial ranking breaking ties): the prompt
    // path's CPU share takes a layer's coldest outside experts
    float heat(int il, int e) const { return value(il, e); }
    // experts of layer il that are resident (slots may also be empty after a grow, until filled)
    int resident(int il) const { return resident_l_[il]; }
    // experts of layer il without a mapped slot right now (also those whose swap into a slot is still in flight:
    // the old expert is unmapped at once, the new one only when its copy finishes)
    int unmapped(int il) const {
        int n = 0;
        for (int e = 0; e < n_expert_; ++e) n += slot_of_host_[(size_t) il * n_expert_ + e] < 0;
        return n;
    }
    // VRAM bytes of one expert of layer il (R-layout rows)
    static size_t slot_bytes(const Model & m, int il);
    static size_t slot_bytes_for(const Model & m, int gate_type, int down_type);
    MoeLayerDesc desc(int il) const;          // the hot region (slots [0, n_expert))
    int n_cold_groups(int il) const { return (int) cold_sb_[il].size(); }
    MoeLayerDesc desc_cold(int il, int g) const;   // cold region g (slots [n_expert * (1 + g), + its experts))
    int resident() const { return resident_; }
    size_t bytes() const;
    int slots(int il) const { return (int) slot_expert_[il].size(); }
    // n slots past the layer's resident ones, mapped (the budget charged) but unassigned: a decode-time staging area
    // whose slots the hit kernels address like any other (base + slot * blob). spare_slot(il, p) is slot p of them.
    void reserve_spare(int il, int n);
    int spare_slot(int il, int p) const { return (int) slot_expert_[il].size() + p; }
    // Free the init-time ggml staging buffer (safe for engines like DsEngine that never call grow() after init).
    void release_init_stage();

    // Temporarily lend `need` bytes of VRAM from tail cache pages to pinned host RAM (e.g. for elastic prefill
    // workspaces or 3-GPU prompt helpers), then restore losslessly to the exact same virtual addresses so CUDA
    // graphs and resident counts remain untouched. Supports nested LentSets (e.g. pf_lent_ + help_lent_) and
    // exposes complete R-layout host blobs for lent slots so prefill can stream them seamlessly over PCIe.
    struct LentLayer { int il; size_t orig, kept, save_from, save_len, buf_off; int prev_active; };
    struct LentSet {
        std::vector<LentLayer> layers;
        uint8_t * pool = nullptr;
        size_t cap = 0;
        bool pinned = false;
        ~LentSet();
        bool prealloc(size_t bytes, bool pin);
        bool empty() const { return layers.empty(); }
        size_t bytes() const { size_t b = 0; for (const auto & L : layers) b += L.orig - L.kept; return b; }
    };
    size_t lend(size_t need, LentSet & out, cudaStream_t s);
    void restore_lent(LentSet & in, cudaStream_t s);
    bool is_lent() const { return lent_depth_ > 0; }
    // Whether expert e's slot is currently mapped in VRAM (false if not resident OR currently lent out).
    bool is_resident_now(int il, int e) const {
        const int sl = slot_of_host_[(size_t) il * n_expert_ + e];
        return sl >= 0 && (active_slots_.empty() || sl < active_slots_[il]);
    }
    // If expert e is resident in this cache but its slot is currently lent to host RAM, returns its complete
    // contiguous R-layout blob in host RAM; otherwise nullptr.
    const uint8_t * lent_blob(int il, int e) const {
        const int sl = slot_of_host_[(size_t) il * n_expert_ + e];
        if (sl < 0 || active_slots_.empty() || sl < active_slots_[il]) return nullptr;
        return (size_t) sl < lent_blob_of_[il].size() ? lent_blob_of_[il][sl] : nullptr;
    }
    bool lent_blob_pinned(int il, int e) const {
        const int sl = slot_of_host_[(size_t) il * n_expert_ + e];
        if (sl < 0 || active_slots_.empty() || sl < active_slots_[il]) return false;
        return (size_t) sl < lent_pinned_of_[il].size() && lent_pinned_of_[il][sl] != 0;
    }
    // Prompt-seeded direct-DMA cache warmup: promotes up to `max_per_layer` prompt-hot non-resident experts per
    // owned layer into VRAM via direct VRAM->RAM D2H + RAM->VRAM H2D (zero NVMe I/O when store.is_rlay(il)).
    int warmup_from_counts(const std::vector<uint32_t> & counts, int max_per_layer, cudaStream_t s,
                           ExpertStore & store, std::mutex * store_mu = nullptr);
    // Seed dual-timescale adaptive scores (slow long-term + fast local EMA) from persistent BNKC counts at load time.
    void seed_counts(const std::vector<uint32_t> & counts);
    // Fold a prompt's routing histogram into the dual-timescale scores in <0.1 ms (zero GPU sync/TTFT stall).
    void ingest_prompt_counts(const std::vector<uint32_t> & counts);

    // Adaptive tier. Call between forwards on the compute stream: finishes copies that are done, then
    // plans new swaps from routing counts (device [n_layer][n_expert], cumulative) and starts their
    // copies on a side stream. Returns the number of swaps started.
    int adapt(const uint32_t * counts_dev, cudaStream_t s, int max_swaps);
    // The adaptive tier for a disjoint placement (a resident expert has no host copy, docs/DEEPSEEK.md): the hottest
    // non-resident expert of a layer takes the slot of its coldest resident one, which first gets a host copy in one
    // of the store's spare blobs (a helper thread writes it from the mapped model file). Between forwards on the
    // compute stream: (1) maps the copies that finished and releases the host blobs of the experts now resident,
    // (2) for exchanges whose host copy is written, unmaps the leaving expert and starts the incoming one's copy,
    // (3) plans new exchanges from the routing counts. Every expert is resident or in the store at every moment,
    // and often both for a moment. Returns the exchanges started. Needs the store built with spare blobs.
    int adapt_exchange(const uint32_t * counts_dev, cudaStream_t s, int max_swaps, ExpertStore & store);
    // Non-blocking progress of in-flight exchanges (completes finished H2D -> slot_of and launches H2D for finished D2H).
    void advance_exchanges(cudaStream_t s, ExpertStore & store);
    int exchanges_pending() const { return (int) xs_.size(); }
    // makes stream `s` wait for every exchange copy enqueued so far (the forward runs after the slots it may touch
    // are settled; a GPU-side wait, the host does not block)
    void wait_exchanges(cudaStream_t s);
    int64_t swaps_done = 0;
    const std::vector<int> & slot_experts(int il) const { return slot_expert_[il]; }
    int slot_of(int il, int e) const { return slot_of_host_[(size_t) il * n_expert_ + e]; }
    // this cache's resident experts (mapped, or on their way into a slot), hottest first by the adaptive score
    Ranking resident_ranking() const;

private:
    const Model * m_ = nullptr;
    const ExpertStore * st_ = nullptr;
    int n_layer_ = 0, n_expert_ = 0, resident_ = 0;
    int l0_ = 0, l1_ = 0;   // the layers this cache serves
    std::vector<ElasticBuf> layer_buf_;   // each layer's slots, slot i at i * slot_bytes
    std::vector<uint8_t *> layer_base_;
    std::vector<size_t> sb_;               // slot bytes per layer
    const ColdStore * cs_ = nullptr;
    std::vector<std::vector<ElasticBuf>> cold_buf_;   // [layer][group]: the cold bands' regions (never shrunk)
    std::vector<std::vector<uint8_t *>> cold_base_;
    std::vector<std::vector<size_t>> cold_sb_;
    size_t cold_bytes_ = 0;
    // ggml blobs (src, `bb` bytes each, of types gate_type / down_type) repacked into R slots at dst
    void fill_blobs(const std::vector<uint8_t *> & dst, const std::vector<const uint8_t *> & src, size_t bb, int gate_type,
                    int down_type, cudaStream_t s);
    std::vector<int> resident_l_;
    std::vector<float> rank_value_;        // [n_layer * n_expert]: from the initial ranking, hottest highest
    float value(int il, int e) const;
    void finish_pending(cudaStream_t s, bool wait);
    std::vector<std::vector<int>> slot_expert_;
    std::vector<int32_t> slot_of_host_;
    int32_t * slot_of_dev_ = nullptr;
    // adaptive state
    cudaStream_t copy_ = nullptr;
    cudaStream_t copy_d2h_ = nullptr;   // separate D2H copy stream so V100 dual copy engines run H2D + D2H full-duplex
    uint32_t * counts_host_ = nullptr;  // pinned host buffer for update_scores() (zero pageable bounce / heap alloc)
    std::vector<uint32_t> last_counts_;
    std::vector<float> score_;
    std::vector<float> slow_score_;
    bool dual_scores_ = true;
    struct Pending { int il, slot, expert; bool was_empty; cudaEvent_t done; };
    std::vector<Pending> pending_;
    uint8_t * stage_ = nullptr;       // ggml blobs on their way to an R slot
    size_t stage_bytes_ = 0;
    uint8_t ** dst_ptrs_ = nullptr;   // device array of slot pointers for the repack kernel
    uint8_t * swap_stage_ = nullptr;  // adaptive swaps: one stage per in-flight swap
    uint8_t ** swap_ptrs_ = nullptr;
    int swap_n_ = 0;
    bool all_rlay_ = false;      // every owned layer is already in R-layout inside st_ (zero-repack direct DMA)
    bool empty_slots_ = false;   // grow_async left slots to fill
    size_t grow_impl(size_t avail, cudaStream_t s, bool async);
    size_t slot_add(int l, size_t n) const;
    int stage_n_ = 0;
    void fill(int il, const std::vector<int> & slots, const std::vector<int> & experts, cudaStream_t s);
    std::vector<char> busy_;   // [n_layer * n_expert]: expert involved in an in-flight swap
    // shared by adapt() and adapt_exchange(): the copy stream and staging, the decayed routing scores, the plan
    void adapt_init(int max_swaps);
    void update_scores(const uint32_t * counts_dev, cudaStream_t s);
    struct Cand { float gain; int il, slot, in; };
    std::vector<Cand> plan_swaps() const;   // per layer at most one: the hottest non-resident vs the coldest resident
    // the exchange: a leaving expert's host copy (the helper thread), then the GPU copy of the incoming one
    struct Exchange {
        int il, slot, in, out, blob, stage;
        std::atomic<int> host_done{0};
        bool gpu_started = false;
        cudaEvent_t d2h_done = nullptr;
        cudaEvent_t done = nullptr;
    };
    int lent_depth_ = 0;
    uint8_t * lend_bounce_[2] = {nullptr, nullptr};   // 2 x 16 MiB pinned DMA bounce for stall-free lend/restore
    cudaEvent_t lend_ev_[2] = {nullptr, nullptr};
    std::vector<int> active_slots_;                        // per layer: slots currently backed by VRAM
    std::vector<std::vector<const uint8_t *>> lent_blob_of_; // [il][sl]: R-layout host blob while lent
    std::vector<std::vector<uint8_t>> lent_pinned_of_;       // [il][sl]: 1 if lent_blob_of_ is CUDA-pinned
    std::vector<std::unique_ptr<Exchange>> xs_;
    std::vector<int> stage_free_;          // swap_stage_ slots not in use
    std::thread copier_;
    std::mutex hq_mu_;
    std::condition_variable hq_cv_;
    std::deque<Exchange *> hq_;
    bool hq_stop_ = false;
    ExpertStore * xstore_ = nullptr;
    cudaEvent_t xchg_done_ = nullptr;   // recorded on copy_ after the latest exchange copies
    void copier_main();
};

}  // namespace bnk
