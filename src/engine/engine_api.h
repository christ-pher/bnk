// What the generator, the server and the command line need from an engine: the MoE engine (engine.h) and the
// dense engine (dense/dense_engine.h) both implement it, so the layers above run either model family unchanged.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/model.h"
#include "engine/sampler.h"
#include "kernels/gemv.h"

namespace bnk {

class ImageStore;

struct StageTimes {
    double total_ms = 0, cpu_experts_ms = 0, ple_ms = 0, wait_ms = 0;
    int64_t misses = 0, routed = 0;
    int64_t pulled = 0, pull_used = 0, pull_late = 0;   // decode's PCIe lane: experts pulled into staging slots, those the
                                                        // routing used, pulls still in flight after the layer's FFN
    int calls = 0;
};

struct ParkStats { int64_t parks = 0, restores = 0, evictions = 0, forks = 0; double park_ms = 0, restore_ms = 0, fork_ms = 0; };

// one pipeline stage (GPU) as the telemetry shows it
struct StageInfo {
    int device = 0, layer_begin = 0, layer_end = 0;
    int experts_resident = 0;      // MoE: experts held in this GPU's cache
    size_t cache_bytes = 0;        // ... and their VRAM
    double gpu_ms = 0;             // GPU time in decode forwards, summed
    int64_t gpu_forwards = 0;
    double prompt_ms = 0;          // wall time in prompt chunks
    int64_t prompt_tokens = 0;
};

// The speculative drafter (the model's MTP layer): K/V per conversation slot, drafts from the main model's final
// residual rows. Cell i pairs residual row i with the token at position i+1 and predicts the token at i+2.
class Drafter {
public:
    virtual ~Drafter() = default;
    // K/V for cells cell0..cell0+n-1 from main-model residual rows R (device, [n][res_dim]) and the tokens that
    // follow them; with `draft`, the full layer on the last row: returns its greedy draft (prob in *prob)
    // and keeps its residual for step(). Returns -1 when !draft.
    virtual int run(const float * R_rows, const int32_t * next_tokens, int n, int cell0, bool draft, float * prob) = 0;
    // One more draft from the last residual, pairing it with `tok` at `cell`.
    virtual int step(int32_t tok, int cell, float * prob) = 0;
    // Lookahead chain step (called only by Generator::next_lookahead() to speculate Window k+1 while Stage 0 runs Window k).
    virtual int chain_step(int32_t tok, int cell, float * prob) { return step(tok, cell, prob); }
    virtual bool is_block_drafter() const { return false; }
    // Batched drafting: several conversations' drafter passes in one forward. run_multi is run() for every item;
    // step_multi is step() for the items given by index into the last run_multi/step_multi.
    struct RunItem { int slot; const float * R_rows; const int32_t * tokens; int n; int cell0; };
    struct StepItem { int prev; int32_t tok; int cell; };   // prev: the item's index in the previous call
    virtual void run_multi(const std::vector<RunItem> & items, int32_t * tok_out, float * prob_out) = 0;
    virtual void step_multi(const std::vector<StepItem> & items, int32_t * tok_out, float * prob_out) = 0;
    // A drafter that samples its drafts (at the request's temperature, set_temperature; 0 = greedy): draft i of
    // slot's last block came from this distribution (token, prob), and the verifier accepts it with probability
    // min(1, p/q), else draws from max(0, p - q): the target's distribution exactly. nullptr: a greedy draft
    // (a point mass: accepted with probability p).
    virtual void set_temperature(float) {}
    virtual void set_sampling(const SamplingParams & sp) { set_temperature(sp.greedy() ? 0.f : sp.temperature); }
    // Optional per-position draft temperature scale override for the current slot (empty restores default).
    virtual void set_temp_scales(const std::vector<float> &) {}
    virtual void reset_temp_scales() {}
    // the most drafts a round will use (the generator's max_draft): a block drafter can stop its chain there
    virtual void set_max_drafts(int) {}
    virtual const std::vector<std::pair<int32_t, float>> * draft_dist(int /*slot*/, int /*i*/) const { return nullptr; }
    // the distribution of the most recent run()/step() on `slot` (used by lookahead chaining to preserve exact q)
    virtual const std::vector<std::pair<int32_t, float>> * last_dist(int /*slot*/) const { return nullptr; }
    // Optional feedback after a verified round so a calibrated drafter can track observed acceptance.
    virtual void observe_accept(int /*slot*/, int /*drafted*/, int /*accepted*/) {}
    // Optional cross-slot verify-row allocator for multi-slot batches (e.g. DSpark survival-probability pooling).
    // Returns false to fall back to uniform round-robin sharing.
    virtual bool budget_batch_rows(const std::vector<int> & /*slots*/, const std::vector<int> & /*max_drafts*/,
                                   int /*total_rows*/, std::vector<int> & /*out_rows*/) const { return false; }
    double ms = 0;
    int64_t calls = 0;
};

class EngineApi {
public:
    virtual ~EngineApi() = default;
    struct BatchWin { int slot; const int32_t * tokens; int T; bool commit_all; };
    static constexpr int kTopkMax = 1024;

    // ---- shared counters and hooks (the first stage's)
    StageTimes times;
    std::vector<int64_t> layer_routed, layer_misses;   // lifetime routing counters per layer (MoE)
    ParkStats park_stats;
    std::function<void(size_t, size_t)> on_prefill_progress;   // after every prefill chunk: (tokens done, total)
    double last_rebalance_ms = 0;
    int last_T = 0;                     // rows of the last forward (the logits rows)
    bool dump_all = false;              // debugging (disables graphs): residual after every layer
    std::vector<std::vector<float>> dumped_layers;   // dumped_layers[il] = [T][res_dim]

    // ---- the pipeline
    virtual std::vector<int> devices() const = 0;
    virtual int device() const = 0;
    virtual int last_device() const = 0;
    virtual int stages() const = 0;
    virtual StageInfo stage_info(int i) const = 0;
    virtual std::string model_name() const = 0;
    virtual const Config & cfg() const = 0;
    virtual int res_dim() const = 0;   // floats per residual row (hc * n_embd for the HC models, n_embd otherwise)
    virtual Drafter * mtp() = 0;
    virtual int max_ctx() const = 0;
    virtual int cpu_threads() const = 0;
    virtual int64_t graph_captures() const = 0;
    virtual size_t graph_bytes() const = 0;

    // ---- conversation slots
    virtual int slots() const = 0;
    virtual int current_slot() const = 0;
    virtual void select(int slot) = 0;
    virtual void reset() = 0;
    virtual int pos() const = 0;
    virtual const std::vector<int32_t> & history() const = 0;
    virtual void checkpoint() = 0;
    virtual int rollback(int max_pos) = 0;
    virtual void select_conversation(const std::vector<int32_t> & prompt) = 0;
    virtual int reusable(const std::vector<int32_t> & prompt) const = 0;
    // true: select_conversation can fork a prefix another conversation has processed (a shared system prompt)
    // into the current slot without disturbing that conversation; the server then prefers an empty slot for a
    // new conversation over rolling a sibling's slot back
    virtual bool can_fork() const { return false; }
    virtual int park_min() const { return 2048; }   // tokens a conversation must have to be worth keeping (parking)

    // Lookahead on a two-stage pipeline (docs/LOOKAHEAD.md): while the second stage runs a verify window, the
    // first stage runs the window that follows if every draft is accepted. false: unsupported (the calls throw).
    virtual int max_window() const { return kMaxWindow; }   // rows of a decode / verify window (all slots together)
    // snapshot a long prompt every this many tokens too (0: only where the caller asks), so that a later prompt
    // sharing a prefix that ends inside a message resumes near its end instead of reading it all again
    virtual int snap_every() const { return 0; }
    virtual bool lookahead_ok() const { return false; }
    // True when speculation runs on otherwise-idle pipeline stages with zero CPU-expert contention (e.g., 3+ GPUs
    // with 100% resident experts): misses are free, so lookahead can trigger at a much lower confidence threshold.
    virtual bool lookahead_free() const { return false; }
    // `win` through both stages; `chain` is called on a worker thread while the GPUs work and may fill the
    // tokens of the window that would follow full acceptance (returns their count, 0 = none), which the first
    // stage then runs speculatively. stage0_done: `win`'s first-stage half was last round's confirmed
    // speculation (only the second stage runs it).
    virtual void forward_lookahead(const BatchWin &, int /*lane*/, const std::function<int(std::vector<int32_t> &)> & /*chain*/,
                                   bool /*stage0_done*/) { throw std::runtime_error("lookahead: not supported by this engine"); }
    virtual bool spec_pending() const { return false; }   // a speculative window awaits the verdict
    virtual int spec_lane() const { return -1; }
    virtual void spec_confirm() { throw std::runtime_error("lookahead: not supported"); }   // it held: it is the pending window now
    virtual void spec_discard() { throw std::runtime_error("lookahead: not supported"); }   // it did not
    // a request ends while its next window's first-stage half is pending (a confirmed speculation): that half
    // is dropped, the slot's state is what the verified windows committed
    virtual void spec_abort() {}
    virtual void set_busy(const std::vector<int> & slots) = 0;
    virtual int parked() const = 0;
    virtual size_t parked_bytes() const = 0;
    virtual void drop_parked_all() = 0;
    // at shutdown: keep what can be kept for the next start (the DeepSeek engine writes its conversations to disk)
    virtual void persist() {}
    virtual void save_counts() = 0;

    // ---- hot-loadable rank-1 output projection (abliteration, e.g. Huihui Qwen4):
    // W' = (I - alpha * u u^T) W applied at run time on layers [layer_lo, layer_hi] without touching weights.
    struct AblitInfo {
        bool loaded = false;
        int layer_lo = 0, layer_hi = -1;
        float default_alpha = 0.f;
        uint64_t generation = 0;   // bumped on every load so stale KV caches are never reused
        std::string path;
    };
    virtual bool supports_ablit() const { return false; }
    virtual AblitInfo load_ablit(const std::string & /*path*/) {
        throw std::runtime_error("abliteration hot-load is not supported by this engine");
    }
    virtual void unload_ablit() {}
    virtual AblitInfo ablit_info() const { return {}; }
    virtual void set_slot_ablit(float /*alpha*/) {}
    virtual float slot_ablit() const { return 0.f; }
    virtual int reusable_for(const std::vector<int32_t> & prompt, float alpha) const {
        return alpha == 0.f ? reusable(prompt) : 0;
    }
    virtual void select_conversation(const std::vector<int32_t> & prompt, float /*alpha*/) {
        select_conversation(prompt);
    }

    // ---- forwards
    virtual void prefill(const std::vector<int32_t> & tokens) = 0;
    virtual void forward(const int32_t * tokens, int T, bool commit_all = true) = 0;
    virtual void forward_batch(const std::vector<BatchWin> & wins) = 0;
    virtual void forward_pipe(const std::vector<BatchWin> & first, int first_lane, const std::vector<BatchWin> & second,
                              int second_lane) = 0;
    virtual bool supports_pipe_decode() const { return stages() == 2; }
    // True when the built-in drafter lives on stage 0's GPU (separate from stage 1), so 2-slot pipelining can
    // overlap GPU 0 drafting of the previous lane with GPU 1 Stage 1 of the current lane.
    virtual bool mtp_overlaps_stage1() const { return false; }
    virtual void forward_pipe_overlap(const std::function<std::vector<BatchWin>()> & build_first, int first_lane,
                                      const std::vector<BatchWin> & second, int second_lane) {
        auto first = build_first ? build_first() : std::vector<BatchWin>{};
        forward_pipe(first, first_lane, second, second_lane);
    }
    virtual int row0_of(int slot) const = 0;
    virtual void commit(int c) = 0;
    virtual const float * residual_dev() const = 0;
    virtual void set_mtp_pending(const float * R_row_dev, int cell) = 0;
    virtual const float * mtp_pending_R() const = 0;
    virtual int mtp_pending_cell() const = 0;

    // ---- logits of the last forward
    virtual int argmax(int t) = 0;
    virtual void argmax_all(int T, int32_t * out, int row0 = 0) = 0;
    virtual std::vector<float> logits_host(int t) = 0;
    virtual void logits_rows_host(int T, float * out, int row0 = 0) = 0;
    virtual void topk_rows_host(int row0, int T, int K, int32_t * ids, float * vals, double * z = nullptr,
                                float temp = 1.f) = 0;

    // ---- telemetry
    virtual int64_t cache_swaps() const = 0;
    virtual int cache_slots(int il) const = 0;
    virtual int cache_resident() const = 0;
    virtual size_t cache_bytes() const = 0;
    virtual size_t kv_bytes_mapped() const = 0;

    // ---- images (vision/images.h): the store the server registers a prompt's images with; nullptr: no vision
    virtual ImageStore * images() { return nullptr; }
};

}  // namespace bnk
