// The DeepSeek-V4.1-Flash forward over a window of up to kMaxWindow tokens (docs/DEEPSEEK.md).
//
// Built like the two Qwen engines: one forward is one CUDA graph launch per pipeline stage (captured per window
// layout and context bucket); the routed experts resident in each GPU's cache run there, the others go through the
// per-layer mailboxes to the CPU pool, which the calling thread services while the graphs run. Experts are placed
// disjointly: a resident expert has no host copy. Prompts go through decode windows for now.
#pragma once

#include <atomic>
#include <condition_variable>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <functional>
#include <thread>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "core/expert_cache.h"
#include "core/util.h"
#include "core/vmem.h"
#include "cpu/expert_pool.h"
#include "deepseek/ds_model.h"
#include "deepseek/ds_spark.h"
#include "deepseek/ds_ops.h"
#include "engine/engine.h"
#include "engine/engine_api.h"
#include "kernels/gemv.h"
#include "kernels/moe.h"

namespace bnk {

// A drafter with no drafts of its own: the generator drafts only when it has a drafter, and with this one its
// prompt-lookup proposals (what followed the sequence's last tokens earlier: copied text, code, tool scaffolding)
// become the drafts. DSpark, the model's own draft head (3 MoE layers of 128 experts), is not ported yet: a verified
// window row cost 0.43-0.48 of a plain round with the static placement (the CPU expert reads of the extra token),
// 0.13-0.19 with the adaptive exchange, which makes the port worth it (docs/DEEPSEEK-NEXT.md, 2026-10-26).
class LookupOnlyDrafter : public Drafter {
public:
    int run(const float *, const int32_t *, int, int, bool, float * prob) override { if (prob) *prob = 0.f; return -1; }
    int step(int32_t, int, float * prob) override { if (prob) *prob = 0.f; return -1; }
    void run_multi(const std::vector<RunItem> & items, int32_t * tok_out, float * prob_out) override {
        for (size_t i = 0; i < items.size(); ++i) { tok_out[i] = -1; prob_out[i] = 0.f; }
    }
    void step_multi(const std::vector<StepItem> & items, int32_t * tok_out, float * prob_out) override {
        for (size_t i = 0; i < items.size(); ++i) { tok_out[i] = -1; prob_out[i] = 0.f; }
    }
};

class DsEngine : public EngineApi {
public:
    ~DsEngine();
    void load(const std::string & path, const EngineOptions & opt);

    // ---- EngineApi
    std::vector<int> devices() const override;
    int device() const override { return dev_; }
    int last_device() const override { return next_ ? next_->last_device() : dev_; }
    int stages() const override { return next_ ? 1 + next_->stages() : 1; }
    StageInfo stage_info(int i) const override;
    std::string model_name() const override { return model_.gguf.get_str("general.name", "bnk"); }
    const Config & cfg() const override { return model_.cfg; }
    int res_dim() const override { return model_.ds.hc_dim(); }
    // the DSpark drafter when loaded (--mtp FILE; it lives on the stage with the head and the target layers), else
    // the lookup-only drafter
    Drafter * mtp() override {
        for (const DsEngine * s = this; s; s = s->next_.get()) if (s->spark_) return s->spark_.get();
        return lookup_drafter_.get();
    }
    int max_ctx() const override { return opt_.max_ctx; }
    // the prompt images' store (--mmproj; on the first stage, GPU 0): docs/VISION.md
    ImageStore * images() override { return images_ && images_->enabled() ? images_.get() : nullptr; }
    int cpu_threads() const override { return cpu_->threads(); }
    int64_t graph_captures() const override { return graph_captures_ + (next_ ? next_->graph_captures() : 0); }
    size_t graph_bytes() const override { return graph_bytes_ + (next_ ? next_->graph_bytes() : 0); }

    int slots() const override { return (int) seqs_.size(); }
    int current_slot() const override;
    void select(int slot) override;
    void reset() override;
    int pos() const override { return (int) cur_->history.size(); }
    const std::vector<int32_t> & history() const override { return cur_->history; }
    void checkpoint() override;
    int rollback(int max_pos) override;
    // parked conversations (ds_park.cpp, docs/DS-PARK-PLAN.md): the state that can reuse the most of `prompt`
    // becomes the live one: the live state, a parked one it continues (restored), or the prefix a parked one shares
    // with it (copied out up to that one's snapshot; the entry stays). The live conversation is parked first when the
    // request would lose at least park_min tokens of it. No-op unless park_gib > 0.
    void select_conversation(const std::vector<int32_t> & prompt) override;
    void select_conversation(const std::vector<int32_t> & prompt, float alpha) override;
    int reusable(const std::vector<int32_t> & prompt) const override;
    int reusable_for(const std::vector<int32_t> & prompt, float alpha) const override;
    bool supports_ablit() const override { return true; }
    AblitInfo load_ablit(const std::string & path) override;
    void unload_ablit() override;
    AblitInfo ablit_info() const override { return ablit_info_; }
    void set_slot_ablit(float alpha) override;
    float slot_ablit() const override { return cur_->ablit_alpha; }
    int park_min() const override { return opt_.park_min; }
    void set_busy(const std::vector<int> & slots) override {
        busy_.assign(seqs_.size(), 0);
        for (int s : slots) if (s >= 0 && s < (int) busy_.size()) busy_[s] = 1;
    }
    int parked() const override { return (int) parked_.size(); }
    size_t parked_bytes() const override;
    void drop_parked_all() override;
    void save_counts() override;

    void prefill(const std::vector<int32_t> & tokens) override;
    void forward(const int32_t * tokens, int T, bool commit_all = true) override;
    void forward_batch(const std::vector<BatchWin> & wins) override;
    static constexpr int kLanes = 2;
    static constexpr int kMaxSlots = 8;
    void forward_pipe(const std::vector<BatchWin> & first, int first_lane, const std::vector<BatchWin> & second,
                      int second_lane) override;
    bool supports_pipe_decode() const override { return stages() >= 2; }
    // On 3+ GPUs, DSpark lives on GPU 2 (last stage), which is idle while Stage 1 (GPU 1) runs `second`!
    bool mtp_overlaps_stage1() const override {
        if (stages() < 3) return false;
        const DsEngine * s = this;
        while (s->next_) s = s->next_.get();
        return s->spark_ != nullptr;
    }
    void forward_pipe_overlap(const std::function<std::vector<BatchWin>()> & build_first, int first_lane,
                              const std::vector<BatchWin> & second, int second_lane) override;
    bool lookahead_ok() const override { return first() && !last_ && next_ && la_on_ && !seqs_.empty() && !seqs_[0]->ring_shadow.empty(); }
    bool lookahead_free() const override { return false; }
    void forward_lookahead(const BatchWin & win, int lane, const std::function<int(std::vector<int32_t> &)> & chain,
                           bool stage0_done) override;
    bool spec_pending() const override { return spec_inflight_ || cur_->spec_T > 0; }
    int spec_lane() const override { return spec_inflight_ || cur_->spec_T > 0 ? cur_->spec_lane : -1; }
    void spec_confirm() override;
    void spec_discard() override;
    void spec_abort() override;
    int row0_of(int slot) const override { return seqs_.at(slot)->last_r0; }
    void commit(int c) override;
    const float * residual_dev() const override { return next_ ? next_->residual_dev() : res_.p; }
    void set_mtp_pending(const float *, int) override {}
    const float * mtp_pending_R() const override { return nullptr; }
    int mtp_pending_cell() const override { return -1; }

    int argmax(int t) override;
    void argmax_all(int T, int32_t * out, int row0 = 0) override;
    std::vector<float> logits_host(int t) override;
    void logits_rows_host(int T, float * out, int row0 = 0) override;
    void topk_rows_host(int row0, int T, int K, int32_t * ids, float * vals, double * z = nullptr, float temp = 1.f) override;

    int64_t cache_swaps() const override { return cache_.swaps_done + (next_ ? next_->cache_swaps() : 0); }
    int cache_slots(int il) const override;
    int cache_resident() const override { return cache_.resident() + (next_ ? next_->cache_resident() : 0); }
    size_t cache_bytes() const override { return cache_.bytes() + (next_ ? next_->cache_bytes() : 0); }
    size_t kv_bytes_mapped() const override;

    double gpu_ms() const { return gpu_ms_; }
    int64_t gpu_forwards() const { return gpu_forwards_; }
    int layer_begin() const { return l0_; }
    int layer_end() const { return l1_; }
    const DsEngine * stage(int i) const { return i == 0 ? this : next_ ? next_->stage(i - 1) : nullptr; }

private:
    // ---- pipeline stages: this stage's device and layers [l0_, l1_); head_ is the first stage
    int dev_ = 0, l0_ = 0, l1_ = 0;
    bool last_ = true;
    DsEngine * head_ = this;
    std::unique_ptr<DsEngine> next_;
    DsEngine * prev_ = nullptr;
    bool first() const { return l0_ == 0; }
    bool owns(int il) const { return il >= l0_ && il < l1_; }
    DsEngine * owner_of(int il) const {
        for (DsEngine * s = head_; s; s = s->next_.get()) if (s->owns(il)) return s;
        return nullptr;
    }
    // the prompt helper (docs/PREFILL-SKIP-PLAN.md item 2b, BNK_DS_PF_HELP=s or s1,s2 for 3 GPUs):
    // helper stages also hold layers [pl0_, pl1_)'s dense weights (elastically in pinned RAM) and a mirror of their
    // state, and run them for a long prompt's skipped groups so all GPUs & PCIe links stay balanced.
    int pl0_ = -1, pl1_ = -1;   // this stage's prompt-only layers [pl0_, pl1_) (-1: none)
    int hand_ = -1;             // where this stage's skipped groups hand over to next_ (-1: no handover)
    int pf_l0() const { return pl0_ >= 0 ? pl0_ : l0_; }
    int pf_end() const { return pl0_ >= 0 ? (pl1_ >= 0 ? pl1_ : l0_) : -1; }
    bool is_pf_only(int il) const { return pl0_ >= 0 && il >= pl0_ && il < pf_end(); }
    bool pf_owns(int il) const { return owns(il) || is_pf_only(il); }
    bool has_helpers() const {
        for (const DsEngine * s = head_; s; s = s->next_.get()) if (s->pl0_ >= 0) return true;
        return false;
    }
    // the mirror's state for positions [0, n): from the owner stage(s) (before skipped groups) / back to them (after)
    void help_sync(bool to_helper, int n);
    bool help_elastic_ = false, help_on_ = true;
    ElasticBuf help_arena_;
    size_t help_saved_stage_ = 0;       // pf_.stage_bytes saved when help_acquire borrows VRAM from pf_.stage_b
    ExpertCache::LentSet help_lent_;    // tail cache pages temporarily lent during skipped prefill groups
    const void * help_seq_ = nullptr;   // the conversation the helper reads for (its mirror maps; the others' do not)
    bool help_acquire(int cells);
    void help_release();
    bool pf_elastic_ = false, pf_on_ = true;
    ExpertCache::LentSet pf_lent_;      // tail cache pages lent while elastic prefill workspace + staging are mapped
    size_t pf_stage_target_ = 0;
    size_t pf_carve(int N, int G, uint8_t * base);
    void pf_acquire(int G_use, size_t stage_override = 0, int N_use = 0);
    void pf_release();
    bool help_map_active() const { return pl0_ >= 0 && (!help_elastic_ || (help_on_ && (const void *) cur_ == help_seq_)); }
    void load_stage(const std::string & path, const EngineOptions & opt);
    void init_cache(const Ranking & rank);
    // the residual rows (hc * E floats) and the pending pre-mix (hc floats) per row between stages: pinned host,
    // or direct device P2P receive buffers (xfer_dev_in_) when peer access is available
    float * xfer_in_[kLanes] = {}, * xfer_out_[kLanes] = {};
    DevBuf<float> xfer_dev_in_[kLanes];
    bool p2p_prev_ = false, p2p_next_ = false, all_p2p_ = false;
    bool pf_ep_active_ = false;   // head_-only: true while EP3 3-GPU expert-parallel prefill is active
    // multi-stage remote KV & candidate-mask mirroring: when a stage boundary falls inside a KV source's consumer
    // span (e.g. 3-GPU 14/14/12 split where stage 2 owns layers 28-39 whose kv_src=20 and cand_src=20 live on stage 1),
    // the consumer stage keeps a local mirror of ckc/ikc (and BNKV buffers) for each ks in remote_kv_srcs_ and
    // receives newly compressed rows + cand bits across the stage boundary.
    std::vector<int> remote_kv_srcs_;   // sorted ks < l0_ mirrored on this stage
    std::vector<int> kv_local_srcs_;    // sorted ks with local ckc/ikc on this stage (remote_kv_srcs_ U owned is_kv_src)
    std::vector<int> kv_push_srcs_;     // sorted ks pushed from this stage to next_ (== next_->remote_kv_srcs_)
    bool need_cand_in_ = false, send_cand_out_ = false;
    DsKvXferLayout kv_xfer_lay_;
    std::vector<uint8_t *> kv_xfer_in_[kLanes], kv_xfer_out_[kLanes];
    std::vector<DevBuf<uint8_t>> kv_xfer_dev_in_[kLanes];
    uint32_t * cand_xfer_in_[kLanes] = {}, * cand_xfer_out_[kLanes] = {};
    DevBuf<uint32_t> cand_xfer_dev_in_[kLanes];
    int32_t * cand_ids_xfer_in_[kLanes] = {}, * cand_ids_xfer_out_[kLanes] = {};
    DevBuf<int32_t> cand_ids_xfer_dev_in_[kLanes];
    DevBuf<uint8_t> kv_stage_;
    bool has_kv_src(int ks) const;
    bool map_has_kv_src(int ks) const;
    void pf_push_kv(int pos0, int N, int lend);
    void pf_post_stage(const int32_t * tokens, int N, int buf, double c0, bool skip, bool use_helper, bool layer_cone,
                       bool release_after = false, int swa_lo_dec = 0);
    void pf_wait_all();
    bool other_busy() const {
        const int cur = current_slot();
        for (int i = 0; i < (int) busy_.size(); ++i) if (i != cur && busy_[i]) return true;
        return false;
    }
    std::vector<char> busy_;
    int lane_ = 0;
    size_t xfer_floats() const { return (size_t) kMaxWindow * (model_.ds.hc_dim() + model_.ds.hc); }
    std::mutex stats_mu_;
    cudaEvent_t ev_out_ = nullptr, ev_t0_ = nullptr, ev_t1_ = nullptr;
    double gpu_ms_ = 0;
    int64_t gpu_forwards_ = 0;

    void reset_here();
    void select_here(int slot);
    void checkpoint_here();
    int rollback_here(int max_pos);
    void commit_here(int c);
    void join_commit();
    void join_commit_here();
    void ensure_ctx(int cells);
    void ensure_ctx_here(int cells);
    void map_ctx(int cells);
    int ctx_bucket(int cells) const;
    void fwd_prepare(const std::vector<BatchWin> & batch, int lane = 0, bool do_engram = true);
    void fwd_launch(cudaEvent_t after);
    void fwd_service();
    void fwd_end();
    bool fwd_graph_ = true;
    cudaGraphExec_t fwd_exec_ = nullptr;
    double fwd_t0_ = 0;
    void save_counts_here();

    std::unique_ptr<LookupOnlyDrafter> lookup_drafter_;   // BNK_DS_LOOKUP=0 turns the lookup drafts off
    // vision (--mmproj): the encoder on the first stage in a fixed workspace from its budget (this engine's expert cache
    // cannot give VRAM back for an encode), and every stage's copy of the image tokens' routing bias
    // (exp_probs_b_vl.f32 beside the mmproj: [n_layer][n_expert])
    void load_vision(const EngineOptions & opt);
    std::unique_ptr<ImageStore> images_;
    ElasticBuf vis_ws_;
    DevBuf<float> probs_b_vl_;
    int32_t image_token_ = 0;            // the vocabulary's image token: the embedding row image cells start from
    // (BNK_DS_VL_BIAS=0, for checks: image cells route with the text bias)
    const float * bias_vl(int il) const {
        static const bool on = env_int("BNK_DS_VL_BIAS", 1) != 0;
        return on && probs_b_vl_.p ? probs_b_vl_.p + (size_t) il * model_.cfg.n_expert : nullptr;
    }
    std::unique_ptr<DsSpark> spark_;     // docs/DSPARK.md; on the last stage
    DevBuf<float> tgt_;                  // its view of the rows at the target layers by position: [kDsRing][n_targets * E]
    std::vector<int> tgt_index_;         // per layer: which target it is, -1 none
    DsModel model_;
    ExpertStore own_store_;
    ExpertStore * store_ = &own_store_;
    // the host share (docs/CEILINGS.md): BNK_DS_HOST_SHARE (fraction of a layer's missed experts the GPU computes
    // from the host store over PCIe, 0 = off), BNK_DS_HOST_MIN (only when a layer misses at least this many experts)
    int host_share256_ = 0, host_min_u_ = 3;
    HostShare host_share(int il) const;
    MoeLayerDesc host_desc(int il) const;
    ExpertCache cache_;
    CpuExpertPool own_cpu_;
    CpuExpertPool * cpu_ = &own_cpu_;
    EngineOptions opt_;
    VramBudget budget_;
    cudaStream_t st_ = nullptr, st_commit_ = nullptr, st_aux_ = nullptr;
    cudaEvent_t ev_verified_ = nullptr, ev_committed_ = nullptr;
    cudaEvent_t ev_aux0_ = nullptr, ev_aux1_ = nullptr;
    bool commit_inflight_ = false;

    // the decode forward
    void enqueue_forward(int T);
    bool layer_forward(int il, int T, bool attn_pre_done = false);
    void engram(int il, int T);
    void attn(int il, int T);
    void moe(int il, int T);
    void head(int T, bool norm_done = false);
    void service_cpu(uint32_t seq, int T);
    void enqueue_commit(int c, bool shadow = false);
    void engram_advise();
    void engram_gather(bool do_advise = true, bool use_pool = true);
    void engram_hash(int e, const std::vector<int32_t> & hist, int p, uint64_t * rows) const;
    void quantize_rows(const float * x, int64_t ldx, int T, int64_t cols, ActQ8 & a) { quantize_act(x, ldx, T, cols, a, st_); }

    struct Checkpoint { int pos = -1; uint64_t age = 0; uint8_t * host = nullptr; };   // host: snap_bytes()
    uint64_t ckpt_age_ = 0;
    static constexpr int kMaxCheckpoints = 8;
    // One conversation's state on this stage: history, the window ring and (at source layers) the compressed
    // latents and index keys of every layer, the compressor's open group, snapshots, and the graphs that bake its
    // buffers' addresses.
    struct Seq {
        std::vector<int32_t> history;
        std::vector<Checkpoint> ckpts;
        int pending_T = 0;
        std::vector<DevBuf<half>> ring;          // [kDsRing][D] per layer
        std::vector<ElasticBuf> ckv_buf, ckv_qh_buf, ckv_sc_buf, ikc_buf; // kv-source layers: [max_ctx / ratio][D or D/2], qh, scales, [..][ID]
        std::vector<DevBuf<half>> ckc, ikc;      // views (FP16 ckc, FP16 ikc)
        std::vector<DevBuf<uint8_t>> ckc_q4;     // bnkv view: [rows][256]
        std::vector<DevBuf<uint8_t>> ckc_qh;     // bnkv6 view: [rows][128]
        std::vector<DevBuf<half>> ckc_sc;        // bnkv view: [rows][2]
        std::vector<half *> ckc_host;            // bnkv pinned host exact FP16 backup
        std::vector<half *> ckc_host_dev;        // bnkv device alias of ckc_host
        std::vector<DevBuf<half>> ckc_cache;     // bnkv 2-way VRAM exact-token cache [kDsBnkvCacheCap][D]
        std::vector<DevBuf<int32_t>> ckc_cache_tag;
        std::vector<DevBuf<uint32_t>> ckc_cache_stamp;
        std::vector<DevBuf<float>> st_kv, st_sc; // kv-source layers with ratio > 1: the open group's raw rows
        // lookahead shadows (non-last stages): ~1.95 MiB ring shadow + 4 KB compressor state shadow per slot
        std::vector<DevBuf<half>> ring_shadow;
        std::vector<DevBuf<float>> st_kv_shadow, st_sc_shadow;
        int spec_T = 0, spec_r0 = 0, spec_lane = -1;
        int ctx_mapped = 0;
        // by lane, the window's index in its batch (the graph reads that window's d_par_ entry), first row, count
        cudaGraphExec_t commit_graphs[kLanes][kMaxSlots][kMaxWindow][kMaxWindow + 1] = {};
        int last_r0 = 0, last_lane = 0, last_wi = 0;
        bool used = false;
        float ablit_alpha = 0.f;
        uint64_t ablit_tag = 0;
    };
    std::vector<std::unique_ptr<Seq>> seqs_;
    Seq * cur_ = nullptr;
    struct Win { Seq * q; int r0, T, pos0; bool commit; };
    std::vector<Win> wins_;
    std::vector<Win> lane_wins_[kLanes];   // each lane's last forward's windows (what a commit of that lane looks up)
    struct FwdGraph { cudaGraphExec_t exec = nullptr; uint64_t used = 0; size_t bytes = 0; bool has_ablit = false; };
    std::map<std::vector<int>, FwdGraph> fwd_graphs_;
    uint64_t fwd_graph_age_ = 0;
    int64_t graph_captures_ = 0;
    size_t graph_bytes_ = 0;
    size_t graph_hold_bytes_ = 0;
    size_t ctx_full_bytes_ = 0;
    static constexpr int kMaxFwdGraphs = 48;
    size_t ctx_mapped_bytes_here() const;
    size_t ctx_unmapped_bytes_here() const;
    bool evict_lru_graph_here();
    size_t reclaim_vram_here(size_t need);
    bool la_on_ = false;
    bool spec_ = false;
    bool spec_inflight_ = false;
    int spec_stages_ = 0, la_done_stages_ = 0;
    void swap_shadow(Seq & q);
    void spec_begin(Seq * q, const std::vector<int32_t> & tokens, int lane, cudaEvent_t after);
    void spec_join();
    static constexpr size_t kGraphBytesEst = 24ull << 20;
    static constexpr int kCtxStep = 8192, kCtxBaseline = 16384;
    int ctx_grid_ = 0;   // the context bucket the graph being captured / run sizes its grids for (cells)
    void alloc_seq(Seq & q);
    void use(Seq * q);
    template <typename F> void each_state(F && f);
    size_t state_floats();
    // what a snapshot holds (device pointer, bytes): the open groups, then every layer's window ring (the 128
    // positions before the snapshot: later positions overwrite their slots, so a rollback must bring them back)
    template <typename F> void each_snap(F && f);
    size_t snap_bytes();

    // ---- parking (ds_park.cpp). Each stage keeps its own entry of a parked conversation (same `used` stamp on
    // every stage): host = this stage's per-position rows up to the history's end, then its snapshot of the live
    // state (each_snap), then (the stage with DSpark) the drafter's rings.
    struct Parked {
        std::vector<int32_t> history;
        std::vector<Checkpoint> ckpts;   // host buffers of snap_bytes()
        uint8_t * host = nullptr;
        size_t cap = 0, bytes = 0;       // bytes: host's part in use plus the snapshots
        uint64_t used = 0;               // the park stamp: identifies the entry on every stage, larger = newer
        int spark_lo = 0, spark_hi = 0;
        float ablit_alpha = 0.f;
        uint64_t ablit_tag = 0;
    };
    std::vector<Parked> parked_;
    uint64_t park_age_ = 0;
    std::vector<std::pair<uint8_t *, size_t>> pin_spare_;   // freed park buffers, reused by the next park
    std::vector<uint8_t *> ck_spare_;                         // freed snapshot buffers
    template <typename F> void each_ctx(int n, F && f);       // the rows holding positions [0, n): (device, bytes)
    size_t park_bytes_here(int n);
    uint8_t * pinned_take(size_t bytes, size_t * cap);
    void pinned_give(uint8_t * p, size_t cap);
    uint8_t * ck_take();
    void ck_give(uint8_t * p);
    void park(uint64_t keep, bool move_ckpts);
    bool park_copy(uint64_t id, bool move_ckpts);
    void restore(uint64_t id);
    void poison_here();   // checks: the live slot's state buffers filled with NaN
    void restore_copy(uint64_t id, bool finish);
    void fork_parked(uint64_t id, int pos);
    void fork_copy(uint64_t id, int pos, bool finish);
    void drop_parked(size_t i);
    void drop_parked_id(uint64_t id);
    int find_parked(uint64_t id) const;
    // ---- parked conversations on disk (the first stage's; ds_park.cpp). One file a conversation under
    // park_dir_ (the model's identity in its name): its history, snapshot positions and every stage's entry.
    struct DiskEntry {
        std::string path;
        std::vector<int32_t> history;
        std::vector<Checkpoint> ckpts;   // positions only
        size_t bytes = 0;
        int64_t stamp = 0;               // write order (oldest out first)
    };
    struct Worker;
    std::string park_dir_;
    size_t disk_limit_ = 0;
    uint64_t disk_identity_ = 0;
    std::vector<DiskEntry> disk_;
    std::mutex disk_mu_;
    std::unique_ptr<Worker> disk_worker_;   // writes evicted entries in the background
    int64_t disk_stamp_ = 0;
    std::string model_path_;
public:
    void persist() override;
private:
    void disk_init();
    uint64_t compute_disk_identity();
    // writes the entry `id` of every stage to disk, taking it out of RAM (async: the writer frees its buffers)
    void disk_write(uint64_t id, bool async);
    uint64_t disk_load(size_t i);   // disk entry i into RAM as a parked entry on every stage: its id (0: failed)
    void disk_trim();
    void disk_drop_all();
    uint32_t seq_ = 0;

    // window inputs (pinned host) and their device copy, one set per lane: in two lanes a stage runs the other lane's
    // forward before this lane's windows are committed, and the commit reads its windows' positions from d_par_
    WinParams * h_par_ = nullptr;   // the current lane's (fwd_prepare points them at lane_ * kMaxSlots)
    WinParams * d_par_ = nullptr;
    WinParams * h_par_base_ = nullptr;
    WinParams * d_par_base_ = nullptr;
    int32_t * h_tok_ = nullptr;
    std::vector<uint8_t *> h_eg_rows_;   // per Engram layer: [W][cols] table rows, mapped
    // hot-loadable rank-1 abliteration (attn_output_b + ffn_down_shexp projection on layers [layer_lo, layer_hi])
    AblitInfo ablit_info_;
    int ablit_n_vecs_ = 0;
    DevBuf<float> ablit_vecs_;
    float * h_ablit_scales_ = nullptr;
    float * d_ablit_scales_ = nullptr;
    bool fwd_any_ablit_ = false;
    uint64_t ablit_tag_for(float alpha) const;
    bool ablit_has_layer(int il) const { return ablit_info_.loaded && il >= ablit_info_.layer_lo && il <= ablit_info_.layer_hi; }
    const float * ablit_vec_for(int il) const {
        return ablit_vecs_.p + (size_t) (ablit_n_vecs_ > 1 ? il - ablit_info_.layer_lo : 0) * model_.ds.n_embd;
    }
    void load_ablit_here(const AblitInfo & info, int n_vecs, const std::vector<float> & vecs);
    void unload_ablit_here();
    void drop_ablit_graphs_here();
    void set_slot_ablit_here(float alpha, uint64_t tag);

    // rotary tables: window layers (plain) and compressed layers (YaRN)
    DevBuf<float> rope_win_, rope_comp_;
    const float * rope_of(int il) const { return model_.ds.ratio[il] ? rope_comp_.p : rope_win_.p; }

    // device activations (kMaxWindow rows)
    DevBuf<float> x_, res_, mixed_, xn_, out_, pre_a_, pre_b_, attn_pre_, post_, comb_, mix_scratch_;
    float * pre_ = nullptr, * pre_next_ = nullptr;   // the pre-mix the next sublayer collapses with / the one after
    DevBuf<float> qr_, qrn_, q_, kvr_, attn_o_, oa_;
    DevBuf<float> iq_, iw_, scores_, cand_scratch_;
    DevBuf<int32_t> idx_, cand_ids_, cand_cnt_;
    DevBuf<uint32_t> cand_;
    DevBuf<int32_t> bnkv_miss_tok_, bnkv_miss_cnt_;
    DevBuf<uint32_t> bnkv_miss_bits_, bnkv_step_ctr_;
    DevBuf<float> bnkv_part_o_, bnkv_part_ml_, bnkv_s_hist_;
    int64_t lds_ = 0;        // row stride of scores_ (compressed rows of the longest context)
    int n_blocks_max_ = 0;
    DevBuf<float> eg_emb_, eg_kv_;
    DevBuf<float> rlogits_, rw_, sg_, su_, shared_out_, moe_out_, ones_, logits_;
    DevBuf<int32_t> rids_, argmax_dev_, topk_ids_;
    DevBuf<float> topk_vals_;
    DevBuf<double> topk_z_;
    DevBuf<int8_t> actq_, actq2_;
    DevBuf<half> acth_, acth2_;
    DevBuf<float> actd_, actd2_;
    DevBuf<int16_t> acts_, acts2_;
    ActQ8 act_, act2_;
    // per lane and kv-source layer: the window's raw compressor projections (kept for the commit)
    std::vector<DevBuf<float>> ckv_raw_[kLanes], sc_raw_[kLanes];
    // The PCIe lane of decode (BNK_DS_PULL=P experts a layer; off by default, see pull_init): in layer il, layer il + 1's router is
    // applied to il's FFN input (Strata's guess: the top expert right 97% of the time), its non-resident picks are
    // pulled from their host copies (the store's memory, mapped) into il + 1's staging slots on a low-priority side
    // stream while il's FFN and il + 1's attention run, and il + 1's slot table is patched so the plan kernel finds
    // them resident: the CPU is spared them. The staging slots are P spare slots at the end of each layer's cache
    // region (ExpertCache::reserve_spare), R-layout like the rest, so the hit kernels need no extra launch: the blob
    // goes host -> pull_raw_ -> repacked into the slot. After il + 1's FFN the table is restored.
    int pull_P_ = 0;
    cudaStream_t st_pull_ = nullptr;
    cudaEvent_t ev_pull_fork_ = nullptr, ev_pull_join_ = nullptr;
    DevBuf<uint64_t> pull_blob_ptr_;         // [n_layer][n_expert] device aliases of the host blobs (0: none)
    DevBuf<uint8_t> pull_raw_;               // P blobs in their file layout, on their way to the slots
    DevBuf<uint8_t *> pull_dst_;             // [layers of this stage][P] the spare slots' addresses, for the repack
    DevBuf<int32_t> pull_picks_, pull_staged_;   // [n_layer][P]
    DevBuf<float> pull_logits_, pull_w_;
    DevBuf<int32_t> pull_ids_;
    DevBuf<uint32_t> pull_stats_;            // staged, used, late
    uint32_t pull_stats_seen_[3] = {0, 0, 0};
    DevBuf<int32_t> pull_state_;             // [n_layer]: 0 idle, 1 a pull in flight, 2 committed (slots patched)
    bool pull_wait_ = false;                 // BNK_DS_PULL_WAIT=1: the plan waits for the pull (the first design)
    void pull_init();
    void pull_predict(int il, int T);        // in layer il, before its FFN: il + 1's routing guessed and its picks made
    void pull_launch(int il);                // after il's plan kernel: the picks' pull forked onto st_pull_ (the plan
                                             // kernel's mailbox writes and a pull's reads of host memory on the same
                                             // link ran the plan 10x slower when they overlapped)
    int pull_pending_ = -1;                  // the layer whose picks await their pull_launch (-1 none)
    // MoE
    MoeScratch moes_;
    DevBuf<uint8_t> hits_buf_;
    DevBuf<float> gu_buf_, hd_buf_, part_buf_;
    DevBuf<int8_t> hq_buf_;
    // 3-GPU Peer-Assisted Decode Miss Co-Execution (~2.2 MiB VRAM/GPU): when this stage is idle during another
    // stage's single-lane forward, it can absorb 1-2 heavy multi-token missed experts directly over its own PCIe
    // 3.0 x16 link via zero-copy store_->dev_base() in parallel with the CPU expert pool!
    static constexpr int kPeerMaxExp = 2;
    struct PeerMiss {
        cudaStream_t st = nullptr;
        DevBuf<uint8_t> hits;
        DevBuf<float> x, gu, hd, part, out;
        DevBuf<int8_t> hq, actq;
        DevBuf<float> actd;
        DevBuf<int16_t> acts;
        DevBuf<half> acth;
        ActQ8 act;
        MoeScratch moes;
        HitList * h_hits = nullptr;
        float * h_out = nullptr;
        bool ready = false;
    } peer_;
    bool peer_miss_on_ = false;   // head_-only: true during single-lane forward_batch, false in forward_pipe
    void peer_miss_init();
    void peer_miss_launch(int il, int T, const float * h_x, const HitList & hl, const MoeLayerDesc & hd);
    void peer_miss_join();
    DevBuf<uint32_t> counts_;
    std::vector<uint32_t> saved_counts_;
    // the adaptive exchange (ExpertCache::adapt_exchange): every adapt_every_ decode window rows, up to adapt_swaps_
    // exchanges in flight per stage; BNK_DS_ADAPT=N sets the interval (0 off), BNK_DS_ADAPT_SWAPS the count
    int adapt_every_ = 0, adapt_swaps_ = 0;
    int64_t fwd_count_ = 0;
    bool adapt_deferred_ = false;
    void run_deferred_adapt();
    uint8_t * mail_ = nullptr;
    size_t mail_stride_ = 0;
    MoeMsg * msg(int il) const { return (MoeMsg *) (mail_ + (size_t) il * mail_stride_); }
    std::vector<ExpertTask> tasks_;

    // ---- batched prompt processing (ds_prefill.cpp): a group of up to pf_group_ tokens (BNK_DS_PF_CHUNKS chunks of
    // pf_max_) runs layer-major: every layer goes over all of the group's chunks (attention and the dense projections
    // per chunk through fp16 tensor-core GEMMs, weights dequantized on the fly), then the layer's routed experts over the
    // whole group at once on the tensor cores: resident ones from the cache, the others streamed from the host store
    // into two staging buffers in waves (the copy engine busy throughout, the next layer's first wave prefetched by
    // rank), the rest on the CPU pool (an adaptive cost model). So every non-resident expert crosses PCIe once per
    // layer per group, not once per chunk. Groups are pipelined over the stages (a worker thread runs group k through
    // the later stages while the first stage reads group k+1).
    Gemm gemm_;
    int pf_max_ = 0;     // tokens per chunk (the attention buffers)
    int pf_group_ = 0;   // tokens per group (the MoE buffers): pf_max_ * chunks
    int pf_lend_ = 0;    // the group's layers end here for the experts (the skip layer on a skipped group)
    void prefill_alloc(int N, int G);
    void prefill_group(const int32_t * tokens, int N, bool skip, bool use_helper, bool layer_cone, int swa_lo_dec = 0);
    // skip: a long prompt's group before its last skip_keep() rows (docs/PREFILL-SKIP-PLAN.md): the layers before
    // skip_layer() as usual, that layer's compressed KV and index keys only, none after it
    void prefill_group_here(const int32_t * tokens, int N, int buf, bool skip, bool use_helper, bool layer_cone,
                            int swa_lo_dec = 0);
    // Encoder SWA bounded replay (DeepInfer pattern): rebuilds layers 0..yl-1 sliding-window rings for an arbitrary
    // even prefix position `target_pos` without overwriting already-computed compressed KV/index caches.
    int rollback_replay(int target_pos);
    void encoder_replay_here(int target_pos, int buf);
    int skip_layer() const;
    int skip_keep() const;
    void pf_kv_only(int il, int c, int N);
    void pf_engram(int il, int c, int N);
    void pf_attn(int il, int c, int N, int pos0, int chunk_trim, int swa_lo = 0, bool skip_compress = false);
    void pf_shared(int il, int row0, int N);
    void pf_moe(int il, int N, int row0);
    void pf_prefetch(int il, const std::vector<int> & order, int nbuf, bool ep_peer = false);
    void pf_ep_peer_run(int il, int N, int k, int P, const MoeLayerDesc & ds, const int32_t * h_ids,
                        const std::vector<int> & cnt, const std::vector<char> & pre_me,
                        const std::vector<int> & my_nr, const half * owner_xg, const float * owner_w,
                        int owner_dev, cudaEvent_t ev_xg);
    void pf_head(int N);
    void pf_engram_gather(int N, int e, int t0, int t1);
    void pf_engram_gather_into(const std::vector<int32_t> & hist, int pos0, int e, int t0, int t1, uint8_t * dst_base,
                               int max_th_cap = 0);
    void pf_engram_pregather_start(int pos0, int N, int buf);
    double pf_eg_ms_ = 0;   // (under head_->stats_mu_)
    void pf_update_costs();
    struct Worker {
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        std::function<void()> job;
        bool busy = false, quit = false;
        std::exception_ptr err;
        Worker();
        ~Worker();
        void post(std::function<void()> f);
        void wait();
    };
    std::unique_ptr<Worker> pf_worker_;
    std::unique_ptr<Worker> la_svc_, la_worker_, spec_worker_;
    float * pf_xfer_in_[2] = {nullptr, nullptr}, * pf_xfer_out_[2] = {nullptr, nullptr};
    uint32_t * pf_cand_in_[2] = {nullptr, nullptr}, * pf_cand_out_[2] = {nullptr, nullptr};
    int32_t * pf_cand_ids_in_[2] = {nullptr, nullptr}, * pf_cand_ids_out_[2] = {nullptr, nullptr};
    // Zero-buffer direct P2P prefill stage-to-stage transfer (copies directly into next_->pf_.res/pre_a after
    // next_->pf_worker_->wait() -> 0 bytes extra VRAM, 13.2 GB/s P2P, zero receiver HBM copy!)
    bool pf_p2p_ = false;
    bool pf_p2p_pending_ = false;
    int pf_p2p_N_ = 0;
    const float * pf_p2p_pre_ = nullptr;
    void pf_send_p2p();
    std::vector<std::vector<int>> pf_rank_;      // per layer: this stage's non-resident experts, hottest first
    double pf_ms_ = 0;
    int64_t pf_tokens_ = 0;
    // the cost model's constants, corrected from measurements as a read goes on (per stage: its own PCIe link; the
    // CPU pool is shared, its scale lives on the first stage)
    double pf_pcie_us_mb_ = 0;
    double pf_cpu_scale_ = 1.0;
    std::atomic<int> pf_active_stages_{0};
    std::vector<uint32_t> pf_prompt_counts_;   // [n_layer * n_expert] routing histogram collected during prefill()
    struct OpProf {
        double engram = 0, hc_attn = 0, attn_qkv = 0, attn_idx = 0, attn_sdpa = 0, attn_o = 0;
        double hc_ffn = 0, moe_route = 0, moe_cpu = 0, moe_shared = 0, moe_hits = 0, moe_reduce = 0, xfer = 0;
        int steps = 0;
    } op_prof_;
    static constexpr int kPfWaves = 32;
    struct {
        // Elastic backing slab holding all group-sized + Phase A/B scratch buffers (0 bytes during decode when pf_elastic_)
        ElasticBuf arena_b;
        size_t arena_max_bytes = 0;
        // Shared backing view aliasing non-overlapping Phase A (attention/engram/shared) and Phase B (MoE) scratch
        DevBuf<uint8_t> scratch;
        // group-sized (pf_group_ rows)
        DevBuf<float> res, xn, pre_a, pre_b, post, comb, shared, moe, cpu, rlog, w, w2;
        DevBuf<int32_t> ids, perm, inv, ids2;    // ids2: the next layer's routing guessed from this layer's input
        DevBuf<uint8_t> vl;                      // 1 for image cells (their routing bias, no Engram)
        bool vl_on = false;                      // the group has image cells
        DevBuf<half> xg, hh, dd;
        // chunk-sized (pf_max_ rows)
        DevBuf<float> mixed, xnc, out, attn_pre, postc, combc, hc_dots, hc_rss;
        DevBuf<float> qr, qrn, q, kvr, attn_o, oa, ckv, sc, iq, iw, scores, cand_scratch, sg, sh;
        DevBuf<int32_t> idx, tok, cand_ids, cand_cnt;
        DevBuf<uint32_t> cand;
        DevBuf<uint8_t> items;
        DevBuf<float> eg_emb, eg_kv;
        DevBuf<half> kwin;                       // kwin: the window keys of the chunk and the 128 positions before it
        DevBuf<int32_t> pos;                     // the first position of every score sub-chunk (device), per chunk
        WinParams * h_par = nullptr;             // pinned, per chunk
        WinParams * d_par = nullptr;
        int n_chunks_max = 0;
        uint8_t * eg_rows = nullptr;             // pinned host, per Engram layer in sequence (slot 0)
        uint8_t * eg_rows_slot[2] = {nullptr, nullptr};
        int eg_active_buf = 0;
        size_t eg_rows_per_layer = 0;
        std::unique_ptr<Worker> eg_pre_worker[2];
        int eg_pre_pos0[2] = {-1, -1};
        int eg_pre_N[2] = {0, 0};
        const std::vector<int32_t> * eg_hist_ref = nullptr;   // immutable prompt history on head_ during prefill()
        int32_t * h_ids = nullptr, * h_ids2 = nullptr, * h_perm = nullptr, * h_inv = nullptr, * h_cpu_map = nullptr;
        int32_t * h_cpu_tok = nullptr;           // the tokens with CPU tasks, compact (their rows go out in that order)
        int xc_rows = 0;                         // rows the compact copy holds (more: every row goes out, as before)
        float * h_w = nullptr, * h_x = nullptr, * h_cpu = nullptr;
        uint8_t * h_items = nullptr;
        // device aliases of the mapped host buffers (read by kernels instead of copy-engine transfers)
        int32_t * d_h_perm = nullptr, * d_h_inv = nullptr, * d_h_cpu_map = nullptr, * d_h_cpu_tok = nullptr;
        float * d_h_cpu = nullptr;
        DevBuf<float> xc;                        // [xc_rows][E]: the CPU tokens' FFN input rows, compact
        uint8_t * d_h_items = nullptr;
        size_t items_bytes = 0;
        int max_blocks = 0;
        ElasticBuf stage_b[2];
        uint8_t * stage[2] = {nullptr, nullptr};
        uint8_t * lent_pin[2] = {nullptr, nullptr};   // lazy pinned H2D bounce so unpinned lent_blob never sync-stalls p.copy
        size_t lent_pin_cap = 0;
        cudaEvent_t lent_copied[2] = {nullptr, nullptr};
        bool lent_pin_busy[2] = {false, false};
        size_t stage_bytes = 0;
        std::vector<int> stage_idx;              // [n_expert] -> index in its stage buffer (-1: not staged), this layer
        std::vector<char> stage_buf;             // [n_expert] -> which buffer
        int toggle = 0;                          // the buffer the next wave takes
        int pre_layer = -1;                      // the layer whose first waves are prefetched
        std::vector<int> pre_list, pre_pos;      // its experts, each one's index in its buffer
        std::vector<char> pre_bufs;              // ... and the buffer
        cudaStream_t copy = nullptr;
        cudaEvent_t copied[2] = {nullptr, nullptr}, used[2] = {nullptr, nullptr}, xready = nullptr;
        cudaEvent_t ev_ep_xg = nullptr, ev_ep_done = nullptr;
        cudaEvent_t wt0[kPfWaves] = {}, wt1[kPfWaves] = {};   // timing of each wave's copies
        int n_timed = 0;
        double timed_mb = 0;
        double cpu_pred_ms = 0, cpu_meas_ms = 0;
        double link_free = 0;                    // host clock: when the copy stream's last queued copy should land
        int score_rows = 0;                      // rows of the indexer's score buffer (the chunk in pieces)
        int n_sub = 0;                           // score sub-chunks per chunk
        DevBuf<half> bnkv_stage_ckc;             // VRAM-staged exact FP16 compressed KV for bnkv prefill
        int bnkv_stage_rows = 0;
        int bnkv_staged_ks = -1;
        int bnkv_staged_rows = 0;
        const Seq * bnkv_staged_seq = nullptr;
    } pf_;
};

template <typename F> void DsEngine::each_snap(F && f) {
    each_state([&](float * d, size_t n) { f((void *) d, n * sizeof(float)); });
    for (int il = l0_; il < l1_; ++il) f((void *) cur_->ring[il].p, cur_->ring[il].n * sizeof(half));
}

template <typename F> void DsEngine::each_state(F && f) {
    const DsConfig & c = model_.ds;
    for (int il = l0_; il < l1_; ++il)
        if (c.is_kv_src(il) && c.ratio[il] > 1) {
            f(cur_->st_kv[il].p, cur_->st_kv[il].n);
            f(cur_->st_sc[il].p, cur_->st_sc[il].n);
        }
}

}  // namespace bnk
