// The Mistral 5 Nano engine (GGUF architecture "nemochonk", docs/NEMOCHONK.md): every weight resident in VRAM, the
// blocks split between the GPUs as a pipeline (stage 0: the embedding and the first blocks; the last stage: the rest,
// the head, and the built-in depth-3 MTP drafter), the three residual streams handed from stage to stage.
// Supports multiple conversation slots with elastic FP16 KV/IK caches (CUDA VMM), batched multi-slot decode
// (forward_batch), and two-lane pipelined decode across 2 GPUs (forward_pipe).
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "chonk/chonk_model.h"
#include "chonk/chonk_mtp.h"
#include "chonk/chonk_offload.h"
#include "chonk/nemosand_bridge.h"
#include "chonk/nemosand_config.h"
#include "chonk/nemosand_hash.h"
#include "chonk/nemosand_sidecar.h"
#include "core/util.h"
#include "core/vmem.h"
#include "engine/engine.h"
#include "engine/engine_api.h"
#include "kernels/gemm.h"
#include "kernels/gemv.h"
#include "kernels/moe.h"
#include "vision/images.h"

namespace bnk {

constexpr int kChonkWin = 16;   // rows of a decode / verify window (all slots together)

class ChonkEngine : public EngineApi {
public:
    ~ChonkEngine();
    void load(const std::string & path, const EngineOptions & opt);

    // ---- NemoSand PLE sidecar (opt-in manifest). The bridge is stateless and
    // contexts are rebuilt from ConvSlot::history + the current window's tokens
    // on every run, so the sidecar works with multiple slots/stages, CUDA
    // graphs, built-in MTP + partial commits/speculation, pipelined prefill,
    // vision (image placeholders are suffix breaks), expert offload, and
    // parking/checkpoint/rollback/reuse/fork -- sidecar state is weights +
    // scratch only, with no per-conversation state to save or restore.
    bool nemosand_active() const { return nemosand_ != nullptr; }
    // Throws only when the manifest layer is outside the loaded block range
    // [stage_b0, stage_b1): every other runtime option (slots, stages, graphs,
    // MTP, mmproj, parking, offload) is supported. A no-op for an inactive
    // (disabled/alpha=0) config.
    static void nemosand_check_load(const NemosandConfig & cfg, const EngineOptions & opt, int n_stages,
                                    int stage_b0, int stage_b1, bool offload);
    // One window of a multi-slot batch: contexts are built against that slot's
    // own history at pos0 and concatenated in span order.
    struct NemosandSpan {
        int slot = 0;
        const int32_t * tokens = nullptr;
        int T = 0;
        int pos0 = 0;
    };
    // Builds this window's bounded contexts from convs_[slot]->history (unmodified), requests
    // donor IDs from the bridge, hashes them, and stages the sidecar rows. Exactly once per
    // run window, before the stage holding the manifest layer executes; a no-op when the
    // sidecar is inactive. pos0 may be < history.size() when the window's tokens were
    // already appended to the history (lookahead stage-1 replay): contexts then use the
    // history prefix [0, pos0) plus tokens.
    void prepare_nemosand(int slot, const int32_t * tokens, int T, int pos0);
    // prepare_nemosand for a whole forward_batch/forward_pipe window set:
    // per-span contexts concatenated in span order, one bridge request, one
    // sidecar staging of T_tot rows. Exactly once per batched window.
    void prepare_nemosand_batch(const std::vector<NemosandSpan> & spans);

    // ---- EngineApi
    std::vector<int> devices() const override;
    int device() const override { return stages_.front()->dev; }
    int last_device() const override { return stages_.back()->dev; }
    int stages() const override { return (int) stages_.size(); }
    StageInfo stage_info(int i) const override;
    std::string model_name() const override { return gguf_.get_str("general.name", "bnk"); }
    const Config & cfg() const override { return stages_.front()->W.base; }
    int res_dim() const override { return cfg_.E; }
    Drafter * mtp() override { return mtp_.loaded() ? &mtp_ : nullptr; }
    int max_ctx() const override { return opt_.max_ctx; }
    int max_window() const override { return kChonkWin; }
    int cpu_threads() const override { return offload_ ? cpu_pool_.threads() : 0; }
    int64_t graph_captures() const override { return graph_captures_; }
    size_t graph_bytes() const override { return 0; }

    int slots() const override { return (int) convs_.size(); }
    int current_slot() const override { return cur_slot_; }
    void select(int slot) override;
    void reset() override;
    int pos() const override { return (int) convs_[cur_slot_]->history.size(); }
    const std::vector<int32_t> & history() const override { return convs_[cur_slot_]->history; }
    void checkpoint() override;
    int rollback(int max_pos) override;
    using EngineApi::select_conversation;
    void select_conversation(const std::vector<int32_t> & prompt) override;
    int reusable(const std::vector<int32_t> & prompt) const override;
    bool can_fork() const override;
    int park_min() const override { return opt_.park_min; }
    bool park_idle() override;
    int snap_every() const override {
        static const int n = getenv("BNK_SNAP_EVERY") ? atoi(getenv("BNK_SNAP_EVERY")) : 8192;
        return n;
    }
    void set_busy(const std::vector<int> & slots) override { busy_slots_ = slots; }
    int parked() const override { return (int) parked_.size(); }
    size_t parked_bytes() const override;
    void drop_parked_all() override;
    void save_counts() override;

    void prefill(const std::vector<int32_t> & tokens) override;
    void forward(const int32_t * tokens, int T, bool commit_all = true) override;
    void forward_batch(const std::vector<BatchWin> & wins) override;
    void forward_pipe(const std::vector<BatchWin> & first, int first_lane, const std::vector<BatchWin> & second,
                      int second_lane) override;
    bool mtp_overlaps_stage1() const override {
        return mtp_.loaded() && stages_.size() == 2 && mtp_stage_ == 0 && stages_[0]->dev != stages_[1]->dev;
    }
    void forward_pipe_overlap(const std::function<std::vector<BatchWin>()> & build_first, int first_lane,
                              const std::vector<BatchWin> & second, int second_lane) override;
    bool lookahead_ok() const override;
    bool spec_pending() const override { return convs_[cur_slot_]->spec_T > 0; }
    int spec_lane() const override { return convs_[cur_slot_]->spec_lane; }
    void forward_lookahead(const BatchWin & win, int lane, const std::function<int(std::vector<int32_t> &)> & chain,
                           bool stage0_done) override;
    void spec_confirm() override;
    void spec_discard() override;
    void spec_abort() override;
    int row0_of(int slot) const override { return convs_.at(slot)->row0; }
    void commit(int c) override;
    const float * residual_dev() const override {
        if (stages_.empty()) return nullptr;
        if (mtp_.loaded() && mtp_stage_ == 0 && stages_.size() > 1) return stages_[0]->res_stage.p;
        return stages_.back()->res_out.p;
    }
    void set_mtp_pending(const float * R_row_dev, int cell) override;
    const float * mtp_pending_R() const override {
        const auto & cs = *convs_[cur_slot_];
        return (mtp_.loaded() && cs.mtp_pending_cell >= 0) ? cs.mtp_pending_R.p : nullptr;
    }
    int mtp_pending_cell() const override { return convs_[cur_slot_]->mtp_pending_cell; }

    int argmax(int t) override;
    void argmax_all(int T, int32_t * out, int row0 = 0) override;
    std::vector<float> logits_host(int t) override;
    void logits_rows_host(int T, float * out, int row0 = 0) override;
    void topk_rows_host(int row0, int T, int K, int32_t * ids, float * vals, double * z = nullptr, float temp = 1.f) override;

    int64_t cache_swaps() const override;
    int cache_slots(int il) const override;
    int cache_resident() const override;
    size_t cache_bytes() const override;
    size_t kv_bytes_mapped() const override;
    ImageStore * images() override { return images_ && images_->enabled() ? images_.get() : nullptr; }

    // tests: every prompt row's logits (device, [n][n_vocab]) for rows pos0.. as they are computed
    std::function<void(int pos0, int n, const float * logits)> logits_hook;
    // tests: the streams after every block of the last forward (host, [block][T][3][E]) when set before it
    bool dump_streams = false;
    std::vector<std::vector<float>> streams_dump;

    // tests: called with "flush_write" / "nemosand" / "block" as the manifest-layer hook runs
    std::function<void(const char *)> nemosand_trace;
    // tests: install an already-built sidecar stack without loading a model (load() builds
    // the same stack from the manifest), seed a slot's history, and run the hook sequence
    // (flush_write -> nemosand_apply) on a scratch stage holding S0 [T][3][E]
    void nemosand_test_install(std::unique_ptr<NemosandConfig> cfg, std::unique_ptr<NemosandBridge> bridge,
                               std::unique_ptr<NemosandHasher> hasher, std::unique_ptr<NemosandSidecar> sidecar);
    void nemosand_test_history(int slot, std::vector<int32_t> history);
    // tests: give an unloaded engine a parking budget so park_slot/restore_parked
    // can run their (stage-free) bookkeeping without loading a model
    void nemosand_test_park_gib(double gib) { opt_.park_gib = gib; }
    std::vector<float> nemosand_test_hook(int T, const std::vector<float> & S0, const WideWr * wr,
                                          const std::vector<float> & u, bool * pend_cleared = nullptr);

private:
    struct WinSpan {
        int slot = 0;
        int r0 = 0;
        int T = 0;
        int pos0 = 0;
        bool commit_all = true;
        bool dsa_active = false;
    };

    struct SlotState {
        // per block of the stage: GDP conv [3][C], state [H][K][V], verify snapshots; elastic MQA K / V / IK caches
        std::vector<DevBuf<float>> conv, ssm, conv_win, ssm_hist;
        std::vector<ElasticBuf> kc, vc, ikc;
        // device pointer arrays for single-launch commit across all GDP blocks of this stage
        DevBuf<const float *> d_conv_win_ptrs, d_ssm_hist_ptrs;
        DevBuf<float *> d_conv_ptrs, d_ssm_ptrs;
    };

    struct Stage {
        int dev = 0;
        cudaStream_t st = nullptr;
        cudaStream_t sb = nullptr;                      // side stream: overlaps routed MoE with mixer + shared expert
        cudaStream_t copy_st = nullptr;                 // dedicated P2P DMA copy stream for pipelined prefill
        cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
        cudaEvent_t done[2] = {nullptr, nullptr};      // stage finished S_buf[buf]
        cudaEvent_t copied[2] = {nullptr, nullptr};    // next stage finished copying S_buf[buf] from previous stage
        cudaEvent_t chunk_done[2] = {nullptr, nullptr};// last stage finished chunk in slot buf
        cudaEvent_t r_copied[2] = {nullptr, nullptr};  // last stage copy_st finished DMA'ing R_rows to stage 0 R_buf[buf]
        VramBudget budget;
        ChonkWeights W;
        ChonkStageCache cache;
        std::vector<int32_t> h_pf_ids;
        DevBuf<TcItem> pf_items_up[2], pf_items_dn[2];
        DevBuf<TcBlock> pf_blocks[2];
        Gemm gemm;
        ActQ8 act, act_sc;
        DevBuf<int8_t> actq, act_scq;
        DevBuf<float> actd, act_scd;
        DevBuf<half> acth, act_sch;
        std::vector<std::unique_ptr<SlotState>> slots;
        std::unique_ptr<SlotState> spec_state;          // Stage 0 shared GDP shadow for single-slot lookahead
        std::vector<DevBuf<float>> pre_ssm;             // Stage 0 pre-confirm ssm snapshot for spec_abort
        int n_gdp = 0;
        // double-buffered streams for pipelined prefill & two-lane decode (S_cur points to S_buf[buf])
        DevBuf<float> S_buf[2];
        DevBuf<float> emb_buf[2];                       // double-buffered [W][E] embeddings for zero-P2P-gather MTP prefill
        DevBuf<float> R_buf[2];                         // stage 0: double-buffered [W][E] R_rows DMA'd from stage 1 for MTP prefill
        DevBuf<float> res_stage;                        // stage 0: [kChonkWin][E] staged decode residuals for GPU 0 MTP
        float * S_cur = nullptr;
        // activations (chunk rows)
        DevBuf<float> h, sc, u, u2, u_moe, x;
        DevBuf<half> xh_sc;   // prefill fp16 shortcut read [W][E]
        DevBuf<float> proj, cy, dbb, o, q, ao, attn_scratch;
        DevBuf<float> rlog, lat, hbuf;
        DevBuf<float> iq, iw, iscore, sp_scratch;   // DSA: indexer queries / head weights, scores
        DevBuf<int32_t> isel, dsa_topk_scratch;
        DevBuf<int> icnt;
        DevBuf<int32_t> tok, mids, mplan, mperm, minv;
        DevBuf<float> mw, my, mqd;
        DevBuf<int8_t> mq;
        DevBuf<half> tc_xh, tc_hh, tc_dh;
        DevBuf<TcItem> tc_items_up, tc_items_dn;
        DevBuf<TcBlock> tc_blocks;
        int tc_max_blocks = 0;
        DevBuf<int> d_pos;          // [2] per-lane pos0 (buf 0 or 1)
        DevBuf<int> d_pos_batch;    // [kChonkWin] per-span pos0 for multi-slot forward_batch
        DevBuf<float> logits;       // last stage: [kChonkWin][n_vocab]
        DevBuf<float> res_out;      // last stage: [kChonkWin][E] readout residual for MTP
        DevBuf<int32_t> argmax_dev, topk_ids;
        DevBuf<float> topk_vals;
        DevBuf<double> topk_z;
        // the write the next block's read applies (fused into it)
        const WideWr * pend_wr = nullptr;
        const float * pend_u = nullptr, * pend_u2 = nullptr;
        double gpu_ms = 0, prompt_ms = 0;
        int64_t forwards = 0, prompt_tokens = 0;
    };

    struct Ckpt {
        int pos = -1;
        std::vector<float> data;
        int mtp_cell = -1;
        std::vector<float> mtp_R;
        int64_t age = 0;
    };

    struct ConvSlot {
        std::vector<int32_t> history;
        std::vector<Ckpt> ckpts;
        DevBuf<float> mtp_pending_R;
        int mtp_pending_cell = -1;
        int pending_T = 0;
        int spec_T = 0;
        int spec_lane = -1;
        int row0 = 0;
        int pipe_pos0 = 0;
        int ctx_mapped = 0;
        cudaGraphExec_t graphs[kChonkWin + 1][2][2] = {};        // single-slot full pipeline [T][dsa][commit_all]
        cudaGraphExec_t s0_graphs[2][kChonkWin + 1][2][2] = {};  // forward_pipe stage 0 [lane][T][dsa][commit_all]
        cudaGraphExec_t s1_graphs[2][kChonkWin + 1][2][2] = {};  // forward_pipe stage 1 [lane][T][dsa][commit_all]
        cudaGraphExec_t spec_graphs[2][kChonkWin + 1][2] = {};   // lookahead stage 0 shadow [lane][T][dsa]
    };

    struct Pinned {
        uint8_t * p = nullptr;
        size_t cap = 0;
    };

    struct Parked {
        uint64_t used = 0;
        std::vector<int32_t> history;
        int mtp_cell = -1;
        std::vector<float> mtp_R;
        std::vector<Ckpt> ckpts;
        std::vector<Pinned> stage_bufs;
        size_t bytes = 0;
    };

    std::vector<std::unique_ptr<Stage>> stages_;
    GgufModel gguf_;
    ChonkConfig cfg_;
    EngineOptions opt_;
    int chunk_ = 2048;
    std::unique_ptr<ImageStore> images_;   // the Pixtral-style encoder (opt.mmproj) on stage 0's GPU
    std::vector<int32_t> seq_;             // history + the window when it holds image cells
    bool has_head_ = true;   // false: a test load of the first blocks only (BNK_CHONK_BLOCKS)
    bool graphs_on_ = true;
    bool offload_ = false;   // true only when routed MXFP4 experts do not all fit in VRAM (or --cache-gib set)
    ChonkHostStore host_store_;
    ChonkCpuPool cpu_pool_;
    int64_t adapt_step_ = 0;
    int64_t graph_captures_ = 0;
    std::vector<std::unique_ptr<ConvSlot>> convs_;
    int cur_slot_ = 0;
    std::vector<int> busy_slots_;
    std::vector<Parked> parked_;
    std::vector<Pinned> spare_;
    uint64_t park_age_ = 0;
    uint64_t restoring_id_ = 0;
    int protect_slot_ = -1;
    int fork_min_ = 64;
    int32_t * h_tok_[2] = {nullptr, nullptr};   // double-buffered pinned tokens + pos0
    int32_t * h_pos_batch_ = nullptr;           // pinned per-span pos0 for forward_batch
    int32_t * h_argmax_ = nullptr;              // pinned D2H staging for argmax_all
    int32_t * h_topk_ids_ = nullptr;            // pinned D2H staging for topk_rows_host
    float * h_topk_vals_ = nullptr;
    double * h_topk_z_ = nullptr;
    int logits_rows_ = 0;
    int64_t ckpt_age_ = 0;
    int mtp_stage_ = 0;
    ChonkMtp mtp_;

    // NemoSand sidecar (null unless an active manifest was loaded)
    std::unique_ptr<NemosandConfig> nemosand_cfg_;
    std::unique_ptr<NemosandBridge> nemosand_bridge_;
    std::unique_ptr<NemosandHasher> nemosand_hasher_;
    std::unique_ptr<NemosandSidecar> nemosand_;
    bool nemosand_prepared_ = false;   // a window is staged, waiting for its hook
    int nemosand_prepared_T_ = 0;
    int nemosand_prepared_slot_ = -1;
    int nemosand_prepared_pos0_ = -1;
    int nemosand_dev_ = 0;             // the device the sidecar buffers live on

    void nemosand_clear_prepared();                 // drop the staged-window bookkeeping (history changed under it)
    int nemosand_layer_stage() const;               // index of the stage holding the manifest layer, or -1
    void prepare_nemosand_prefix(int slot, const std::vector<int32_t> & hist_prefix, const int32_t * tokens, int T,
                                 int pos0);
    void nemosand_stage_prepared(std::vector<NemosandContext> && ctxs, int T_tot, int rec_slot, int rec_pos0);
    void nemosand_finish_install();                 // shared tail of load() and the test seam
    void nemosand_hook(Stage & s, int T);           // flush_write -> apply -> (caller runs block)
    void nemosand_apply(Stage & s, int T);          // gather + KV projection + gate on s.S_cur

    void stage_res_to_mtp(int T);
    void feed_mtp_prefill_chunk(int slot, int buf, int n, int pos0);

    void ensure_ctx(int slot, int cells);
    void release_ctx(int slot, int cells);
    void evict_idle_for_stage(size_t si, int keep_slot, size_t need);
    void each_stage_ctx(size_t si, int slot, int cells, const std::function<void(void *, size_t)> & fn) const;
    void each_stage_state(size_t si, int slot, const std::function<void(float *, size_t)> & fn) const;
    size_t stage_park_bytes(size_t si, int cells) const;
    size_t spare_bytes() const;
    void trim_spares(size_t extra = 0);
    uint8_t * pinned_take(size_t bytes, size_t * cap);
    void pinned_give(uint8_t * p, size_t cap);
    void drop_parked(size_t idx);
    uint64_t park_slot(int slot, uint64_t keep_id, bool move_ckpts);
    void restore_parked(uint64_t id);
    void fork_parked(uint64_t id, int pos);
    void fork_slot(int src, int pos);
    void enqueue_stage(size_t si, int slot, int T, int pos0, int buf, bool with_head, bool commit_all, bool imgs,
                       bool graph_mode, bool dsa_active, bool feed_mtp = false, bool wait_prev = true,
                       bool push_next = true, bool copy_done = false, bool save_emb = false,
                       SlotState * gdp_override = nullptr);
    void enqueue_stage_batch(size_t si, const std::vector<WinSpan> & spans, int T_tot, int buf, bool with_head,
                             bool wait_prev, bool push_next);
    void run(const int32_t * tokens, int T, bool with_head, bool commit_all = true, bool feed_mtp = false);
    void block(Stage & s, SlotState & sl, int bi, int T, int pos0, int buf, bool commit_all, bool graph_mode,
               bool dsa_active, SlotState * gdp_override = nullptr);
    void block_batch(Stage & s, int bi, const std::vector<WinSpan> & spans, int T_tot);
    void flush_write(Stage & s, int T);
    void mm_q(Stage & s, const QMat & W, const ActQ8 & aq, int T, float * y, int64_t ldy, GemvSplit sp = {});
    void mm_f32(Stage & s, const QMat & W, const float * x, int64_t ldx, int T, float * y, int64_t ldy);
    void head(Stage & s, int T, int pos0, bool save_prefill_res = false);
    void moe_offload_decode_start(Stage & s, int lb, int T, bool fp16_only, cudaStream_t ms);
    void moe_offload_decode_finish(Stage & s, int lb, int T, bool fp16_only, float * out_u, cudaStream_t ms);
    void moe_offload_prefill(Stage & s, int lb, int T);
    void offload_finish_swaps();
    void offload_maybe_adapt();
};

}  // namespace bnk
