// DSpark: DeepSeek-V4.1-Flash's own draft head as the DeepSeek engine's drafter (engine_api.h Drafter). docs/DSPARK.md.
//
// Three extra V4.1 blocks (mtp.0-2 of the checkpoint; llama.cpp's DFLASH GGUF layout from tools/dspark_gguf.py:
// stages blk.0-2, fc = main_proj, enc.output_norm = main_norm, output_norm, markov_w1/w2, conf_proj) draft a block of
// 5 tokens in one forward: the anchor (the target's last token) and 4 noise tokens, embedded with the target's token
// table, attend over a ring of the last 128 target positions' latents (kv_norm(wkv(main_norm(main_proj(h)))) where h
// is the mean over the hyper-connection copies of the target's residual at the attention input of layers 37-39) and
// over each other, run the stage's MoE (128 routed experts, top-3, the backbone's expert shape, plus the shared one),
// and go through the target's head; a rank-256 Markov head biases each position's logits by the token chosen before
// it, and a confidence head scores each position's acceptance. Routed experts live in RAM and run on the CPU expert
// pool (MXFP4 bit-exact); the dense weights on this GPU.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <cuda_fp16.h>

#include "core/util.h"
#include "cpu/expert_pool.h"
#include "deepseek/ds_model.h"
#include "deepseek/ds_ops.h"
#include "engine/engine_api.h"
#include "kernels/gemv.h"
#include "kernels/moe.h"

namespace bnk {

class DsSpark : public Drafter {
public:
    static constexpr int kMaxBlock = 8;
    ~DsSpark();
    // Loads the drafter GGUF for the target `m` (its config, token table and head; the stage holding the head and the
    // target layers). Dense weights to the current device; the routed experts into their own pinned host store, run
    // by `pool` (the engine's CPU expert pool). `slots`: conversation slots, each with its own rings.
    void load(const std::string & path, DsModel & m, CpuExpertPool & pool, int slots, int threads, cudaStream_t st, bool verbose);
    bool loaded() const { return loaded_; }
    int block() const { return block_; }                                  // drafts a forward (5)
    const std::vector<int> & target_layers() const { return targets_; }   // the backbone layers whose attention input it reads
    int n_targets() const { return (int) targets_.size(); }
    size_t vram_bytes() const { return vram_bytes_; }
    size_t host_bytes() const { return store_.total_bytes(); }
    void clear_graphs() {
        if (graphs_.empty() && feed_graphs_.empty()) return;
        DeviceScope ds(dev_);
        CUDA_CHECK(cudaStreamSynchronize(st_));
        for (auto & kv : graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
        graphs_.clear();
        for (auto & kv : feed_graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
        feed_graphs_.clear();
    }

    // the target's rows: `targets` [kMaxWindow][n_targets * E] on this device (the engine's capture of the window's
    // rows at the target layers' attention input, mean over the hc copies; row i of the window), `res` / `res_dim` the
    // engine's residual rows (run() finds its window rows by R_rows - res), `rope` the plain rotary table, `tok_embd`
    // the target's token table (host-mapped, portable: readable from this device)
    // `targets`: the engine's position-indexed capture ring [nslots][n_targets * E] on this device (the window rows at
    // the target layers' attention input, mean over the hc copies, at slot position % nslots); `rope` the plain rotary
    // table; `tok_embd` the target's token table (host-mapped, portable: readable from this device)
    void bind(const float * targets, int nslots, const float * rope, const QMat & tok_embd) {
        targets_dev_ = targets; nslots_ = nslots; rope_ = rope; tok_embd_ = tok_embd;
    }
    // the positions [p_from, p_to) are captured (a prompt's tail): their latents into the rings
    void feed_range(int p_from, int p_to);
    // Fold feed() directly into the target decode CUDA graph on the last stage (right after target layers capture
    // tgt_). Safe even for rejected draft tokens: rejected ring slots are overwritten before ever being read.
    void enqueue_feed_in_graph(cudaStream_t st, int slot, const int * pos0_dev, int n);
    void mark_prefed(int slot, int pos0, int n);
    bool dumping() const { return dumps_left_ > 0; }
    void select(int slot) { cur_ = slot; }
    // the ring is valid up to position `pos` (a new or rolled-back conversation in the current slot)
    void restart(int pos);
    // the current slot's rings (device pointer, bytes) and how far they are valid: a parked conversation keeps them
    template <typename F> void each_ring(F && f) {
        for (auto & r : slots_[cur_].ring) f((void *) r.p, r.n * sizeof(half));
    }
    void fed(int * lo, int * hi) const { *lo = slots_[cur_].fed_lo; *hi = slots_[cur_].fed_hi; }
    void set_fed(int lo, int hi) { slots_[cur_].fed_lo = lo; slots_[cur_].fed_hi = hi; blocks_[cur_] = Block{}; }

    // Drafter: run() feeds the n verified rows' latents into the rings at cells cell0.. and, with `draft`, drafts a
    // block after the last of them (returns draft 0); step() hands out drafts 1.. of the block (-1 when the block
    // is spent or the confidence says stop).
    int run(const float * R_rows, const int32_t * next_tokens, int n, int cell0, bool draft, float * prob) override;
    int step(int32_t tok, int cell, float * prob) override;
    int chain_step(int32_t tok, int cell, float * prob) override;
    bool is_block_drafter() const override { return true; }
    void run_multi(const std::vector<RunItem> & items, int32_t * tok_out, float * prob_out) override;
    void step_multi(const std::vector<StepItem> & items, int32_t * tok_out, float * prob_out) override;
    void set_temperature(float t) override {
        SamplingParams sp;
        sp.temperature = t;
        set_sampling(sp);
    }
    void set_sampling(const SamplingParams & sp) override {
        if (cur_ >= 0 && cur_ < (int) slots_.size()) slots_[cur_].sp = sp;
    }
    void set_temp_scales(const std::vector<float> & s) override {
        if (cur_ >= 0 && cur_ < (int) slots_.size()) slots_[cur_].temp_scales = s;
    }
    void reset_temp_scales() override {
        if (cur_ >= 0 && cur_ < (int) slots_.size()) slots_[cur_].temp_scales = temp_scales_;
    }
    void set_max_drafts(int m) override { max_draft_ = std::max(0, m); }
    const std::vector<std::pair<int32_t, float>> * draft_dist(int slot, int i) const override;
    const std::vector<std::pair<int32_t, float>> * last_dist(int slot) const override;
    // Feed actual target verify timings (T rows, wall ms) so DSpark adapts round_ms_ / row_ms_ dynamically to
    // the hardware and model quant (e.g. MXFP4 vs IQ2_XS, cold vs warm cache) unless pinned by env vars.
    void observe_verify(int T, double ms);
    // Optional online confidence calibration (BNK_DS_SPARK_CONF_AUTO=1) and cross-slot survival-probability
    // budgeting (DeepInfer MTPVarlen pattern) for multi-slot batches.
    void observe_accept(int slot, int drafted, int accepted) override;
    bool budget_batch_rows(const std::vector<int> & slots, const std::vector<int> & max_drafts, int total_rows,
                           std::vector<int> & out_rows) const override;

private:
    bool loaded_ = false;
    DsModel * main_ = nullptr;
    CpuExpertPool * pool_ = nullptr;
    GgufModel gguf_;
    DsConfig c_;                 // the drafter's hyper-parameters (the target's, with its own expert counts)
    std::vector<DsLayer> stages_;
    Model ev_;                   // the stages' routed experts as the expert store / CPU pool see them
    ExpertStore store_;
    QMat main_proj_, main_norm_, out_norm_, markov_w1_, markov_w2_, conf_proj_, main_kv_all_;
    void * main_kv_all_alloc_ = nullptr;
    std::vector<int> targets_;
    int block_ = 0;
    int max_draft_ = 0;
    int32_t noise_id_ = 0;
    // Per-position draft temperature scaling (BNK_DS_SPARK_TEMP_SCALE, comma-separated, 0 = greedy point-mass).
    // 100% lossless: the verifier receives the exact scaled proposal distribution q and runs rejection sampling.
    std::vector<float> temp_scales_;
    float temp_scale_for(int step_idx) const;
    // Per-position confidence-head temperature calibration (BNK_DS_SPARK_CONF_TEMP, scalar or comma-separated;
    // inv_temp = 1 / conf_temp scales the sigmoid logit in ds_spark_conf). Optional online calibration via
    // BNK_DS_SPARK_CONF_AUTO=1 adjusts conf_auto_scale_ gently toward observed acceptance rates.
    std::vector<float> conf_temps_;
    float conf_inv_temp_for(int step_idx) const;
    bool conf_auto_ = false;
    float conf_auto_scale_ = 1.f;
    double conf_pred_ema_ = 0.0, conf_obs_ema_ = 0.0;
    int conf_obs_n_ = 0;
    // the schedule (docs/DSPARK.md): draft i is kept while its survival probability s_i (the confidences' product) adds
    // tokens per millisecond above the round's running average: s_i >= row_ms * (1 + sum s_j) / (round_ms + draft_ms +
    // row_ms * (i - 1)). round_ms / row_ms: a plain round and a verify row (BNK_DS_SPARK_ROUND_MS / _ROW_MS, defaults
    // 40 / 10: the exchange's warm cache on this machine); draft_ms: this drafter's own time, measured. p_min_ (>= 0,
    // BNK_DS_SPARK_PMIN) is a floor on the product on top of that.
    float p_min_ = 0.f;
    float round_ms_ = 40.f, row_ms_ = 10.f, draft_ms_ = 12.f;
    int verify_obs_ = 0;         // observation count for unified base round_ms_ EMA
    size_t vram_bytes_ = 0;
    const float * targets_dev_ = nullptr;
    int nslots_ = 0;
    const float * rope_ = nullptr;
    QMat tok_embd_;
    cudaStream_t st_ = nullptr;
    cudaStream_t engine_st_ = nullptr;
    cudaEvent_t feed_ev_ = nullptr;
    int dev_ = 0;                 // the GPU holding the drafter (the stage with the head)
    std::vector<float> conf_w_;   // the confidence projection on the host [E + rank]

    // work buffers (T = block_ rows; the feed up to kMaxWindow rows)
    DevBuf<float> x_, res_blk_, mixed_, xn_, out_, pre_a_, pre_b_, attn_pre_, post_, comb_, mix_scratch_;
    DevBuf<float> qr_, qrn_, q_, kvr_, kvr_all_, attn_o_, oa_;
    DevBuf<float> rlogits_, rw_, sg_, su_, shared_out_, cpu_out_, moe_out_, ones_, logits_, bias_, w1_row_, main_x_, main_xn_;
    DevBuf<int32_t> rids_, ids_, pos_;
    // the Markov step on the GPU: a position's logits + bias, its top kDraftK (the draft is sampled from them)
    static constexpr int kDraftK = 64;
    DevBuf<float> mrow_, mk_vals_;
    DevBuf<int32_t> mk_ids_;
    std::vector<float> h_mk_vals_;
    std::vector<int32_t> h_mk_ids_;
    DevBuf<int8_t> actq_, actq2_;
    DevBuf<half> acth_, acth2_;
    DevBuf<float> actd_, actd2_;
    DevBuf<int16_t> acts_, acts2_;
    ActQ8 act_, act2_;
    std::vector<ExpertTask> tasks_;
    float * h_xp_ = nullptr, * h_outp_ = nullptr, * h_rwp_ = nullptr;   // pinned DMA buffers
    int32_t * h_ridsp_ = nullptr;
    std::vector<float> h_logits_, h_bias_, h_mixed_, h_w1_;
    std::vector<int32_t> h_ids_;
    void stage_forward(int il, int T);      // legacy non-graphed stage
    // CUDA-graphed mailbox execution (all 3 stages + head + optional greedy 5-step Markov chain in 1 graph!)
    bool use_graph_ = true;
    std::vector<DevBuf<int32_t>> vslot_of_dev_;   // [stage][n_expert] device mirror of vslot_of_
    int32_t * h_vslot_of_ = nullptr;              // pinned [stage * n_expert] for async 4-byte slot updates
    std::vector<MoeLayerDesc> vdesc_;             // [stage] MoE descriptors for moe_route_plan_ds / moe_hits
    DevBuf<uint32_t> vcounts_;                    // [stage * n_expert] device routing counts
    uint32_t * h_vcounts_ = nullptr;              // pinned readback of vcounts_
    std::vector<uint32_t> last_vcounts_;
    MoeScratch moes_;
    DevBuf<uint8_t> hits_buf_;
    DevBuf<float> gu_buf_, hd_buf_, part_buf_;
    DevBuf<int8_t> hq_buf_;
    uint8_t * mail_ = nullptr;
    size_t mail_stride_ = 0;
    MoeMsg * msg(int il) const { return (MoeMsg *) (mail_ + (size_t) il * mail_stride_); }
    uint32_t spark_seq_ = 0;
    uint32_t * h_spark_seq_ = nullptr;
    DevBuf<uint32_t> d_spark_seq_;
    int32_t * h_pos_ = nullptr, * h_fed_lo_ = nullptr, * h_ids_p_ = nullptr, * h_prev_p_ = nullptr;
    int32_t * h_feed_pos_ = nullptr;   // 128-entry pinned ring for feed() so draft_block() never races on h_pos_
    int feed_pos_idx_ = 0;
    DevBuf<int32_t> d_fed_lo_;
    DevBuf<float> mk_part_val_, d_mk_confs_, d_mk_all_vals_, d_mk_all_probs_, d_mk_u_, d_mk_inv_temp_, feed_in_;
    DevBuf<int32_t> mk_part_idx_, d_mk_toks_, d_mk_all_ids_, d_mk_all_cnts_;
    DevBuf<DsSparkSampleCfg> d_mk_cfg_;
    int32_t * h_mk_toks_p_ = nullptr, * h_mk_ids_p_ = nullptr, * h_mk_all_ids_p_ = nullptr, * h_mk_all_cnts_p_ = nullptr;
    float * h_mk_confs_p_ = nullptr, * h_mk_vals_p_ = nullptr, * h_mk_all_probs_p_ = nullptr;
    float * h_mk_u_p_ = nullptr, * h_mk_inv_temp_p_ = nullptr;
    DsSparkSampleCfg * h_mk_cfg_p_ = nullptr;
    std::map<std::tuple<int, int, int>, cudaGraphExec_t> graphs_;   // (slot, T, markov_mode: 1=greedy, 2=stochastic)
    std::map<std::pair<int, int>, cudaGraphExec_t> feed_graphs_;    // (slot, n)
    bool stage_forward_graphed(int il, int T, bool attn_pre_done = false);
    void enqueue_graph_block(int T, int markov_mode);
    void service_mailboxes(uint32_t seq, int T);
    void sync_vcounts();
    // BNK_DS_SPARK_DUMP=prefix: the first dumps_left_ draft calls' inputs and intermediates to prefix.N.* (the NumPy
    // reference tools/dspark_ref.py checks them against the checkpoint's math)
    int dumps_left_ = 0, dump_n_ = 0;
    std::string dump_prefix_;
    void dump(const char * what, const void * dev, size_t bytes);
    void dump_host(const char * what, const void * host, size_t bytes);
    float * pre_ = nullptr, * pre_next_ = nullptr;

    // per conversation slot: each stage's ring of the target positions' latents, how far it is valid, and its sampling
    struct Slot {
        std::vector<DevBuf<half>> ring;   // [stage][kDsRing][D]
        int fed_lo = 0, fed_hi = 0;       // the ring holds positions [fed_lo, fed_hi) (contiguous; a gap restarts it)
        int prefed_pos0 = -1, prefed_T = 0; // range already fed inside the target decode CUDA graph
        SamplingParams sp;
        std::vector<float> temp_scales;
        Sampler draft_sampler;
    };
    std::vector<Slot> slots_;
    int cur_ = 0;
    std::vector<int> item_slot_;   // run_multi / step_multi: each item's slot (the next call's prev indices)

    // the hot routed experts resident on this GPU (BNK_DS_SPARK_VRAM=k0,k1,k2: slots per stage, default 32, 0 = every
    // expert on the CPU pool). The routing is skewed (a stage's top 32 take 79-99% of its picks), so a few slots move most of
    // the block's expert work off the CPU; slots follow the routing counts, one copy in flight on its own stream.
    std::vector<int> vk_;                       // [stage] slots
    std::vector<DevBuf<uint8_t>> vslab_;        // [stage] slots x the stage's blob
    std::vector<std::vector<int>> vslot_of_;    // [stage][expert] -> a ready slot, -1
    std::vector<std::vector<int>> vexp_in_;     // [stage][slot] -> its expert, -1 (empty or being filled)
    std::vector<std::vector<double>> vhits_;    // [stage][expert] decayed routing counts
    cudaStream_t vcp_st_ = nullptr;
    cudaEvent_t vcp_ev_ = nullptr, vdone_ev_ = nullptr;
    struct PendingCopy { int stage, slot, exp; };
    std::vector<PendingCopy> vpend_;
    long vblocks_ = 0;
    size_t vram_experts_bytes_ = 0;
    DevBuf<float> vgu_, vdn_, vout_, vw_;
    std::vector<float> h_vw_;
    std::vector<int> vlist_;                    // the stage's resident experts this block uses
    std::vector<ExpertTask> cpu_tasks_;
    void vram_init(bool verbose);
    void vram_step();                           // after a block: finish / start the next slot copy

    // the block drafted last (per slot): tokens, their distributions, confidences
    struct Block {
        std::vector<int32_t> toks;
        std::vector<float> conf;
        std::vector<std::vector<std::pair<int32_t, float>>> dist;
        int next = 0;
    };
    std::vector<Block> blocks_;
    std::vector<Block> spec_blocks_;
    bool last_from_spec_ = false;
    bool la_chain_ = true;

    QMat upload(const std::string & name, bool required = true);
    void feed(int pos0, int n, bool graphed = false);   // the capture ring's rows at positions pos0..pos0+n-1 into the stages' rings
    void draft_block(int32_t anchor, int pos, Block * out_blk = nullptr, int force_T = 0);  // the block after the anchor at position pos
};

}  // namespace bnk
