// Mistral 5 Nano (NemoChonk) built-in depth-3 MTP drafter (mtp.* in the GGUF, docs/NEMOCHONK.md).
// Runs on the last pipeline stage's GPU: shares the main model's output head (or an optional Q4_K draft head /
// draft-vocab subset) and reads token_embd.weight directly from stage 0 over P2P (zero duplicate embedding VRAM).
// Single-stream MQA + DSA + Latent-Shortcut MoE block, captured as CUDA graphs (greedy & lossless stochastic)
// with side-stream overlap between the shared expert and routed MoE. Multi-slot with elastic KV caches.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk/chonk_model.h"
#include "core/gguf_model.h"
#include "core/util.h"
#include "core/vmem.h"
#include "engine/engine_api.h"
#include "engine/sampler.h"
#include "kernels/gemm.h"
#include "kernels/gemv.h"

namespace bnk {

class ChonkMtp : public Drafter {
public:
    static constexpr int kMaxWin = 16;
    static constexpr int kDraftK = 64;

    ~ChonkMtp();

    // Load mtp.* weights onto the current (last-stage) GPU. `tok_embd` may reside on stage 0's GPU if P2P is enabled.
    void load(const GgufModel & gguf, const ChonkConfig & cfg, const QMat & tok_embd, const QMat & main_head,
              int max_ctx, cudaStream_t main_st, bool verbose, const std::string & draft_vocab = "",
              bool p2p_embd = true, VramBudget * budget = nullptr, int slots = 1, int main_dev = -1);

    bool loaded() const { return loaded_; }
    int device() const { return dev_; }
    size_t vram_bytes() const { return vram_; }
    size_t kv_bytes_mapped() const;
    bool raw_mix_input() const { return !use_post_norm_; }

    // Multi-slot selection and elastic KV management (caller holds no device requirement; DeviceScope handled inside)
    void select(int slot);
    void ensure_ctx(int slot, int cells);
    void release_ctx(int slot, int cells);
    size_t kv_bytes_needed(int slot, int cells) const;
    void each_ctx_of(int slot, int cells, const std::function<void(void *, size_t)> & fn) const;

    // Synchronize any async !draft MTP work before touching shared state or resetting.
    void sync_async();
    void reset();

    // Fast batched prefill KV/IK feed on `st` using the stage's Gemm & scratch buffers (zero extra VRAM).
    // Feeds cell `pos0 - 1` if `prev_R` is non-null (pairing prev_R with h_tok[0]), then cells
    // `pos0 .. pos0 + n - 2` (pairing R_rows[r] with h_tok[r + 1]).
    struct PrefillScratch {
        int32_t * tok = nullptr;   // [max_n] device tokens
        float * emb = nullptr;     // [max_n][E]
        float * x = nullptr;       // [max_n][E]
        float * proj = nullptr;    // [max_n][2*D + ID]
    };
    void feed_prefill(const float * prev_R, const float * R_rows, const int32_t * h_tok, int n, int pos0,
                      Gemm & gemm, const PrefillScratch & sc, cudaStream_t st, const float * emb_dev = nullptr);

    // ---- Drafter interface
    int run(const float * R_rows, const int32_t * next_tokens, int n, int cell0, bool draft, float * prob) override;
    int step(int32_t tok, int cell, float * prob) override;
    void run_multi(const std::vector<RunItem> & items, int32_t * tok_out, float * prob_out) override;
    void step_multi(const std::vector<StepItem> & items, int32_t * tok_out, float * prob_out) override;

    void set_temperature(float t) override {
        SamplingParams sp;
        sp.temperature = t;
        set_sampling(sp);
    }
    void set_sampling(const SamplingParams & sp) override {
        if (!cur_) return;
        cur_->sp = sp;
        if (sp.seed) cur_->draft_sampler.seed(sp.seed ^ 0x9e3779b97f4a7c15ULL);
    }
    const std::vector<std::pair<int32_t, float>> * draft_dist(int slot, int i) const override {
        if (slot < 0 || slot >= (int) slots_.size()) return nullptr;
        const auto & d = slots_[slot]->dists;
        if (i < 0 || i >= (int) d.size() || d[i].empty()) return nullptr;
        return &d[i];
    }
    const std::vector<std::pair<int32_t, float>> * last_dist(int slot) const override {
        if (slot < 0 || slot >= (int) slots_.size()) return nullptr;
        const auto & d = slots_[slot]->dists;
        if (d.empty() || d.back().empty()) return nullptr;
        return &d.back();
    }

private:
    struct Slot {
        ElasticBuf kv_k, kv_v, kv_ik;
        DevBuf<float> R;   // [E] kept draft residual for step()
        SamplingParams sp;
        Sampler draft_sampler;
        std::vector<std::vector<std::pair<int32_t, float>>> dists;
        // graphs[n][mode][dsa] (mode: 0=!draft, 1=greedy draft, 2=stochastic draft)
        cudaGraphExec_t graphs[kMaxWin + 1][3][2] = {};
        cudaGraphExec_t step_graphs[2][2] = {};
    };

    bool loaded_ = false;
    int dev_ = 0;
    int main_dev_ = 0;
    int max_ctx_ = 0;
    int F_sh_ = 0;
    bool has_idx_ = false;
    bool greedy_draft_ = false;
    bool use_side_stream_ = true;
    bool swap_eh_ = false;
    bool use_post_norm_ = true;
    bool step_post_norm_ = true;
    size_t vram_ = 0;

    ChonkConfig cfg_;
    QMat tok_embd_;
    QMat main_head_;
    QMat dhead_;
    int32_t * dvocab_ = nullptr;
    int n_dvocab_ = 0;

    // MTP layer weights (all 27 tensors)
    const float * norm_e_ = nullptr;
    const float * norm_h_ = nullptr;
    QMat linear_;
    const float * attn_norm_ = nullptr;
    const float * sc_norm_ = nullptr;
    QMat qkv_ik_, wq_, kv_ik_;
    QMat attn_out_;
    QMat idx_wq_, idx_wts_;
    const float * idx_q_norm_ = nullptr, * idx_q_norm_b_ = nullptr;
    const float * idx_k_norm_ = nullptr, * idx_k_norm_b_ = nullptr;
    const float * ffn_norm_ = nullptr;
    QMat sh_up_, sh_down_;
    QMat router_;
    const float * exp_bias_ = nullptr;
    QMat lat_down_, lat_up_;
    const float * lat_norm_ = nullptr;
    QMat exp_up_, exp_down_;
    const float * head_norm_ = nullptr;
    std::vector<void *> allocs_;

    // Per-slot state
    std::vector<std::unique_ptr<Slot>> slots_;
    Slot * cur_ = nullptr;
    int cur_slot_ = 0;
    std::vector<int> multi_slots_;

    // Shared decode / draft scratch (sized for kMaxWin)
    DevBuf<float> Rin_, emb_, x_, h_, sc_, q_, proj_, ao_, u_, u2_, u_moe_;
    DevBuf<float> attn_scratch_, iq_, iw_, iscore_, sp_scratch_;
    DevBuf<int32_t> isel_, dsa_topk_scratch_;
    DevBuf<int> icnt_;
    DevBuf<float> rlog_, lat_, hbuf_;
    DevBuf<int32_t> mids_, mplan_;
    DevBuf<float> mw_, my_, mqd_;
    DevBuf<int8_t> mq_;
    DevBuf<float> logits_, prob_;
    DevBuf<int32_t> tok_dev_, pos_dev_, out_dev_, tk_ids_;
    DevBuf<float> tk_vals_;
    DevBuf<int8_t> actq_, act_scq_;
    DevBuf<float> actd_, act_scd_;
    DevBuf<int16_t> acts_, act_scs_;
    DevBuf<half> acth_, act_sch_;
    ActQ8 act_, act_sc_;

    // Streams, events & pinned host I/O
    cudaStream_t main_st_ = nullptr, st_ = nullptr, sb_ = nullptr;
    cudaEvent_t main_ev_ = nullptr, ev_fork_ = nullptr, ev_join_ = nullptr;
    bool async_pending_ = false;
    static constexpr int kIoTok = 4;
    static constexpr int kIoCell = 20;
    static constexpr int kIoSize = 24;
    int32_t * h_io_ = nullptr;
    float * h_prob_ = nullptr;
    int32_t * h_tk_ids_ = nullptr;
    float * h_tk_vals_ = nullptr;

    std::vector<float> temp_scales_;

    bool is_stochastic(const Slot & sl) const { return !greedy_draft_ && !sl.sp.greedy(); }
    void after_main();
    int forward(int n, int cell0, bool draft, bool from_R, float * prob);
    void enqueue(int n, bool draft, bool from_R, bool stoch, bool dsa_active);
    int32_t sample_from_topk(Slot & sl, int step_idx, const int32_t * ids, const float * vals,
                             std::vector<std::pair<int32_t, float>> & q, float * conf_out);
};

}  // namespace bnk
