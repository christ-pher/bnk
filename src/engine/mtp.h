// The model's multi-token-prediction layer, used as the speculative drafter.
//
// Cell i pairs the main model's final multi-stream residual R_i with the token at position i+1 (rope position
// i) and predicts the token at i+2; its own output residual feeds the next draft step (vLLM qwen4_exp MTP):
//   e = fc_embedding(rms(embed(tok)) * (1+w))      h = fc_hidden per stream(rms_10240(R) * (1+w))
//   R = h + e -> attention HC -> attention (own K/V) -> MLP HC -> MoE (512 experts, top-k, shared) -> write
//   -> final mixer -> the main model's head
// Drafts only steer speculation: the verify window decides every emitted token.
#pragma once

#include <map>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "core/model.h"
#include "engine/engine_api.h"
#include "engine/sampler.h"
#include "core/util.h"
#include "core/vmem.h"
#include "kernels/gemm.h"
#include "kernels/gemv.h"
#include "kernels/moe.h"
#include "kernels/qsa.h"

namespace bnk {

class MtpLayer : public Drafter {
public:
    ~MtpLayer();
    // Loads the MTP GGUF (tools/build_mtp.py: the checkpoint's mtp.* tensors) for the given main model.
    void load(const std::string & path, const Model & main, int max_ctx, cudaStream_t st, bool verbose,
              const std::string & draft_vocab = "", VramBudget * budget = nullptr, int slots = 1);
    // conversation slots: the drafter's own K/V per slot (load() makes `slots` of them); select() picks the one
    // run / step / ensure_ctx work on
    void select(int slot) { cur_ = &slots_.at(slot); }
    // K/V cells [0, cells) backed by VRAM (the address space covers the whole context)
    void ensure_ctx(int cells);
    void release_ctx(int cells);
    size_t ctx_bytes_needed(int cells) const;
    // f(device ptr, bytes) over the buffers holding cells [0, cells) (for parking a conversation)
    template <typename F> void each_ctx(int cells, F && f) { each_ctx_of((int) (cur_ - slots_.data()), cells, f); }
    // the same over another slot's buffers (forking a conversation's prefix between slots)
    template <typename F> void each_ctx_of(int slot, int cells, F && f) {
        sync_async();
        Slot & s = slots_.at(slot);
        f((void *) s.kc.p, (size_t) cells * kv_cell_bytes_);
        f((void *) s.vc.p, (size_t) cells * kv_cell_bytes_);
        if (sparse_) {
            f((void *) s.kraw.p, (size_t) cells * qsh_.id * sizeof(half));
            f((void *) s.pooled.p, (size_t) (cells / qsh_.ratio + 1) * qsh_.id * sizeof(float));
        }
    }
    bool loaded() const { return loaded_; }
    size_t vram_bytes() const { return vram_; }

    // K/V for cells cell0..cell0+n-1 from main-model residual rows R (device, [n][hc*E]) and the tokens that
    // follow them; with `draft`, the full layer on the last row: returns its greedy draft (prob in *prob)
    // and keeps its residual for step(). Returns -1 when !draft.
    int run(const float * R_rows, const int32_t * next_tokens, int n, int cell0, bool draft, float * prob);
    // Batched prompt-time K/V + QSA indexer population via cuBLAS HGEMM (reuses Engine's prompt scratch buffers,
    // zero extra VRAM, 1 sync per chunk instead of 512x 8-row GEMV syncs).
    struct PromptScratch {
        int32_t * tok = nullptr;
        float * emb = nullptr, * en = nullptr, * e2 = nullptr;
        float * hn = nullptr, * R = nullptr, * gpre = nullptr, * lo = nullptr, * mixed = nullptr;
        float * k = nullptr, * v = nullptr, * ik = nullptr;
        int max_rows = 0;
    };
    void feed_prompt(const float * R_rows, const int32_t * next_tokens, int n, int cell0, Gemm & gemm,
                     const PromptScratch & s, cudaStream_t st);
    // One more draft from the last residual, pairing it with `tok` at `cell`.
    int step(int32_t tok, int cell, float * prob);

    // Batched drafting: several conversations' drafter passes in one forward (their slots' K/V each; the draft
    // rows share the rest of the layer, the MoE and the head). run_multi is run() for every item; step_multi is
    // step() for the items given by index into the last run_multi/step_multi (which chains their residuals).
    void run_multi(const std::vector<RunItem> & items, int32_t * tok_out, float * prob_out);
    void step_multi(const std::vector<StepItem> & items, int32_t * tok_out, float * prob_out);

    void set_temperature(float t) override {
        if (cur_) cur_->sp.temperature = t;
    }
    void set_sampling(const SamplingParams & sp) override {
        if (!cur_) return;
        cur_->sp = sp;
        if (sp.seed) cur_->draft_sampler.seed(sp.seed ^ 0x9e3779b97f4a7c15ULL);
    }
    const std::vector<std::pair<int32_t, float>> * draft_dist(int slot, int i) const override {
        if (slot < 0 || slot >= (int) slots_.size()) return nullptr;
        const auto & d = slots_[slot].dists;
        if (i < 0 || i >= (int) d.size() || d[i].empty()) return nullptr;
        return &d[i];
    }
    const std::vector<std::pair<int32_t, float>> * last_dist(int slot) const override {
        if (slot < 0 || slot >= (int) slots_.size()) return nullptr;
        const auto & d = slots_[slot].dists;
        if (d.empty() || d.back().empty()) return nullptr;
        return &d.back();
    }

private:
    static constexpr int kDraftK = 64;
    struct Slot;
    bool slot_stochastic(const Slot & sl) const { return !sl.sp.greedy() && !greedy_draft_; }
    float temp_scale_for(int step_idx) const;
    int32_t sample_from_topk(Slot & sl, int step_idx, const int32_t * ids, const float * vals,
                             std::vector<std::pair<int32_t, float>> & q, float * conf_out);
    int forward(int n, int cell0, bool draft, bool from_R, float * prob);
    // batched drafting
    struct MItem { int slot, n, cell0; };
    void forward_multi(const std::vector<MItem> & items, bool is_step, int32_t * tok_out, float * prob_out);
    void enqueue_multi(const std::vector<MItem> & items, bool stoch);
    void ensure_multi();
    std::vector<int> multi_slots_;   // the slot of each item of the last batched call (for step_multi)
    struct MGraph { cudaGraphExec_t exec = nullptr; uint64_t used = 0; };
    std::map<std::vector<int>, MGraph> mgraphs_;
    uint64_t mgraph_age_ = 0;
    DevBuf<float> Dres_, dmix_, dinj_, dinj2_, dattn_, dbo_, drlog_, drw_, dsg_, dsu_, dsh_, dsgate_, dshared_, dy_,
        dsample_, dlogits_, dprob_, diq_, dtk_vals_;
    DevBuf<int32_t> dids_, dout_, mpos_, dtk_ids_;
    int32_t * h_multi_ = nullptr;   // pinned: [0, 8) tokens in, [8, 24) cells (first, last) per item, [24, 32) out
    float * h_mprob_ = nullptr;     // pinned: [8] draft probabilities
    int32_t * h_mtk_ids_ = nullptr; // pinned: [W * kDraftK]
    float * h_mtk_vals_ = nullptr;  // pinned: [W * kDraftK]
    void enqueue(int n, bool draft, bool from_R, bool stoch);
    void hc_pre(const HcWeights & w, float * res, int T, bool inject, float * mixed, float * inj,
                const float * comb_out = nullptr, const float * comb_inj = nullptr);

    bool loaded_ = false;
    bool greedy_draft_ = false;
    bool use_side_stream_ = true;
    bool async_pending_ = false;
    void sync_async();
    std::vector<float> temp_scales_;
    int dev_ = 0;
    const Model * main_ = nullptr;
    cudaStream_t st_ = nullptr;        // the drafter's own stream (lookahead: its steps overlap the main model's forward)
    cudaStream_t sb_ = nullptr;        // side stream inside the drafter graph (overlaps independent branches)
    cudaStream_t main_st_ = nullptr;   // the stage's stream, whose residual rows it reads
    cudaEvent_t main_ev_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    void after_main();                 // st_ waits for everything queued on main_st_ so far
    size_t vram_ = 0;
    std::vector<void *> allocs_;
    int max_ctx_ = 0;

    QMat fc_emb_, fc_hid_, wq_, wk_, wv_, wkv_, wo_, router_, sh_gate_, sh_up_, sh_gu_, sh_down_, sh_gate_inp_;
    HcWeights hc_attn_, hc_mlp_, hc_mix_;
    float * w_emb_ = nullptr, * w_hid_ = nullptr, * q_norm_ = nullptr, * k_norm_ = nullptr;
    MoeLayerDesc moe_{};
    int32_t * slot_id_ = nullptr;

    // buffers ([kMaxWindow] rows unless noted)
    DevBuf<float> Rin_, emb_, en_, e2_, hn_, h2_, R_, xn_, lo_, gpre_, mixed_, inj_, inj2_;
    DevBuf<float> qfull_, k_, v_, q_, attn_o_, attn_scratch_, bo_, rlog_, rw_, sg_, su_, sh_, sgate_, shared_, y_;
    DevBuf<float> sample_, logits_, prob_, tk_vals_;
    DevBuf<int32_t> ids_, tok_dev_, pos_dev_, out_dev_, tk_ids_;
    DevBuf<int8_t> actq_, actq_b_, mixq_;
    DevBuf<float> actd_, actd_b_, mixd_;
    DevBuf<int16_t> acts_, acts_b_, mixs_;
    DevBuf<half> acth_, acth_b_, mixh_;
    ActQ8 act_, act_b_, mixact_;
    struct Slot {
        ElasticBuf kv_k, kv_v, kv_raw, kv_pool;
        DevBuf<half> kc, vc, kraw;
        DevBuf<float> pooled;
        cudaGraphExec_t graphs[kMaxWindow + 1][3] = {};
        cudaGraphExec_t step_graphs[2] = {};
        SamplingParams sp;
        Sampler draft_sampler;
        std::vector<std::vector<std::pair<int32_t, float>>> dists;
    };
    std::vector<Slot> slots_;
    Slot * cur_ = nullptr;
    // sparse attention (the layer's own indexer, as the main model's full-attention layers)
    bool sparse_ = false;
    QsaShape qsh_{};
    int max_blocks_ = 0;
    QMat idx_q_, idx_k_, idx_qk_;
    float * idx_q_norm_ = nullptr, * idx_k_norm_ = nullptr;
    DevBuf<float> ik_, iq_, scores_;
    DevBuf<int32_t> sel_, nsel_;
    size_t kv_cell_bytes_ = 0;
    MoeScratch moes_;
    DevBuf<uint8_t> hits_buf_;
    DevBuf<float> gu_buf_, hd_buf_, part_buf_;
    DevBuf<int8_t> hq_buf_;
    DevBuf<uint32_t> seq_dev_;
    MoeMsg * msg_ = nullptr;
    int32_t * h_io_ = nullptr;  // pinned: [0] token out, [8..15] tokens in, [16..17] cells
    float * h_prob_ = nullptr;
    int32_t * h_tk_ids_ = nullptr;
    float * h_tk_vals_ = nullptr;
    // draft head over a token subset (rows of the main head), and the ids its rows stand for
    QMat dhead_;
    int32_t * dvocab_ = nullptr;
    int n_dvocab_ = 0;
};

}  // namespace bnk
