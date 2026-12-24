// DFlash2 speculative drafter for Meta Muse-Glimmer (GGUF architecture "dflash": block_size=16, 5 layers,
// taps [1, 13, 25, 37, 49]). Loads Unsloth / llama.cpp "dflash" GGUFs directly without disk conversion,
// splits fc.weight into 5 tap blocks in-memory, converts BF16 selector codebooks to FP16 for native Volta loads,
// and reuses MuseEngine's already-split TP=2 LM head across GPU 0 and GPU 1 with zero head VRAM duplication.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/util.h"
#include "dense/dense_dflash_ops.h"
#include "engine/engine_api.h"
#include "kernels/gemv.h"
#include "muse/muse_model.h"

namespace bnk {

class MuseDFlash : public Drafter {
public:
    static constexpr int kTaps = 5, kBlock = 16, kRing = 4096;
    ~MuseDFlash();

    // Load llama.cpp "dflash" GGUF directly.
    // main0: GPU 0's MuseModel (provides tok_embd and head slice [0, V0)).
    // main1: GPU 1's MuseModel when TP=2 with P2P (provides head slice [V0, V) with zero duplication), or nullptr.
    void load(const std::string & path, const MuseModel & main0, const MuseModel * main1, int slots, cudaStream_t st,
              bool verbose, int peer_dev = -1);
    void bind(const float * acc, const float * res) { acc_ = acc; res_ = res; }
    bool loaded() const { return loaded_; }
    int window() const { return win_; }
    int block_size() const { return kBlock; }
    size_t vram_bytes() const;
    const std::vector<int> & taps() const { return taps_; }
    const QMat & fc(int i) const { return fc_[i]; }
    int tap_index(int il) const;

    void select(int slot) { cur_ = slot; }
    void restart(int pos) {
        if (fed_[cur_] - pos > kRing - win_) valid_lo_[cur_] = pos;
        else valid_lo_[cur_] = std::min(valid_lo_[cur_], pos);
        fed_[cur_] = std::min(fed_[cur_], pos);
    }
    // Feed context rows from a tap accumulator (pre-norm): positions pos0..pos0+n-1 of the current slot
    void feed(const float * acc_rows, int n, int pos0);
    // Batched cuBLAS prefill feed (reuses MuseEngine's Gemm workspace & scratch: 0 host syncs, reads wkv once)
    void feed_prefill(const float * acc_rows, int n, int pos0, class Gemm & gemm, float * kv_scratch,
                      size_t kv_scratch_floats);

    // ---- Drafter interface
    int run(const float * R_rows, const int32_t * next_tokens, int n, int cell0, bool draft, float * prob) override;
    int step(int32_t tok, int cell, float * prob) override;
    void run_multi(const std::vector<RunItem> & items, int32_t * tok_out, float * prob_out) override;
    void step_multi(const std::vector<StepItem> & items, int32_t * tok_out, float * prob_out) override;
    void set_temperature(float t) override { temp_ = t; }
    const std::vector<std::pair<int32_t, float>> * draft_dist(int slot, int i) const override {
        if (temp_ <= 0.f || slot < 0 || slot >= (int) dists_.size() || i < 0 || i >= (int) dists_[slot].size())
            return nullptr;
        return &dists_[slot][i];
    }

private:
    struct Uploader {
        GgufModel gguf;
        std::vector<void *> allocs;
        size_t vram_bytes = 0;
        ~Uploader();
        QMat upload(const std::string & name, bool bf16_to_q8 = false);
        QMat upload_rows(const std::string & name, int64_t r0, int64_t r1);
        QMat upload_cols(const std::string & name, int64_t c0, int64_t c1);
        QMat upload_stack(const std::string & a, const std::string & b);
        QMat upload_stack_rows(const std::string & a, const std::string & b, int64_t r0, int64_t r1);
        half * upload_codebook_f16(const std::string & name);
    };

    struct PeerLayer { QMat gu, down; };
    struct Layer {
        QMat in_norm, post_norm, wq, wk, wv, wkv, wo, q_norm, k_norm, gu, down;
        QMat aconv_proj, mconv_proj;
        float * aconv_base = nullptr, * mconv_base = nullptr;
    };

    void ffn(int l);
    void head();
    void draft_block(int anchor, int s);
    void enqueue_block();
    void ctx_rows(const float * acc_rows, int n, int pos0);

    bool loaded_ = false;
    int dev_ = 0, pdev_ = -1;
    int FF2_ = 0, V0_ = 0, Vp_ = 0;
    cudaStream_t st_ = nullptr, pst_ = nullptr;
    Uploader w_, pw_;
    const MuseModel * main0_ = nullptr;
    const MuseModel * main1_ = nullptr;   // borrowed GPU 1 LM head (no duplicate upload)

    std::vector<int> taps_;
    QMat fc_[kTaps], hidden_norm_, norm_, sel_proj_;
    half * sel_pre_ = nullptr, * sel_succ_ = nullptr;   // [vocab][rank] f16
    std::vector<Layer> layers_;
    std::vector<PeerLayer> players_;

    int E = 0, FF = 0, H = 0, HKV = 0, D = 0, win_ = 0, mask_ = 0, gsize_ = 0, rank_ = 0, topk_ = 0, nvocab_ = 0;
    float eps_ = 1e-5f, theta_ = 5e5f;
    float logit_scale_ = 1.f, softcap_ = 0.f;
    bool use_embd_norm_ = false;
    const float * acc_ = nullptr, * res_ = nullptr;

    // Per-slot K/V rings [layer][kRing][HKV][D] f16
    std::vector<DevBuf<half>> kc_, vc_;
    std::vector<int> fed_, valid_lo_;
    int cur_ = 0;

    // GPU 0 buffers
    DevBuf<float> x_, xn_, xc_, dyn_, q_, k_, v_, a_, g_, u_, attn_scratch_, logits_, hp_, cvals_, cn_;
    DevBuf<int32_t> cids_, out_;
    DevBuf<float> prob_, qout_;
    DevBuf<DFlashParams> par_;
    DevBuf<int> cpos_;
    DevBuf<int8_t> actq_;
    DevBuf<float> actd_;
    DevBuf<int16_t> acts_;
    DevBuf<half> acth_;
    ActQ8 act_;

    // GPU 1 (peer) buffers
    DevBuf<half> px16_, pxn16_, din16_;
    DevBuf<float> px_, pg_, pu_, pd_, pxn_, plogits_, pvals_, rvals_;
    DevBuf<int32_t> pids_, rids_;
    DevBuf<int8_t> pactq_;
    DevBuf<float> pactd_;
    DevBuf<int16_t> pacts_;
    DevBuf<half> pacth_;
    ActQ8 pact_;
    std::vector<cudaEvent_t> ev_to_, ev_back_;

    // Host mapped buffers
    DFlashParams * h_par_ = nullptr;
    int * h_cpos_ = nullptr;
    int32_t * h_out_ = nullptr, * h_tok_ = nullptr, * h_cand_ = nullptr;
    float * h_prob_ = nullptr, * h_q_ = nullptr;

    // Per-slot CUDA graphs
    std::vector<cudaGraphExec_t> graphs_;

    // Draft outputs & sampling state
    int32_t drafts_[kBlock] = {};
    float probs_[kBlock] = {};
    int ndrafts_ = 0, next_ = 0;
    float temp_ = 0.f;
    uint64_t rng_ = 0x517CC1B727220A95ull;
    std::vector<std::vector<std::vector<std::pair<int32_t, float>>>> dists_;
    std::vector<std::vector<int32_t>> multi_drafts_;
    std::vector<std::vector<float>> multi_probs_;
    std::vector<int> multi_next_, mmap_;
};

}  // namespace bnk
