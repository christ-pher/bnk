// The Mistral 5 Nano engine (GGUF architecture "nemochonk", docs/NEMOCHONK.md): every weight resident in VRAM, the
// blocks split between the GPUs as a pipeline (stage 0: the embedding and the first blocks; the last stage: the rest
// and the head), the three residual streams handed from stage to stage. One conversation slot; the forward over a
// window of tokens (decode / verify, up to kChonkWin) captured as cross-GPU CUDA graphs, or a pipelined prompt chunk
// (tensor-core MXFP4 MoE, tensor-core DSA indexer & sparse MQA, two stages overlapped via double-buffered P2P).
//
// State: per GDP block the convolution's last three inputs and the delta-product state (fp32); per MQA block the
// K/V cache (fp16, one KV head of 256). Verify windows snapshot intermediate GDP states in VRAM so partial commits
// restore directly with zero replay.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "chonk/chonk_model.h"
#include "chonk/chonk_mtp.h"
#include "core/util.h"
#include "engine/engine.h"
#include "engine/engine_api.h"
#include "kernels/gemm.h"
#include "kernels/gemv.h"
#include "kernels/moe.h"
#include "vision/images.h"

namespace bnk {

constexpr int kChonkWin = 16;   // rows of a decode / verify window

class ChonkEngine : public EngineApi {
public:
    ~ChonkEngine();
    void load(const std::string & path, const EngineOptions & opt);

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
    int cpu_threads() const override { return 0; }
    int64_t graph_captures() const override { return graph_captures_; }
    size_t graph_bytes() const override { return 0; }

    int slots() const override { return 1; }
    int current_slot() const override { return 0; }
    void select(int slot) override {
        if (slot != 0) throw std::runtime_error("nemochonk: one conversation slot");
    }
    void reset() override;
    int pos() const override { return (int) history_.size(); }
    const std::vector<int32_t> & history() const override { return history_; }
    void checkpoint() override;
    int rollback(int max_pos) override;
    using EngineApi::select_conversation;
    void select_conversation(const std::vector<int32_t> &) override {}
    int reusable(const std::vector<int32_t> & prompt) const override;
    void set_busy(const std::vector<int> &) override {}
    int parked() const override { return 0; }
    size_t parked_bytes() const override { return 0; }
    void drop_parked_all() override {}
    void save_counts() override {}

    void prefill(const std::vector<int32_t> & tokens) override;
    void forward(const int32_t * tokens, int T, bool commit_all = true) override;
    void forward_batch(const std::vector<BatchWin> & wins) override;
    void forward_pipe(const std::vector<BatchWin> &, int, const std::vector<BatchWin> &, int) override {
        throw std::runtime_error("nemochonk: no pipelined lanes");
    }
    int row0_of(int) const override { return 0; }
    void commit(int c) override;
    const float * residual_dev() const override { return stages_.empty() ? nullptr : stages_.back()->res_out.p; }
    void set_mtp_pending(const float * R_row_dev, int cell) override;
    const float * mtp_pending_R() const override {
        return (mtp_.loaded() && mtp_pending_cell_ >= 0) ? mtp_pending_R_.p : nullptr;
    }
    int mtp_pending_cell() const override { return mtp_pending_cell_; }

    int argmax(int t) override;
    void argmax_all(int T, int32_t * out, int row0 = 0) override;
    std::vector<float> logits_host(int t) override;
    void logits_rows_host(int T, float * out, int row0 = 0) override;
    void topk_rows_host(int row0, int T, int K, int32_t * ids, float * vals, double * z = nullptr, float temp = 1.f) override;

    int64_t cache_swaps() const override { return 0; }
    int cache_slots(int) const override { return 0; }
    int cache_resident() const override { return 0; }
    size_t cache_bytes() const override { return 0; }
    size_t kv_bytes_mapped() const override { return kv_bytes_; }
    ImageStore * images() override { return images_ && images_->enabled() ? images_.get() : nullptr; }

    // tests: every prompt row's logits (device, [n][n_vocab]) for rows pos0.. as they are computed
    std::function<void(int pos0, int n, const float * logits)> logits_hook;
    // tests: the streams after every block of the last forward (host, [block][T][3][E]) when set before it
    bool dump_streams = false;
    std::vector<std::vector<float>> streams_dump;

private:
    struct Stage {
        int dev = 0;
        cudaStream_t st = nullptr;
        cudaStream_t sb = nullptr;                      // side stream: overlaps shared expert with routed MoE
        cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
        cudaEvent_t done[2] = {nullptr, nullptr};      // stage finished S_buf[buf]
        cudaEvent_t copied[2] = {nullptr, nullptr};    // next stage finished copying S_buf[buf] from previous stage
        cudaEvent_t chunk_done[2] = {nullptr, nullptr};// last stage finished chunk in slot buf
        ChonkWeights W;
        Gemm gemm;
        ActQ8 act, act_sc;
        DevBuf<int8_t> actq, act_scq;
        DevBuf<float> actd, act_scd;
        DevBuf<half> acth, act_sch;
        // per block of the stage: GDP conv [3][C] and state [H][K][V], plus verify-window snapshots (zero-replay commit);
        // MQA K / V caches [max_ctx][D] + indexer keys [max_ctx][idx_dim]
        std::vector<DevBuf<float>> conv, ssm, conv_win, ssm_hist;
        std::vector<DevBuf<half>> kc, vc, ikc;
        // device pointer arrays for single-launch commit across all GDP blocks of this stage
        DevBuf<const float *> d_conv_win_ptrs, d_ssm_hist_ptrs;
        DevBuf<float *> d_conv_ptrs, d_ssm_ptrs;
        int n_gdp = 0;
        // double-buffered streams for pipelined prefill (S_cur points to S_buf[buf])
        DevBuf<float> S_buf[2];
        float * S_cur = nullptr;
        // activations (chunk rows)
        DevBuf<float> h, sc, u, u2, x;
        DevBuf<half> xh_sc;   // prefill fp16 shortcut read [W][E]
        DevBuf<float> proj, cy, dbb, o, q, ao, attn_scratch;
        DevBuf<float> rlog, lat, hbuf;
        DevBuf<float> iq, iw, iscore, sp_scratch;   // DSA: indexer queries / head weights, scores
        DevBuf<int32_t> isel;
        DevBuf<int> icnt;
        DevBuf<int32_t> tok, mids, mplan, mperm, minv;
        DevBuf<float> mw, my, mqd;
        DevBuf<int8_t> mq;
        DevBuf<half> tc_xh, tc_hh, tc_dh;
        DevBuf<TcItem> tc_items_up, tc_items_dn;
        DevBuf<TcBlock> tc_blocks;
        int tc_max_blocks = 0;
        DevBuf<int> d_pos;
        DevBuf<float> logits;   // last stage: [kChonkWin][n_vocab]
        DevBuf<float> res_out;  // last stage: [kChonkWin][E] readout residual for MTP
        DevBuf<int32_t> argmax_dev, topk_ids;
        DevBuf<float> topk_vals;
        DevBuf<double> topk_z;
        // the write the next block's read applies (fused into it)
        const WideWr * pend_wr = nullptr;
        const float * pend_u = nullptr, * pend_u2 = nullptr;
        double gpu_ms = 0, prompt_ms = 0;
        int64_t forwards = 0, prompt_tokens = 0;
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
    int64_t graph_captures_ = 0;
    cudaGraphExec_t graphs_[kChonkWin + 1][2][2] = {};   // [T][dsa_active][commit_all]
    size_t kv_bytes_ = 0;
    std::vector<int32_t> history_;
    int32_t * h_tok_[2] = {nullptr, nullptr};   // double-buffered pinned tokens + pos0
    int logits_rows_ = 0;
    int pending_T_ = 0;
    // checkpoints: every GDP block's conv and state on the host (+ pending MTP residual)
    struct Ckpt { int pos = -1; std::vector<float> data; int mtp_cell = -1; std::vector<float> mtp_R; int64_t age = 0; };
    std::vector<Ckpt> ckpts_;
    int64_t ckpt_age_ = 0;
    ChonkMtp mtp_;
    DevBuf<float> mtp_pending_R_;
    int mtp_pending_cell_ = -1;

    void enqueue_stage(size_t si, int T, int pos0, int buf, bool with_head, bool commit_all, bool imgs, bool graph_mode,
                       bool dsa_active, bool feed_mtp = false);
    void run(const int32_t * tokens, int T, bool with_head, bool commit_all = true, bool feed_mtp = false);
    void block(Stage & s, int bi, int T, int pos0, bool commit_all, bool graph_mode, bool dsa_active);
    void flush_write(Stage & s, int T);
    void mm_q(Stage & s, const QMat & W, const ActQ8 & aq, int T, float * y, int64_t ldy, GemvSplit sp = {});
    void mm_f32(Stage & s, const QMat & W, const float * x, int64_t ldx, int T, float * y, int64_t ldy);
    void head(Stage & s, int T, int pos0, bool save_prefill_res = false);
};

}  // namespace bnk
