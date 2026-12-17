// The Mistral 5 Nano engine (GGUF architecture "nemochonk", docs/NEMOCHONK.md): every weight resident in VRAM, the
// blocks split between the GPUs as a pipeline (stage 0: the embedding and the first blocks; the last stage: the rest
// and the head), the three residual streams handed from stage to stage. One conversation slot; the forward over a
// window of tokens (decode / verify, up to kChonkWin) or a prompt chunk.
//
// State: per GDP block the convolution's last three inputs and the delta-product state (fp32); per MQA block the
// K/V cache (fp16, one KV head of 256). Verify windows that are not committed whole are replayed: the recurrent
// states are saved before the window and the accepted rows run again (commit).
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "chonk/chonk_model.h"
#include "core/util.h"
#include "engine/engine.h"
#include "engine/engine_api.h"
#include "kernels/gemm.h"
#include "kernels/gemv.h"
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
    int res_dim() const override { return kChonkStreams * cfg_.E; }
    Drafter * mtp() override { return nullptr; }
    int max_ctx() const override { return opt_.max_ctx; }
    int max_window() const override { return kChonkWin; }
    int cpu_threads() const override { return 0; }
    int64_t graph_captures() const override { return 0; }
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
    const float * residual_dev() const override { return nullptr; }
    void set_mtp_pending(const float *, int) override {}
    const float * mtp_pending_R() const override { return nullptr; }
    int mtp_pending_cell() const override { return -1; }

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
        cudaEvent_t done = nullptr;   // this stage's part of the forward (the streams handed on)
        ChonkWeights W;
        Gemm gemm;
        ActQ8 act;
        DevBuf<int8_t> actq;
        DevBuf<float> actd;
        DevBuf<int16_t> acts;
        DevBuf<half> acth;
        // per block of the stage: GDP conv [3][C] and state [H][K][V]; MQA K / V caches [max_ctx][D]
        std::vector<DevBuf<float>> conv, ssm, conv_save, ssm_save;
        std::vector<DevBuf<half>> kc, vc, ikc;   // + the indexer's keys [max_ctx][idx_dim]
        // activations (chunk rows)
        DevBuf<float> S, h, sc, g, u, u2, x;
        DevBuf<float> proj, cy, dbb, gg, beta, o, yn, q, ao, attn_scratch;
        DevBuf<float> rlog, lat, lat_out, lat_n, hbuf;
        DevBuf<float> iq, ik, iw, iscore, sp_scratch;   // DSA: indexer queries / keys / head weights, scores
        DevBuf<int32_t> isel;
        DevBuf<int> icnt;
        DevBuf<int32_t> tok, mids, mplan;
        DevBuf<float> mw, mh, my, mqd;
        DevBuf<int8_t> mq;
        DevBuf<int> d_pos;
        DevBuf<float> logits;   // last stage: [kChonkWin][n_vocab]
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
    int chunk_ = 512;
    std::unique_ptr<ImageStore> images_;   // the Pixtral-style encoder (opt.mmproj) on stage 0's GPU
    std::vector<int32_t> seq_;             // history + the window when it holds image cells
    bool has_head_ = true;   // false: a test load of the first blocks only (BNK_CHONK_BLOCKS)
    size_t kv_bytes_ = 0;
    std::vector<int32_t> history_;
    int32_t * h_tok_ = nullptr;   // pinned
    int logits_rows_ = 0;
    // a verify window not yet committed: its rows, and the recurrent states before it (Stage::*_save)
    int pending_T_ = 0;
    std::vector<int32_t> pending_tok_;
    // checkpoints: every GDP block's conv and state on the host
    struct Ckpt { int pos = -1; std::vector<float> data; int64_t age = 0; };
    std::vector<Ckpt> ckpts_;
    int64_t ckpt_age_ = 0;

    void run(const int32_t * tokens, int T, bool head);
    void block(Stage & s, int bi, int T, int pos0);
    void flush_write(Stage & s, int T);
    void mm(Stage & s, const QMat & W, const float * x, int64_t ldx, int T, float * y, int64_t ldy);
    void save_states(bool to_save);   // true: live -> save buffers; false: back
    void head(Stage & s, int T);
};

}  // namespace bnk
