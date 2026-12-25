// Meta Muse-Glimmer engine (GGUF architecture "muse-glimmer": Muse-Glimmer-1.5-30B and 1.0).
// Implements EngineApi with:
//   - Single-GPU (tp_n = 1) and dual-GPU tensor parallelism (tp_n = 2, P2P or pinned host fallback)
//   - Split LM head across TP ranks (halves head VRAM on GPU 0 and head decode latency)
//   - 3:1 hybrid KV cache: compact fixed ring buffers for SWA layers + elastic VRAM (ElasticBuf) for global layers
//   - FP16 (default) and 8-bit Q8 (--kv8) KV cache formats
//   - Multi-slot batched decode (forward_batch), speculative verify windows up to 16 tokens, zero-cost commit()
//   - Multi-GPU CUDA graph capture for decode, cuBLAS FP16 tensor-core GEMMs + D=128 FlashAttention for prefill
//   - Exact multi-turn checkpoints & rollback (saving/restoring SWA ring windows across wrap-around)
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/util.h"
#include "core/vmem.h"
#include "engine/engine.h"
#include "engine/engine_api.h"
#include "kernels/bnkv.h"
#include "kernels/gemm.h"
#include "kernels/gemv.h"
#include "muse/muse_dflash.h"
#include "muse/muse_model.h"
#include "vision/images.h"

namespace bnk {

class MuseEngine : public EngineApi {
public:
    ~MuseEngine();
    void load(const std::string & path, const EngineOptions & opt);

    // ---- EngineApi
    std::vector<int> devices() const override;
    int device() const override { return dev_; }
    int last_device() const override { return dev_; }
    int stages() const override { return 1; }
    StageInfo stage_info(int i) const override;
    std::string model_name() const override { return model_.gguf.get_str("general.name", "Muse-Glimmer"); }
    const Config & cfg() const override { return model_.base; }
    int res_dim() const override { return model_.cfg.n_embd; }
    Drafter * mtp() override { return dflash_ && dflash_->loaded() ? dflash_.get() : nullptr; }
    int max_ctx() const override { return opt_.max_ctx; }
    int max_window() const override { return kMaxWindowDense; }
    int snap_every() const override {
        static const int n = getenv("BNK_SNAP_EVERY") ? atoi(getenv("BNK_SNAP_EVERY")) : 8192;
        return n;
    }
    int cpu_threads() const override { return 0; }
    int64_t graph_captures() const override { return graph_captures_; }
    size_t graph_bytes() const override { return graph_bytes_; }

    int slots() const override { return (int) seqs_.size(); }
    int current_slot() const override;
    void select(int slot) override;
    void reset() override;
    int pos() const override { return (int) cur_->history.size(); }
    const std::vector<int32_t> & history() const override { return cur_->history; }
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
        throw std::runtime_error("muse: pipelined lanes are not used in tensor-parallel mode");
    }
    int row0_of(int slot) const override { return seqs_.at(slot)->last_r0; }
    void commit(int c) override;
    const float * residual_dev() const override { return res_.p; }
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
    size_t kv_bytes_mapped() const override;
    ImageStore * images() override { return images_ && images_->enabled() ? images_.get() : nullptr; }

    static constexpr int kMaxSlots = 8;

private:
    int dev_ = 0;
    int tp_n_ = 1, tp_rank_ = 0;
    bool tp() const { return tp_n_ > 1; }
    MuseEngine * head_ = this;
    MuseEngine * peer_ = nullptr;
    std::unique_ptr<MuseEngine> rank1_;

    // Tensor-parallel communication (P2P device inbox or pinned host bounce)
    bool tp_p2p_ = false;
    bool tp_f16_ = true;
    float * tp_h_[2][2] = {};      // decode partials [W][E] (pinned host)
    half * tp_pfh_[2][2] = {};     // prefill partials [pf_max][E] (pinned host)
    float * head_h_ = nullptr;     // rank 1 logits bounce [W][vocab_n] when !tp_p2p_
    DevBuf<float> tp_d_[2][2];     // decode P2P inbox [W][E] (f32 fallback)
    DevBuf<half> tp_d16_[2][2];    // decode P2P inbox [W][E] (f16 fast path)
    DevBuf<half> tp_mine_d16_;     // decode local f16 staging [W][E]
    DevBuf<half> tp_pfd_[2][2];    // prefill P2P local fp16 output [pf_max][E]
    DevBuf<half> tp_peer16_d_[2][2]; // prefill P2P posted-write inbox [pf_max][E]
    DevBuf<float> tp_tmp_;         // decode host->device receive scratch [W][E]
    DevBuf<half> tp_mine16_, tp_peer16_;   // prefill host-bounce fp16 staging [pf_max][E]
    std::vector<cudaEvent_t> tp_ev_[2], tp_pfev_[2];
    cudaEvent_t tp_slice_ev_[2][2][4] = {};
    cudaEvent_t tp_fork_ = nullptr, tp_join_ = nullptr, tp_head_ev_ = nullptr;

    static void tp_enable_p2p(MuseEngine * a, MuseEngine * b, bool verbose);
    void tp_send(const float * buf, int rows, int point, int il);
    void tp_wait_peer(int rows, int point, int il, const float *& peer_f32, const half *& peer_f16);
    void pf_gemm_tp_send(const QMat & W, const half * X, int K, int N, int point, int il, float * f32_dst);
    void tp_pf_wait_peer(int rows, int point, int il, const half *& a16, const half *& b16);

    void load_rank(const std::string & path, const EngineOptions & opt, int dev, int tp_n, int tp_rank,
                   const QMat * shared_embd);

    MuseModel model_;
    EngineOptions opt_;
    VramBudget budget_;
    cudaStream_t st_ = nullptr;
    cudaStream_t st_side_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    cudaEvent_t ev_t0_ = nullptr, ev_t1_ = nullptr;
    bool side_ = true;
    double gpu_ms_ = 0, pf_ms_ = 0;
    int64_t gpu_forwards_ = 0, pf_tokens_ = 0;

    // Decode & prefill layer phases
    void fwd_in(int T);
    void layer_attn(int il, int T);
    void layer_ffn(int il, int T);
    void layer_post_attn(int il, int T, const float * peer_f32, const half * peer_f16);
    void layer_post_ffn(int il, int T, const float * peer_f32, const half * peer_f16);
    void head_local(int T);
    void head_gather_peer(int T);
    void enqueue_forward(int T);
    void tp_enqueue_forward(int T);

    // Prefill
    Gemm gemm_;
    int pf_max_ = 0;
    int ring_ = 0;
    void prefill_alloc(int N);
    void pf_in(const int32_t * tokens, int N);
    void pf_layer_attn(int il, int N);
    void pf_layer_post_attn(int il, int N, const half * a16, const half * b16);
    void pf_layer_ffn(int il, int N);
    void pf_layer_post_ffn(int il, int N, const half * a16, const half * b16, bool want_tap);
    void pf_out(int N);
    void prefill_chunk(const int32_t * tokens, int N, bool want_tap, bool need_head);

    // Conversation slots & checkpoints
    struct Checkpoint {
        int pos = -1;
        uint64_t age = 0;
        // SWA ring snapshot: for each SWA layer, [2 (K,V)][keep][Hkv_local * kv_row_halves(D)] halves in host RAM
        int keep = 0;
        std::vector<half> swa_kv;
    };
    uint64_t ckpt_age_ = 0;
    static constexpr int kMaxCheckpoints = 8;
    static constexpr int kCtxStep = 8192, kCtxBaseline = 16384;

    struct Seq {
        std::vector<int32_t> history;
        std::vector<Checkpoint> ckpts;
        int pending_T = 0;
        // Per-layer KV caches: SWA layers use fixed DevBuf ring, global layers use ElasticBuf
        std::vector<DevBuf<half>> swa_k, swa_v;
        std::vector<ElasticBuf> full_k, full_v;
        // bnkv global-layer state (active when kv_bnkv())
        std::vector<ElasticBuf> full_k_qh, full_v_qh;
        std::vector<ElasticBuf> full_k_sc, full_v_sc;
        std::vector<DevBuf<float>> bnkv_mu_k, bnkv_mu_v;
        std::vector<DevBuf<half>> bnkv_cache_k, bnkv_cache_v;
        std::vector<DevBuf<int32_t>> bnkv_cache_tag;
        std::vector<DevBuf<uint32_t>> bnkv_cache_stamp;
        std::vector<half *> bnkv_host_k, bnkv_host_v;
        std::vector<BnkvLayerBuf> bnkv;
        int ctx_mapped = 0;
        int last_r0 = 0;
        bool used = false;
        ~Seq() {
            for (half * p : bnkv_host_k) if (p) cudaFreeHost(p);
            for (half * p : bnkv_host_v) if (p) cudaFreeHost(p);
        }
    };
    std::vector<std::unique_ptr<Seq>> seqs_;
    Seq * cur_ = nullptr;
    struct Win { Seq * q; int r0, T, pos0; bool commit; };
    std::vector<Win> wins_;

    half * kc_ptr(Seq * q, int il) const { return model_.layers[il].swa ? q->swa_k[il].p : q->full_k[il].as<half>(); }
    half * vc_ptr(Seq * q, int il) const { return model_.layers[il].swa ? q->swa_v[il].p : q->full_v[il].as<half>(); }

    void alloc_seq(Seq & q);
    void reset_here();
    void select_here(int slot);
    void checkpoint_here();
    int rollback_here(int max_pos);
    void commit_here(int c);
    void ensure_ctx(int cells);
    void ensure_ctx_here(int cells);
    void map_ctx(int cells);
    void fwd_prepare(const std::vector<BatchWin> & batch);

    // CUDA graphs (rank 0 owns multi-GPU graphs)
    struct FwdGraph { cudaGraphExec_t exec = nullptr; uint64_t used = 0; size_t bytes = 0; };
    std::map<std::vector<int>, FwdGraph> fwd_graphs_;
    uint64_t fwd_graph_age_ = 0;
    int64_t graph_captures_ = 0;
    size_t graph_bytes_ = 0;
    static constexpr int kMaxFwdGraphs = 32;
    static constexpr size_t kGraphBytesEst = 24ull << 20;
    bool fwd_graph_ = true;
    cudaGraphExec_t fwd_exec_ = nullptr;

    // Pinned host / device window parameters
    WinParams * h_par_ = nullptr;
    WinParams * d_par_ = nullptr;
    int32_t * h_tok_ = nullptr;
    uint32_t seq_ = 0;

    // Decode activations (up to kMaxWindowDense rows)
    DevBuf<float> res_, xn_, out_, ffn_out_;
    DevBuf<float> q_, gate_, k_, v_, attn_o_, attn_scratch_;
    DevBuf<uint8_t> bnkv_sc_buf_;
    BnkvScratch bnkv_sc_;
    DevBuf<float> sg_, su_;
    DevBuf<float> logits_;       // rank 0: [W][n_vocab]; rank 1: [W][lc.vocab_n]
    DevBuf<int32_t> argmax_dev_, topk_ids_;
    DevBuf<float> topk_vals_;
    DevBuf<double> topk_z_;
    DevBuf<int8_t> actq_;
    DevBuf<half> acth_;
    DevBuf<float> actd_;
    DevBuf<int16_t> acts_;
    ActQ8 act_;

    // Prefill activations (up to pf_max_ rows)
    struct {
        DevBuf<float> res, out, ffn_out, qgate, kv, sgu;
        DevBuf<int32_t> tok;
        // bnkv exact-FP16 prefill staging (~36 MB shared across all layers)
        DevBuf<half> stage_k, stage_v;
        DevBuf<float> acc_o, acc_ml, tile_o, tile_ml;
    } pf_;

    // Optional DFlash2 speculative drafter (GPU 0 owns context + taps; GPU 1 shares FFN & reuses LM head)
    std::unique_ptr<MuseDFlash> dflash_;
    // Optional vision encoder & host embedding cache (GPU 0 only; opt.mmproj)
    std::unique_ptr<ImageStore> images_;
    std::vector<int32_t> pf_tok_safe_;
    DevBuf<float> tap_acc_, pf_tap_acc_;
    DevBuf<int8_t> tap_actq_;
    DevBuf<float> tap_actd_;
    DevBuf<int16_t> tap_acts_;
    DevBuf<half> tap_acth_;
    ActQ8 tap_act_;
};

}  // namespace bnk
