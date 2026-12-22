// Hybrid VRAM/RAM MXFP4 expert offloading for Mistral 5 Nano (NemoChonk).
// Only activated when the routed MXFP4 experts do not all fit in VRAM (or when --cache-gib is set);
// when all experts fit, ChonkEngine uses its untouched all-resident path with zero overhead.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "chonk/chonk_model.h"
#include "core/expert_cache.h"
#include "core/gguf_model.h"
#include "core/util.h"
#include "cpu/expert_pool.h"
#include "kernels/moe.h"
#include "kernels/rfmt.h"

namespace bnk {

// Test-only seam for tests/test_chonk_counters.cu: fabricates a host store without a model file.
struct ChonkOffloadTestAccess;

// Host-RAM arena holding all routed MXFP4 experts of a NemoChonk model in R-layout:
// per MoE block and expert, one 64-byte-aligned blob [up_R (F x L) | down_R (L x F)].
// Both GPU DMA (cache fills, adaptive swaps, prefill staging) and the CPU AVX2 kernels read
// the exact same R-layout MXFP4 bytes with zero runtime conversion and full MXFP4 precision.
class ChonkHostStore {
public:
    ~ChonkHostStore();

    void build(const GgufModel & g, const ChonkConfig & cfg, int threads, bool verbose);

    bool built() const { return base_ != nullptr; }
    bool pinned() const { return pinned_; }
    size_t total_bytes() const { return total_bytes_; }
    size_t up_bytes() const { return up_bytes_; }
    size_t dn_bytes() const { return dn_bytes_; }
    size_t blob_bytes() const { return blob_bytes_; }
    const RLayout & up_layout() const { return up_L_; }
    const RLayout & dn_layout() const { return dn_L_; }
    int n_moe_layers() const { return n_moe_; }
    int moe_index(int block_idx) const {
        return (block_idx >= 0 && block_idx < (int) block_to_moe_.size()) ? block_to_moe_[block_idx] : -1;
    }
    const uint8_t * blob(int block_idx, int expert) const {
        const int m = moe_index(block_idx);
        if (m < 0 || !base_) return nullptr;
        return base_ + ((size_t) m * n_exp_ + (size_t) expert) * blob_bytes_;
    }

private:
    friend struct ChonkOffloadTestAccess;
    uint8_t * base_ = nullptr;
    size_t total_bytes_ = 0;
    size_t up_bytes_ = 0, dn_bytes_ = 0, blob_bytes_ = 0;
    RLayout up_L_{}, dn_L_{};
    int n_exp_ = 0, n_moe_ = 0;
    std::vector<int> block_to_moe_;
    bool pinned_ = false;
};

struct ChonkMissTask {
    int t = 0;
    int e = 0;
    float w = 0.f;
};

// Multi-threaded AVX2 CPU worker pool computing missed R-layout MXFP4 experts:
//   out[t][0..L-1] = sum_{miss (t,e,w)} w * down_e(relu2c(up_e(lat_x[t]), clamp))
class ChonkCpuPool {
public:
    void init(int n_threads, int max_T, int max_k, int L, int F);
    int threads() const { return n_threads_; }

    void compute(const ChonkHostStore & store, int block_idx, const std::vector<ChonkMissTask> & tasks,
                 const float * lat_x, float * out, int T, int L, int F, float clamp);

private:
    std::unique_ptr<SpinPool> pool_;
    int n_threads_ = 1;
    int max_T_ = 0, max_P_ = 0, L_ = 0, F_ = 0;
    std::vector<int8_t> xq_;
    std::vector<float> xd_;
    std::vector<int8_t> hq_;
    std::vector<float> hd_;
    std::vector<float> y_;
    std::vector<uint8_t> tok_used_;
};

// Per-GPU-stage VRAM cache of hot routed MXFP4 experts + double-buffered PCIe prefill staging
// + decode host/device transfer buffers + race-free background adaptive swapping.
class ChonkStageCache {
public:
    static constexpr int kDefaultPfStageExps = 16;

    ~ChonkStageCache();

    void init(int dev, const ChonkHostStore & store, const ChonkConfig & cfg, int b0, int b1,
              size_t budget_bytes, const Ranking & rank, int pf_stage_exps, cudaStream_t st, bool verbose);

    bool active() const { return active_; }
    int b0() const { return b0_; }
    int b1() const { return b1_; }
    int resident() const { return total_resident_; }
    int slots(int block_idx) const {
        if (block_idx < b0_ || block_idx >= b1_) return 0;
        return slots_[block_idx - b0_];
    }
    size_t bytes() const { return total_vram_bytes_; }
    int64_t swaps() const { return swaps_; }
    int pf_stage_exps() const { return pf_stage_exps_; }

    const uint8_t * vram_buf(int lb) const { return vram_buf_[lb].p; }
    const int32_t * d_slot_of(int lb) const { return d_slot_of_[lb].p; }
    int slot_of(int lb, int e) const { return h_slot_of_[lb][e]; }

    // Pinned host & device staging for decode overlap
    int32_t * h_ids() const { return h_ids_; }
    float * h_w() const { return h_w_; }
    float * h_lat() const { return h_lat_; }
    float * h_cpu_out() const { return h_cpu_out_; }
    float * d_cpu_out() const { return d_cpu_out_.p; }
    cudaEvent_t ev_route() const { return ev_route_; }

    // Prefill double-buffered PCIe staging
    uint8_t * pf_stage(int buf) const { return pf_stage_[buf].p; }
    cudaStream_t pf_copy_st() const { return pf_copy_st_; }
    cudaEvent_t pf_ready(int buf) const { return pf_ready_[buf]; }
    cudaEvent_t pf_done(int buf) const { return pf_done_[buf]; }

    // Record routing counts and EMA heat for a MoE layer (host-side, zero GPU sync)
    void record_routing(int lb, const int32_t * ids, int P);

    // Race-free adaptive swapping:
    //   finish_swaps(st): non-blocking check; if prior async DMA finished, publishes new slots to d_slot_of on `st`.
    //   wait_swaps(st):   waits for any in-flight swap DMA and publishes new slots (called before prefill).
    //   start_swaps(store, max_swaps, st): after `st` is idle (synced), evicts coldest slots and starts async H2D on swap_st.
    void finish_swaps(cudaStream_t st);
    void wait_swaps(cudaStream_t st);
    int start_swaps(const ChonkHostStore & store, int max_swaps, cudaStream_t st);

    // Accumulate this stage's per-block counts into a full [n_block * n_exp] vector and resident ranking
    void export_counts(std::vector<uint32_t> & counts_all, Ranking & resident_out) const;

private:
    struct InFlightSwap {
        int lb = 0;
        int new_e = 0;
        int slot = 0;
    };

    bool active_ = false;
    int dev_ = 0, b0_ = 0, b1_ = 0, nb_ = 0, n_exp_ = 0;
    size_t blob_bytes_ = 0, total_vram_bytes_ = 0;
    int total_resident_ = 0;
    int64_t swaps_ = 0;
    int pf_stage_exps_ = kDefaultPfStageExps;

    std::vector<int> slots_;                      // [nb] resident slots per local block (0 for non-MoE)
    std::vector<DevBuf<uint8_t>> vram_buf_;       // [nb] [slots[lb] * blob_bytes]
    std::vector<DevBuf<int32_t>> d_slot_of_;      // [nb] [n_exp] -> slot index or -1
    std::vector<std::vector<int32_t>> h_slot_of_; // [nb][n_exp] host mirror
    std::vector<std::vector<int32_t>> slot_exp_;  // [nb][slots[lb]] expert currently owning slot (or -1 if swapping)
    std::vector<std::vector<uint32_t>> counts_;   // [nb][n_exp] cumulative routing counts
    std::vector<std::vector<float>> heat_;        // [nb][n_exp] EMA routing heat
    std::vector<int> dirty_lb_;                   // local blocks whose d_slot_of needs upload

    // Async swap stream & tracking
    cudaStream_t swap_st_ = nullptr;
    cudaEvent_t swap_ev_ = nullptr;
    std::vector<InFlightSwap> in_flight_;

    // Decode host/device overlap buffers
    int32_t * h_ids_ = nullptr;
    float * h_w_ = nullptr;
    float * h_lat_ = nullptr;
    float * h_cpu_out_ = nullptr;
    DevBuf<float> d_cpu_out_;
    cudaEvent_t ev_route_ = nullptr;

    // Prefill double-buffered staging
    DevBuf<uint8_t> pf_stage_[2];
    cudaStream_t pf_copy_st_ = nullptr;
    cudaEvent_t pf_ready_[2] = {nullptr, nullptr};
    cudaEvent_t pf_done_[2] = {nullptr, nullptr};

    void upload_slot_table(int lb, cudaStream_t st);
};

}  // namespace bnk
