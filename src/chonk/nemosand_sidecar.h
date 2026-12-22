// NemoSand PLE sidecar: owns the single-shard GGUF table, the folded KV/gate
// adapters (converted to F32 device matrices at load), and the per-window
// gather scratch. prepare() stages the selected live table rows into pinned
// mapped host memory (dead items stage nothing and read no table bytes);
// gather() dequantizes those rows on the caller's stream, scatters them into
// the token-major [T][n_cols][head_dim] engram buffer, and uploads the
// per-token liveness mask. The caller projects the engram rows through
// kv_matrix() with the existing F32 mm path into kv_output() and injects the
// result with nemosand_gate().
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "chonk/nemosand_config.h"
#include "chonk/nemosand_hash.h"
#include "core/gguf_model.h"
#include "core/util.h"
#include "kernels/gemv.h"

namespace bnk {

// Gate parameters by value; live_keep is the separate per-token 0/1 mask.
struct NemosandGateParams {
    float alpha = 0.f;
    float tau = 0.f;
    float smooth_temp = 0.f;
    float mask[3] = {0.f, 0.f, 0.f};
};

// S[t][s][e] += kv[t][3E + e] * gate, gate from the RMS-normalized
// residual/key dot for stream s (see nemosand_ops.cu). Masked streams and
// dead tokens keep S bit-for-bit (their blocks return before any store).
void nemosand_gate(float * S, const float * kv, const float * gate_w, const float * live_keep, int T, int E,
                   float eps, NemosandGateParams params, cudaStream_t s);

// Copies each compact dequantized row (head_dim floats) to out + dst_offsets[i].
void nemosand_scatter_rows(const float * compact, const int64_t * dst_offsets, float * out, int64_t n_rows,
                           int head_dim, cudaStream_t s);

class NemosandSidecar {
public:
    explicit NemosandSidecar(const NemosandConfig & cfg);
    ~NemosandSidecar();
    NemosandSidecar(const NemosandSidecar &) = delete;
    NemosandSidecar & operator=(const NemosandSidecar &) = delete;
    NemosandSidecar(NemosandSidecar &&) = delete;
    NemosandSidecar & operator=(NemosandSidecar &&) = delete;

    // Validates every row of every live item (items.size() must equal T, a
    // live item carries n_cols rows, a dead item none), copies the live rows
    // in token-then-column order into the pinned staging buffer, and records
    // the liveness mask and scatter destinations. Dead items read no table
    // bytes. Throws without mutating the previous prepared state.
    //
    // Synchronization contract: prepare() synchronizes the stream of the most
    // recent gather() before overwriting or freeing the staging buffer, so a
    // queued dequantize from the previous window can never race the host
    // copies below. Callers therefore need no synchronization of their own
    // between windows (one negligible stream sync per window in this eager
    // spike); the gather stream must still be alive at the next prepare().
    void prepare(const std::vector<NemosandHashItem> & items, int T);
    // Dequantizes the staged rows on `stream`, zeroes the engram buffer,
    // scatters the live rows into it, and uploads the liveness mask.
    void gather(cudaStream_t stream);
    // Pre-sizes every per-window scratch buffer (pinned staging, engram,
    // compact rows, scatter offsets, kv_out, liveness) for windows of up to
    // max_T tokens, once at install, so no buffer grows, frees or moves after
    // a CUDA graph has been captured over gather()/mm/gate. prepare() reuses
    // the reserved host vectors in place, keeping their data pointers stable
    // for the graph's captured host->device copies.
    void reserve(int max_T);
    // Graph mode: stage a full T*n_cols rows for every window (dead tokens
    // stage table row 0, whose projected values the gate ignores via
    // live_keep==0), so the dequantize/scatter row counts are a pure function
    // of T and a graph captured for one window replays correctly for the next
    // window of the same T regardless of its liveness pattern. Off (eager):
    // only live rows are staged and dead engram rows stay zero.
    void set_pad_all_rows(bool on) { pad_all_rows_ = on; }
    bool pad_all_rows() const { return pad_all_rows_; }

    int layer() const { return layer_; }
    int n_cols() const { return n_cols_; }
    int row_dim() const { return row_dim_; }
    int head_dim() const { return head_dim_; }
    int hidden_dim() const { return hidden_dim_; }
    int streams() const { return streams_; }
    int prepared_T() const { return prepared_T_; }
    float rms_eps() const { return eps_; }
    NemosandGateParams gate_params() const { return params_; }

    const QMat & kv_matrix() const { return kv_mat_; }            // F32 [kv_rows][kv_cols], device
    const float * gate_weights() const { return gate_.p; }        // [streams][E], device
    const float * engram_rows() const { return engram_.p; }       // [T][n_cols][head_dim], device
    float * kv_output() const { return kv_out_.p; }               // [T][(streams+1)*E], device
    const float * live_keep() const { return live_dev_.p; }       // [T] 0/1, device (valid after gather)

private:
    void ensure_pinned(size_t bytes);

    int layer_ = 1;
    int n_cols_ = 0, row_dim_ = 0, head_dim_ = 0, hidden_dim_ = 0, streams_ = 0;
    float eps_ = 0.f;
    NemosandGateParams params_{};

    GgufModel table_;                       // keeps the single-shard mapping alive
    const uint8_t * table_data_ = nullptr;  // row zero of the table tensor
    int table_type_ = GGML_TYPE_Q8_0;
    int64_t table_rows_ = 0;
    size_t table_row_bytes_ = 0;
    uint64_t row_base_ = 0;

    DevBuf<float> kv_dev_, gate_, engram_, compact_, kv_out_, live_dev_;
    DevBuf<int64_t> scatter_dev_;
    QMat kv_mat_{};

    uint8_t * staged_host_ = nullptr;  // cudaHostAllocMapped; staged_dev_ is its device alias
    void * staged_dev_ = nullptr;
    size_t staged_cap_ = 0;
    int device_ = 0;
    cudaStream_t last_stream_ = nullptr;  // stream of the most recent gather(); synced by prepare()

    std::vector<float> live_host_;
    std::vector<int64_t> scatter_host_;
    bool pad_all_rows_ = false;
    size_t staged_rows_ = 0;
    int prepared_T_ = 0;
    bool prepared_ = false;
};

}  // namespace bnk
