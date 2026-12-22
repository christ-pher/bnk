#include "chonk/nemosand_sidecar.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "ggml.h"

namespace bnk {
namespace {

namespace fs = std::filesystem;

[[noreturn]] void fail(const std::string & msg) { throw std::runtime_error("nemosand: " + msg); }

uint64_t stat_regular(const std::string & path, const std::string & what) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) fail("missing " + what + " file: " + path);
    const uint64_t size = fs::file_size(path, ec);
    if (ec) fail("cannot stat " + what + " file: " + path);
    return size;
}

std::vector<uint8_t> read_bytes(const std::string & path, const std::string & what) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot read " + what + " file: " + path);
    in.seekg(0, std::ios::end);
    const std::streampos end = in.tellg();
    if (end < 0) fail("cannot read " + what + " file: " + path);
    std::vector<uint8_t> bytes((size_t) end);
    in.seekg(0, std::ios::beg);
    if (!bytes.empty() && !in.read((char *) bytes.data(), (std::streamsize) bytes.size()))
        fail("cannot read " + what + " file: " + path);
    return bytes;
}

// The raw adapters are little-endian on disk whatever the host byte order:
// every element is assembled byte by byte.
uint16_t le_u16(const uint8_t * p) { return (uint16_t) (p[0] | ((uint16_t) p[1] << 8)); }
uint32_t le_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

void ensure_dev_float(DevBuf<float> & b, size_t count) {
    if (count > b.n) b.alloc(count);
}

}  // namespace

NemosandSidecar::NemosandSidecar(const NemosandConfig & cfg) {
    if (!cfg.active())
        fail("sidecar requires an active config (runtime.enabled and alpha != 0)");
    layer_ = cfg.layer;
    streams_ = cfg.streams;
    hidden_dim_ = cfg.hidden_dim;
    head_dim_ = cfg.hash.head_dim;
    if (streams_ != 3) fail("streams must be 3 in this spike, got " + std::to_string(streams_));
    if (hidden_dim_ < 1) fail("hidden_dim (E) must be positive");
    if (cfg.hash.ngram < 2 || cfg.hash.heads < 1 || head_dim_ < 1) fail("hash ngram/heads/head_dim must be >= 2/1/1");
    const int64_t n_cols_wide = (int64_t) (cfg.hash.ngram - 1) * cfg.hash.heads;
    const int64_t row_dim_wide = n_cols_wide * head_dim_;
    if (n_cols_wide != cfg.n_cols || row_dim_wide != cfg.row_dim)
        fail("derived dimensions (n_cols=" + std::to_string(n_cols_wide) + ", row_dim=" +
             std::to_string(row_dim_wide) + ") do not match the config (n_cols=" + std::to_string(cfg.n_cols) +
             ", row_dim=" + std::to_string(cfg.row_dim) + ")");
    n_cols_ = cfg.n_cols;
    row_dim_ = cfg.row_dim;

    const double alpha = cfg.runtime.alpha, tau = cfg.runtime.tau, smooth = cfg.runtime.smooth_temp;
    if (!std::isfinite(alpha) || !(alpha > 0)) fail("runtime.alpha must be positive when enabled");
    if (!std::isfinite(tau) || tau < 0 || !std::isfinite(smooth) || smooth < 0)
        fail("runtime.tau and runtime.smooth_temp must be finite and nonnegative");
    if (cfg.runtime.keep != 1.0) fail("runtime.keep must be 1.0 in this spike");
    if (!(cfg.runtime.rms_eps > 0) || !std::isfinite(cfg.runtime.rms_eps)) fail("runtime.rms_eps must be positive");
    for (int s = 0; s < 3; ++s) {
        const double m = cfg.runtime.stream_mask[s];
        if (!std::isfinite(m) || m < 0 || m > 1) fail("runtime.stream_mask entries must be in [0,1]");
    }
    params_.alpha = (float) alpha;
    params_.tau = (float) tau;
    params_.smooth_temp = (float) smooth;
    for (int s = 0; s < 3; ++s) params_.mask[s] = (float) cfg.runtime.stream_mask[s];
    eps_ = (float) cfg.runtime.rms_eps;

    if (cfg.adapter.endian != "little")
        fail("adapter endian must be 'little', got '" + cfg.adapter.endian + "'");
    if (cfg.tokenizer.token_map_endian != "little")
        fail("token_map endian must be 'little', got '" + cfg.tokenizer.token_map_endian + "'");
    if (cfg.adapter.kv_format != "f16") fail("adapter kv_format must be 'f16' in this spike");
    if (cfg.adapter.gate_format != "f32") fail("adapter gate_format must be 'f32' in this spike");

    const int64_t kv_rows = (int64_t) (streams_ + 1) * hidden_dim_;  // 3 key streams + 1 value
    if (cfg.adapter.kv_rows != kv_rows || cfg.adapter.kv_cols != row_dim_ || cfg.adapter.gate_rows != streams_ ||
        cfg.adapter.gate_cols != hidden_dim_)
        fail("declared adapter shapes (kv_rows=" + std::to_string(cfg.adapter.kv_rows) +
             ", kv_cols=" + std::to_string(cfg.adapter.kv_cols) + ", gate_rows=" +
             std::to_string(cfg.adapter.gate_rows) + ", gate_cols=" + std::to_string(cfg.adapter.gate_cols) +
             ") do not match the derived shapes (kv_rows=" + std::to_string(kv_rows) +
             ", kv_cols=" + std::to_string(row_dim_) + ", gate_rows=" + std::to_string(streams_) +
             ", gate_cols=" + std::to_string(hidden_dim_) + ")");
    const __int128 kv_want = (__int128) kv_rows * row_dim_ * 2;
    const __int128 gate_want = (__int128) streams_ * hidden_dim_ * 4;
    if ((__int128) stat_regular(cfg.adapter.kv_path, "adapter kv") != kv_want)
        fail("adapter kv file bytes mismatch: " + cfg.adapter.kv_path + ", expected " +
             std::to_string((uint64_t) kv_want) + " bytes (kv_rows*kv_cols*2)");
    if ((__int128) stat_regular(cfg.adapter.gate_path, "adapter gate") != gate_want)
        fail("adapter gate file bytes mismatch: " + cfg.adapter.gate_path + ", expected " +
             std::to_string((uint64_t) gate_want) + " bytes (gate_rows*gate_cols*4)");

    // F16 KV adapter: little-endian halves converted to F32 on the host and
    // uploaded once; the F32 gate adapter likewise. Documented row order:
    // KV output rows [0, E), [E, 2E), [2E, 3E) are the stream keys, [3E, 4E)
    // the shared value; gate rows are per stream.
    {
        const std::vector<uint8_t> bytes = read_bytes(cfg.adapter.kv_path, "adapter kv");
        // read_bytes re-derives the size from the file it actually read; if the
        // file shrank since the stat check above, fail instead of indexing
        // past the returned buffer in the conversion loop below.
        if ((__int128) bytes.size() != kv_want)
            fail("adapter kv file bytes mismatch: " + cfg.adapter.kv_path + " read " +
                 std::to_string(bytes.size()) + " bytes, expected " + std::to_string((uint64_t) kv_want) +
                 " bytes (file changed during load?)");
        std::vector<float> host((size_t) (kv_rows * row_dim_));
        for (size_t i = 0; i < host.size(); ++i) host[i] = ggml_fp16_to_fp32(le_u16(bytes.data() + 2 * i));
        kv_dev_.alloc(host.size());
        CUDA_CHECK(cudaMemcpy(kv_dev_.p, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
        kv_mat_ = QMat{kv_dev_.p, GGML_TYPE_F32, kv_rows, row_dim_, (size_t) row_dim_ * sizeof(float)};
    }
    {
        const std::vector<uint8_t> bytes = read_bytes(cfg.adapter.gate_path, "adapter gate");
        if ((__int128) bytes.size() != gate_want)
            fail("adapter gate file bytes mismatch: " + cfg.adapter.gate_path + " read " +
                 std::to_string(bytes.size()) + " bytes, expected " + std::to_string((uint64_t) gate_want) +
                 " bytes (file changed during load?)");
        std::vector<float> host((size_t) streams_ * hidden_dim_);
        for (size_t i = 0; i < host.size(); ++i) {
            const uint32_t u = le_u32(bytes.data() + 4 * i);
            std::memcpy(&host[i], &u, sizeof(u));
        }
        gate_.alloc(host.size());
        CUDA_CHECK(cudaMemcpy(gate_.p, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Table: one shard, read-only mapping. A table row is one head_dim-wide
    // quant row (MXFP4 136 / Q8_0 272 bytes at width 256).
    const uint64_t table_size = stat_regular(cfg.table.path, "table");
    try {
        table_.open_single(cfg.table.path);
    } catch (const std::exception & e) {
        fail(std::string("table GGUF open failed: ") + cfg.table.path + " (" + e.what() + ")");
    }
    const TensorRef * tensor = table_.find(cfg.table.tensor);
    if (!tensor) fail("table tensor not found: " + cfg.table.tensor + " in " + cfg.table.path);
    const bool mx = tensor->type == GGML_TYPE_MXFP4, q8 = tensor->type == GGML_TYPE_Q8_0;
    if (!mx && !q8)
        fail("table tensor '" + cfg.table.tensor + "' has unsupported type " +
             std::string(ggml_type_name((ggml_type) tensor->type)) + " (expected MXFP4 or Q8_0)");
    if ((cfg.table.format == "mxfp4" && !mx) || (cfg.table.format == "q8_0" && !q8))
        fail("table format mismatch: config format '" + cfg.table.format + "' but tensor type is " +
             std::string(ggml_type_name((ggml_type) tensor->type)));
    if (tensor->n_dims != 2 || tensor->ne[2] != 1 || tensor->ne[3] != 1 || tensor->ne[0] != head_dim_ ||
        (head_dim_ % 32) != 0 || tensor->ne[1] <= 0)
        fail("table tensor shape mismatch: '" + cfg.table.tensor + "' is [" + std::to_string(tensor->ne[0]) +
             " x " + std::to_string(tensor->ne[1]) + "], expected head_dim=" + std::to_string(head_dim_) +
             " columns in whole 32-value blocks");
    table_type_ = (int) tensor->type;
    table_rows_ = tensor->ne[1];
    table_row_bytes_ = ggml_row_size(tensor->type, tensor->ne[0]);
    if (table_row_bytes_ != tensor->row_bytes() ||
        (__int128) table_rows_ * table_row_bytes_ != (__int128) tensor->nbytes)
        fail("table tensor row bytes mismatch for '" + cfg.table.tensor + "'");
    if ((__int128) tensor->file_offset + tensor->nbytes > table_size)
        fail("table tensor out of file bounds (incomplete table file): " + cfg.table.path);
    if ((__int128) cfg.table.row_base + table_rows_ > std::numeric_limits<uint64_t>::max())
        fail("table row_base + rows overflows the global row range");
    row_base_ = cfg.table.row_base;
    table_data_ = tensor->data;
    if (!table_data_) fail("table tensor has no mapped data: " + cfg.table.tensor);

    CUDA_CHECK(cudaGetDevice(&device_));
}

NemosandSidecar::~NemosandSidecar() {
    if (staged_host_) cudaFreeHost(staged_host_);
}

void NemosandSidecar::ensure_pinned(size_t bytes) {
    if (bytes <= staged_cap_) return;
    if (staged_host_) {
        cudaFreeHost(staged_host_);
        staged_host_ = nullptr;
        staged_dev_ = nullptr;
    }
    staged_cap_ = 0;
    if (bytes == 0) return;
    CUDA_CHECK(cudaHostAlloc((void **) &staged_host_, bytes, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&staged_dev_, staged_host_, device_));
    staged_cap_ = bytes;
}

void NemosandSidecar::prepare(const std::vector<NemosandHashItem> & items, int T) {
    // A previous gather's dequantize may still be reading the staging buffer
    // through its mapped alias on that stream; same-stream queuing does not
    // order host writes against queued kernels, so finish it before
    // ensure_pinned can free the buffer or the copies below overwrite it.
    if (last_stream_) CUDA_CHECK(cudaStreamSynchronize(last_stream_));
    if (T < 0) fail("prepare: T must be nonnegative");
    if (items.size() != (size_t) T)
        fail("prepare: items.size() (" + std::to_string(items.size()) + ") != T (" + std::to_string(T) + ")");
    std::vector<uint64_t> locals;
    std::vector<int64_t> offsets;
    std::vector<float> live((size_t) T, 0.f);
    for (int t = 0; t < T; ++t) {
        const NemosandHashItem & item = items[(size_t) t];
        if (item.dead) {
            if (!item.rows.empty()) fail("prepare: a dead item carries rows (hasher contract violation)");
            if (pad_all_rows_) {
                // Fixed-size staging for graph replay (see the header): table
                // row 0 fills the dead token's slices; the gate skips the
                // token (live_keep stays 0), so these values never reach S.
                for (int c = 0; c < n_cols_; ++c) {
                    locals.push_back(0);
                    offsets.push_back((int64_t) t * row_dim_ + (int64_t) c * head_dim_);
                }
            }
            continue;
        }
        if ((int64_t) item.rows.size() != n_cols_)
            fail("prepare: live item rows.size() (" + std::to_string(item.rows.size()) + ") != n_cols (" +
                 std::to_string(n_cols_) + ")");
        live[(size_t) t] = 1.f;
        for (int c = 0; c < n_cols_; ++c) {
            const uint64_t row = item.rows[(size_t) c];
            if (row < row_base_ || row - row_base_ >= (uint64_t) table_rows_)
                fail("prepare: global row " + std::to_string(row) + " outside the table row range [" +
                     std::to_string(row_base_) + ", " + std::to_string(row_base_ + (uint64_t) table_rows_) + ")");
            locals.push_back(row - row_base_);
            offsets.push_back((int64_t) t * row_dim_ + (int64_t) c * head_dim_);
        }
    }

    ensure_pinned(locals.size() * table_row_bytes_);
    if (T > 0) {
        ensure_dev_float(engram_, (size_t) T * row_dim_);
        ensure_dev_float(kv_out_, (size_t) T * (streams_ + 1) * hidden_dim_);
        ensure_dev_float(live_dev_, (size_t) T);
    }
    if (!locals.empty()) {
        ensure_dev_float(compact_, locals.size() * head_dim_);
        if (locals.size() > scatter_dev_.n) scatter_dev_.alloc(locals.size());
    }
    // Live rows only, token-then-column order; dead items touched nothing above.
    for (size_t i = 0; i < locals.size(); ++i)
        std::memcpy(staged_host_ + i * table_row_bytes_, table_data_ + (size_t) locals[i] * table_row_bytes_,
                    table_row_bytes_);

    // Reuse the reserved host buffers in place (resize within capacity keeps
    // the data pointer): a captured graph's host->device copies bake in these
    // addresses, so they must not move between windows.
    live_host_.resize(live.size());
    std::copy(live.begin(), live.end(), live_host_.begin());
    scatter_host_.resize(offsets.size());
    std::copy(offsets.begin(), offsets.end(), scatter_host_.begin());
    staged_rows_ = locals.size();
    prepared_T_ = T;
    prepared_ = true;
}

void NemosandSidecar::reserve(int max_T) {
    if (last_stream_) CUDA_CHECK(cudaStreamSynchronize(last_stream_));
    if (max_T <= 0) return;
    const size_t rows = (size_t) max_T * (size_t) n_cols_;
    ensure_pinned(rows * table_row_bytes_);
    ensure_dev_float(engram_, (size_t) max_T * row_dim_);
    ensure_dev_float(compact_, rows * (size_t) head_dim_);
    ensure_dev_float(kv_out_, (size_t) max_T * (streams_ + 1) * hidden_dim_);
    ensure_dev_float(live_dev_, (size_t) max_T);
    if (scatter_dev_.n < rows) scatter_dev_.alloc(rows);
    live_host_.resize((size_t) max_T);
    scatter_host_.resize(rows);
}

void NemosandSidecar::gather(cudaStream_t stream) {
    if (!prepared_) fail("gather: prepare() must be called first");
    last_stream_ = stream;  // the next prepare() synchronizes this stream first
    if (prepared_T_ == 0) return;
    CUDA_CHECK(cudaMemcpyAsync(live_dev_.p, live_host_.data(), (size_t) prepared_T_ * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(engram_.p, 0, (size_t) prepared_T_ * row_dim_ * sizeof(float), stream));
    if (staged_rows_ == 0) return;
    CUDA_CHECK(cudaMemcpyAsync(scatter_dev_.p, scatter_host_.data(), staged_rows_ * sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream));
    // The staged rows live in mapped pinned host memory and are read by the
    // dequantizer through their device alias (the DeepSeek eg_rows pattern);
    // the unregistered table mapping is never handed to a kernel.
    const QMat staging{staged_dev_, table_type_, (int64_t) staged_rows_, head_dim_, table_row_bytes_};
    dequant_rows(staging, 0, (int64_t) staged_rows_, compact_.p, stream);
    nemosand_scatter_rows(compact_.p, scatter_dev_.p, engram_.p, (int64_t) staged_rows_, head_dim_, stream);
    check_launch("nemosand gather");
}

}  // namespace bnk
