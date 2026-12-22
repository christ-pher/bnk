// Multi-shard GGUF access: metadata through ggml's gguf parser, tensor bytes through mmap.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "ggml.h"

struct gguf_context;

namespace bnk {

struct TensorRef {
    std::string name;
    ggml_type type = GGML_TYPE_F32;
    int64_t ne[4] = {1, 1, 1, 1};
    int n_dims = 0;
    const uint8_t * data = nullptr;  // into the shard's mapping
    size_t nbytes = 0;
    int shard = 0;
    uint64_t file_offset = 0;        // absolute offset in its shard file

    size_t row_bytes() const { return ggml_row_size(type, ne[0]); }
    int64_t nrows() const { return ne[1] * ne[2] * ne[3]; }
};

class GgufModel {
public:
    GgufModel() = default;
    ~GgufModel();
    GgufModel(const GgufModel &) = delete;
    GgufModel & operator=(const GgufModel &) = delete;

    // Opens `path` and, when its split metadata says so, every sibling shard.
    void open(const std::string & path);
    // Opens only the named shard: no first-shard requirement and no siblings are read.
    // The shard is mapped and tensor bounds are validated, exactly as in open().
    void open_single(const std::string & path);
    // Parses only `path`'s header: fills tensor names/types/dims/offsets/sizes with
    // data == nullptr, and never maps or validates the payload (a truncated or
    // still-growing file still yields its metadata).
    void open_metadata(const std::string & path);

    const TensorRef * find(const std::string & name) const;
    const TensorRef & get(const std::string & name) const;  // throws when absent
    const std::vector<TensorRef> & tensors() const { return tensors_; }

    bool has_key(const std::string & key) const;
    std::string get_str(const std::string & key, const std::string & def = "") const;
    uint64_t get_u64(const std::string & key, uint64_t def = 0) const;  // any integer kind
    double get_f64(const std::string & key, double def = 0) const;      // any numeric kind
    bool get_bool(const std::string & key, bool def = false) const;
    std::vector<int64_t> get_int_arr(const std::string & key) const;
    std::vector<std::string> get_str_arr(const std::string & key) const;
    std::vector<float> get_f32_arr(const std::string & key) const;

    const std::vector<std::string> & shard_paths() const { return paths_; }
    gguf_context * meta() const { return ctx_.empty() ? nullptr : ctx_[0]; }

    // Reads every tensor whose name contains none of `skip` into the page cache ahead of its use (prefetch_mapped);
    // a no-op with BNK_FAST_READ=0. Returns the bytes read.
    size_t prefetch(const std::vector<std::string> & skip = {}, int threads = 8) const;

    // Advise the kernel about a byte range (MADV_WILLNEED / MADV_SEQUENTIAL ...).
    void advise(const TensorRef & t, int advice) const;

private:
    struct Map { void * base = nullptr; size_t size = 0; int fd = -1; };
    std::vector<std::string> paths_;
    std::vector<gguf_context *> ctx_;
    std::vector<Map> maps_;
    std::vector<TensorRef> tensors_;
    std::unordered_map<std::string, size_t> index_;
    // row ranges of fused tensors under the separate names (find() only: not in tensors(), so nothing is read twice)
    std::deque<TensorRef> aliases_;
    std::unordered_map<std::string, const TensorRef *> alias_index_;
    enum class OpenMode { kMulti, kSingle, kMetadata };
    void clear_open_state();  // unmaps/frees any prior open so the object can be reopened
    void open_mode(const std::string & path, OpenMode mode);
    void split_fused();
};

std::string ggml_type_str(ggml_type t);

// ---- fast reads of mapped shards (docs/COLD-START.md)
// The mappings are MADV_RANDOM (the PLE table and lookups read scattered rows), so a page fault reads 4 KiB without
// readahead: touching a cold range through the mapping runs at ~85 MB/s. These read the files themselves instead.

// Pulls the byte ranges (pointers into any open GgufModel's mapping) into the page cache with parallel large reads,
// so the mapping's later page faults hit memory. Ranges outside every mapping are skipped. Returns the bytes read.
size_t prefetch_mapped(const std::vector<std::pair<const void *, size_t>> & ranges, int threads = 8);

// Streams [p, p + len) of a mapped shard to `fn(data, offset in the range, n)` in order, read with O_DIRECT (no page
// cache: nothing to evict afterwards, ~3.3 GB/s on NVMe) through `buf` (4096-aligned, `buf_bytes` a multiple of
// 4096). False when `p` is not in a mapping or the file refuses direct reads: copy from the mapping instead.
// `direct` false: ordinary reads through the page cache instead, which keep the file there for the next start.
bool stream_mapped(const void * p, size_t len, void * buf, size_t buf_bytes,
                   const std::function<void(const uint8_t *, size_t, size_t)> & fn, bool direct = true);

// The share of [p, p + len) in the page cache now (mincore), 0..1.
double resident_share(const void * p, size_t len);

// BNK_FAST_READ=0 turns the fast readers off (the loads read through the mappings as before).
bool fast_read();

}  // namespace bnk
