#include "core/gguf_model.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <thread>

#include "gguf.h"

namespace bnk {

// every open shard mapping, for the fast readers below: a pointer finds its file and offset
namespace {
struct Registered { const uint8_t * base; size_t size; int fd; std::string path; int dfd = -2; };   // dfd -2: not tried
std::mutex reg_mu;
std::vector<Registered> & registry() { static std::vector<Registered> r; return r; }

bool find_mapping(const void * p, size_t len, Registered ** out) {
    for (auto & r : registry())
        if ((const uint8_t *) p >= r.base && (const uint8_t *) p + len <= r.base + r.size) { *out = &r; return true; }
    return false;
}
}  // namespace

static std::string fmt_shard(const std::string & prefix, int i, int n, const std::string & suffix) {
    char buf[64];
    snprintf(buf, sizeof buf, "-%05d-of-%05d", i, n);
    return prefix + buf + suffix;
}

void GgufModel::clear_open_state() {
    {
        std::lock_guard<std::mutex> lk(reg_mu);
        auto & reg = registry();
        for (auto & m : maps_)
            for (size_t i = 0; i < reg.size(); ++i)
                if (reg[i].base == m.base) {
                    if (reg[i].dfd >= 0) close(reg[i].dfd);
                    reg.erase(reg.begin() + i);
                    break;
                }
    }
    for (auto & m : maps_) {
        if (m.base) munmap(m.base, m.size);
        if (m.fd >= 0) close(m.fd);
    }
    for (auto * c : ctx_) gguf_free(c);
    paths_.clear();
    ctx_.clear();
    maps_.clear();
    tensors_.clear();
    index_.clear();
    aliases_.clear();
    alias_index_.clear();
}

GgufModel::~GgufModel() { clear_open_state(); }

void GgufModel::open(const std::string & path) { open_mode(path, OpenMode::kMulti); }

void GgufModel::open_single(const std::string & path) { open_mode(path, OpenMode::kSingle); }

void GgufModel::open_metadata(const std::string & path) { open_mode(path, OpenMode::kMetadata); }

void GgufModel::open_mode(const std::string & path, OpenMode mode) {
    // A reused object must not retain the previous file's contexts, mappings,
    // or tensors (metadata mode below reads the just-parsed context).
    clear_open_state();
    paths_.push_back(path);

    gguf_init_params p{true, nullptr};
    gguf_context * first = gguf_init_from_file(path.c_str(), p);
    if (!first) throw std::runtime_error("cannot parse GGUF: " + path);
    ctx_.push_back(first);

    int64_t k = gguf_find_key(first, "split.count");
    int n_split = k >= 0 ? (int) gguf_get_val_u16(first, k) : 1;
    if (mode == OpenMode::kMulti && n_split > 1) {
        std::smatch m;
        static const std::regex re("^(.*)-(\\d{5})-of-(\\d{5})(\\.gguf)$");
        if (!std::regex_match(path, m, re)) throw std::runtime_error("split GGUF with unexpected name: " + path);
        const std::string prefix = m[1], suffix = m[4];
        if (std::stoi(m[2]) != 1) throw std::runtime_error("open the first shard (-00001-of-...): " + path);
        for (int i = 2; i <= n_split; ++i) {
            std::string sp = fmt_shard(prefix, i, n_split, suffix);
            gguf_context * c = gguf_init_from_file(sp.c_str(), p);
            if (!c) throw std::runtime_error("cannot parse GGUF shard: " + sp);
            paths_.push_back(sp);
            ctx_.push_back(c);
        }
    }

    if (mode == OpenMode::kMetadata) {
        // Header only: fill every tensor's metadata from the one parsed context and
        // stop. Nothing is mapped or bounds-checked, so a truncated payload (or a
        // file still being downloaded) still yields complete metadata with data
        // == nullptr. split_fused() is skipped: its aliases derive data pointers
        // from the mapped tensor, which does not exist here.
        gguf_context * c = first;
        const size_t data_off = gguf_get_data_offset(c);
        for (int64_t t = 0; t < gguf_get_n_tensors(c); ++t) {
            TensorRef r;
            r.name = gguf_get_tensor_name(c, t);
            r.type = gguf_get_tensor_type(c, t);
            const int64_t * ne = gguf_get_tensor_ne(c, t);
            for (int d = 0; d < 4; ++d) r.ne[d] = ne[d];
            r.n_dims = 1;
            for (int d = 1; d < 4; ++d) if (ne[d] > 1) r.n_dims = d + 1;
            r.nbytes = gguf_get_tensor_size(c, t);
            r.shard = 0;
            r.file_offset = data_off + gguf_get_tensor_offset(c, t);
            r.data = nullptr;
            index_[r.name] = tensors_.size();
            tensors_.push_back(std::move(r));
        }
        return;
    }

    for (size_t s = 0; s < paths_.size(); ++s) {
        Map mp;
        mp.fd = ::open(paths_[s].c_str(), O_RDONLY);
        if (mp.fd < 0) throw std::runtime_error("open failed: " + paths_[s]);
        struct stat st;
        fstat(mp.fd, &st);
        mp.size = (size_t) st.st_size;
        mp.base = mmap(nullptr, mp.size, PROT_READ, MAP_SHARED, mp.fd, 0);
        if (mp.base == MAP_FAILED) throw std::runtime_error("mmap failed: " + paths_[s]);
        madvise(mp.base, mp.size, MADV_RANDOM);
        maps_.push_back(mp);
        {
            std::lock_guard<std::mutex> lk(reg_mu);
            registry().push_back({(const uint8_t *) mp.base, mp.size, mp.fd, paths_[s]});
        }

        gguf_context * c = ctx_[s];
        const size_t data_off = gguf_get_data_offset(c);
        for (int64_t t = 0; t < gguf_get_n_tensors(c); ++t) {
            TensorRef r;
            r.name = gguf_get_tensor_name(c, t);
            r.type = gguf_get_tensor_type(c, t);
            const int64_t * ne = gguf_get_tensor_ne(c, t);
            for (int d = 0; d < 4; ++d) r.ne[d] = ne[d];
            r.n_dims = 1;
            for (int d = 1; d < 4; ++d) if (ne[d] > 1) r.n_dims = d + 1;
            r.nbytes = gguf_get_tensor_size(c, t);
            r.shard = (int) s;
            r.file_offset = data_off + gguf_get_tensor_offset(c, t);
            if (r.file_offset + r.nbytes > mp.size) throw std::runtime_error("tensor out of file bounds: " + r.name);
            r.data = (const uint8_t *) mp.base + r.file_offset;
            index_[r.name] = tensors_.size();
            tensors_.push_back(std::move(r));
        }
    }
    split_fused();
}

// Some conversions (Unsloth's Qwen4-35B-A3B, llama.cpp's fused qwen4exp tensors) store two weights as one tensor,
// the first's rows then the second's: blk.N.hc_{attn,ffn}_down_inject = [down | inject] (the last hyper_connection.count
// rows are inject), blk.N.attn_qkv_gate = [attn_qkv | attn_gate] (the gate is ssm.inner_size rows), blk.N.ssm_beta_alpha
// = [ssm_beta | ssm_alpha] (ssm.time_step_rank rows each). Each part is exposed under its separate name, so the
// loader (and its own stacking) reads them as from a file that stores them apart.
void GgufModel::split_fused() {
    const std::string arch = get_str("general.architecture");
    if (arch.empty()) return;
    const int64_t hc = (int64_t) get_u64(arch + ".hyper_connection.count", 0);
    const int64_t inner = (int64_t) get_u64(arch + ".ssm.inner_size", 0);
    const int64_t vheads = (int64_t) get_u64(arch + ".ssm.time_step_rank", 0);
    auto part = [&](const TensorRef & t, const std::string & name, int64_t row0, int64_t rows) {
        if (index_.count(name)) return;   // the file stores it apart as well: that one wins
        if (t.ne[2] != 1 || t.ne[3] != 1 || row0 < 0 || rows <= 0 || row0 + rows > t.ne[1])
            throw std::runtime_error("cannot split fused tensor " + t.name + " into " + name);
        TensorRef r = t;
        r.name = name;
        r.ne[1] = rows;
        r.n_dims = 2;
        r.data = t.data + (size_t) row0 * t.row_bytes();
        r.file_offset = t.file_offset + (size_t) row0 * t.row_bytes();
        r.nbytes = (size_t) rows * t.row_bytes();
        aliases_.push_back(std::move(r));
        alias_index_[name] = &aliases_.back();
    };
    auto ends = [](const std::string & s, const std::string & suf, std::string & stem) {
        if (s.size() < suf.size() || s.compare(s.size() - suf.size(), suf.size(), suf) != 0) return false;
        stem = s.substr(0, s.size() - suf.size());
        return true;
    };
    for (const TensorRef & t : tensors_) {
        std::string stem;
        if (hc > 0 && ends(t.name, "_down_inject.weight", stem)) {
            part(t, stem + "_down.weight", 0, t.ne[1] - hc);
            part(t, stem + "_inject.weight", t.ne[1] - hc, hc);
        } else if (inner > 0 && ends(t.name, "attn_qkv_gate.weight", stem)) {
            part(t, stem + "attn_qkv.weight", 0, t.ne[1] - inner);
            part(t, stem + "attn_gate.weight", t.ne[1] - inner, inner);
        } else if (vheads > 0 && ends(t.name, "ssm_beta_alpha.weight", stem)) {
            if (t.ne[1] != 2 * vheads) throw std::runtime_error(t.name + ": expected 2 x ssm.time_step_rank rows");
            part(t, stem + "ssm_beta.weight", 0, vheads);
            part(t, stem + "ssm_alpha.weight", vheads, vheads);
        }
    }
}

const TensorRef * GgufModel::find(const std::string & name) const {
    auto it = index_.find(name);
    if (it != index_.end()) return &tensors_[it->second];
    const auto a = alias_index_.find(name);
    return a == alias_index_.end() ? nullptr : a->second;
}

const TensorRef & GgufModel::get(const std::string & name) const {
    const TensorRef * t = find(name);
    if (!t) throw std::runtime_error("tensor not found: " + name);
    return *t;
}

bool GgufModel::has_key(const std::string & key) const { return gguf_find_key(meta(), key.c_str()) >= 0; }

std::string GgufModel::get_str(const std::string & key, const std::string & def) const {
    int64_t k = gguf_find_key(meta(), key.c_str());
    if (k < 0) return def;
    return gguf_get_val_str(meta(), k);
}

static uint64_t scalar_int(gguf_context * c, int64_t k, gguf_type t, const void * data) {
    switch (t) {
        case GGUF_TYPE_UINT8: return *(const uint8_t *) data;
        case GGUF_TYPE_INT8: return (uint64_t) *(const int8_t *) data;
        case GGUF_TYPE_UINT16: return *(const uint16_t *) data;
        case GGUF_TYPE_INT16: return (uint64_t) *(const int16_t *) data;
        case GGUF_TYPE_UINT32: return *(const uint32_t *) data;
        case GGUF_TYPE_INT32: return (uint64_t) *(const int32_t *) data;
        case GGUF_TYPE_UINT64: return *(const uint64_t *) data;
        case GGUF_TYPE_INT64: return (uint64_t) *(const int64_t *) data;
        case GGUF_TYPE_BOOL: return *(const int8_t *) data ? 1 : 0;
        case GGUF_TYPE_FLOAT32: return (uint64_t) *(const float *) data;
        case GGUF_TYPE_FLOAT64: return (uint64_t) *(const double *) data;
        default: (void) c; (void) k; throw std::runtime_error("not an integer GGUF value");
    }
}

static size_t gguf_scalar_size(gguf_type t) {
    switch (t) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: return 1;
        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: return 2;
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
        default: return 0;
    }
}

uint64_t GgufModel::get_u64(const std::string & key, uint64_t def) const {
    int64_t k = gguf_find_key(meta(), key.c_str());
    if (k < 0) return def;
    gguf_type t = gguf_get_kv_type(meta(), k);
    if (t == GGUF_TYPE_ARRAY) {  // some writers store a per-layer array; take the first
        auto v = get_int_arr(key);
        return v.empty() ? def : (uint64_t) v[0];
    }
    return scalar_int(meta(), k, t, gguf_get_val_data(meta(), k));
}

double GgufModel::get_f64(const std::string & key, double def) const {
    int64_t k = gguf_find_key(meta(), key.c_str());
    if (k < 0) return def;
    gguf_type t = gguf_get_kv_type(meta(), k);
    if (t == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(meta(), k);
    if (t == GGUF_TYPE_FLOAT64) return gguf_get_val_f64(meta(), k);
    return (double) (int64_t) get_u64(key, (uint64_t) def);
}

bool GgufModel::get_bool(const std::string & key, bool def) const {
    int64_t k = gguf_find_key(meta(), key.c_str());
    if (k < 0) return def;
    return get_u64(key) != 0;
}

std::vector<int64_t> GgufModel::get_int_arr(const std::string & key) const {
    std::vector<int64_t> out;
    int64_t k = gguf_find_key(meta(), key.c_str());
    if (k < 0) return out;
    if (gguf_get_kv_type(meta(), k) != GGUF_TYPE_ARRAY) {
        out.push_back((int64_t) scalar_int(meta(), k, gguf_get_kv_type(meta(), k), gguf_get_val_data(meta(), k)));
        return out;
    }
    gguf_type at = gguf_get_arr_type(meta(), k);
    size_t n = gguf_get_arr_n(meta(), k), sz = gguf_scalar_size(at);
    const uint8_t * d = (const uint8_t *) gguf_get_arr_data(meta(), k);
    for (size_t i = 0; i < n; ++i) out.push_back((int64_t) scalar_int(meta(), k, at, d + i * sz));
    return out;
}

std::vector<float> GgufModel::get_f32_arr(const std::string & key) const {
    std::vector<float> out;
    int64_t k = gguf_find_key(meta(), key.c_str());
    if (k < 0) return out;
    if (gguf_get_kv_type(meta(), k) != GGUF_TYPE_ARRAY) { out.push_back((float) get_f64(key)); return out; }
    gguf_type at = gguf_get_arr_type(meta(), k);
    size_t n = gguf_get_arr_n(meta(), k);
    const uint8_t * d = (const uint8_t *) gguf_get_arr_data(meta(), k);
    for (size_t i = 0; i < n; ++i) {
        if (at == GGUF_TYPE_FLOAT32) out.push_back(((const float *) d)[i]);
        else if (at == GGUF_TYPE_FLOAT64) out.push_back((float) ((const double *) d)[i]);
        else out.push_back((float) (int64_t) scalar_int(meta(), k, at, d + i * gguf_scalar_size(at)));
    }
    return out;
}

std::vector<std::string> GgufModel::get_str_arr(const std::string & key) const {
    std::vector<std::string> out;
    int64_t k = gguf_find_key(meta(), key.c_str());
    if (k < 0) return out;
    size_t n = gguf_get_arr_n(meta(), k);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) out.emplace_back(gguf_get_arr_str(meta(), k, i));
    return out;
}

void GgufModel::advise(const TensorRef & t, int advice) const {
    const size_t pg = 4096;
    uintptr_t a = (uintptr_t) t.data & ~(pg - 1);
    size_t len = (uintptr_t) t.data + t.nbytes - a;
    madvise((void *) a, len, advice);
}

std::string ggml_type_str(ggml_type t) { return ggml_type_name(t); }

bool fast_read() {
    static const bool on = !(getenv("BNK_FAST_READ") && atoi(getenv("BNK_FAST_READ")) == 0);
    return on;
}

size_t GgufModel::prefetch(const std::vector<std::string> & skip, int threads) const {
    if (!fast_read()) return 0;
    std::vector<std::pair<const void *, size_t>> ranges;
    for (const auto & t : tensors_) {
        bool skipped = false;
        for (const auto & k : skip) skipped |= t.name.find(k) != std::string::npos;
        if (!skipped && t.nbytes) ranges.push_back({t.data, t.nbytes});
    }
    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = prefetch_mapped(ranges, threads);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (n > (256u << 20))
        fprintf(stderr, "bnk: read %.2f GiB of %s ahead (%.1f s, %.2f GiB/s)\n", n / 1073741824.0,
                paths_.empty() ? "?" : paths_[0].substr(paths_[0].find_last_of('/') + 1).c_str(), s, n / 1073741824.0 / std::max(s, 1e-3));
    return n;
}

size_t prefetch_mapped(const std::vector<std::pair<const void *, size_t>> & ranges, int threads) {
    constexpr size_t PIECE = 16u << 20;
    struct Job { int fd; uint64_t off; size_t n; };
    std::vector<Job> jobs;
    {
        std::lock_guard<std::mutex> lk(reg_mu);
        for (const auto & [p, len] : ranges) {
            Registered * r;
            if (!len || !find_mapping(p, len, &r)) continue;
            const uint64_t a = (uint64_t) ((const uint8_t *) p - r->base) & ~(uint64_t) 4095;
            const uint64_t e = (uint64_t) ((const uint8_t *) p - r->base) + len;
            for (uint64_t o = a; o < e; o += PIECE) jobs.push_back({r->fd, o, (size_t) std::min<uint64_t>(PIECE, e - o)});
        }
    }
    // file order: neighbouring pieces go to the disk together
    std::sort(jobs.begin(), jobs.end(), [](const Job & x, const Job & y) { return x.fd != y.fd ? x.fd < y.fd : x.off < y.off; });
    std::atomic<size_t> next{0}, total{0};
    auto worker = [&]() {
        std::vector<uint8_t> buf(PIECE);
        for (size_t j; (j = next.fetch_add(1)) < jobs.size();) {
            const Job & jb = jobs[j];
            for (size_t done = 0; done < jb.n;) {
                const ssize_t r = pread(jb.fd, buf.data(), jb.n - done, (off_t) (jb.off + done));
                if (r <= 0) break;
                done += (size_t) r;
                total += (size_t) r;
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < std::max(1, std::min<int>(threads, (int) jobs.size())); ++i) th.emplace_back(worker);
    for (auto & t : th) t.join();
    return total;
}

bool stream_mapped(const void * p, size_t len, void * buf, size_t buf_bytes,
                   const std::function<void(const uint8_t *, size_t, size_t)> & fn, bool direct) {
    if (!len) return true;
    int dfd;
    uint64_t start;
    {
        std::lock_guard<std::mutex> lk(reg_mu);
        Registered * r;
        if (!find_mapping(p, len, &r)) return false;
        if (direct) {
            if (r->dfd == -2) r->dfd = ::open(r->path.c_str(), O_RDONLY | O_DIRECT);   // -1: no direct reads here
            if (r->dfd < 0) return false;
            dfd = r->dfd;
        } else {
            dfd = r->fd;
        }
        start = (uint64_t) ((const uint8_t *) p - r->base);
    }
    const uint64_t end = start + len;
    for (uint64_t pos = start & ~(uint64_t) 4095; pos < end;) {
        const size_t want = (size_t) std::min<uint64_t>(buf_bytes, ((end + 4095) & ~(uint64_t) 4095) - pos);
        const ssize_t r = pread(dfd, buf, want, (off_t) pos);
        if (r <= 0) return false;
        const uint64_t lo = std::max(pos, start), hi = std::min(pos + (uint64_t) r, end);
        if (hi > lo) fn((const uint8_t *) buf + (lo - pos), (size_t) (lo - start), (size_t) (hi - lo));
        if ((size_t) r < want && pos + (uint64_t) r < end) return false;   // a short read before the end
        pos += (uint64_t) r;
    }
    return true;
}

double resident_share(const void * p, size_t len) {
    if (!len) return 1.0;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095;
    const size_t span = (uintptr_t) p + len - a, pages = (span + 4095) / 4096;
    std::vector<unsigned char> v(pages);
    if (mincore((void *) a, span, v.data()) != 0) return 0.0;
    size_t in = 0;
    for (unsigned char c : v) in += c & 1;
    return (double) in / (double) pages;
}

}  // namespace bnk
