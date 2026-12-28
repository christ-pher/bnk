// Convert DeepSeek-V4.1-Flash FP8-E4M3 + UE8M0 Engram safetensors shards into a bnk deepseek41-engram GGUF (Q8_0).
// Supports streaming one 101.5 GB shard at a time so both shards never need to coexist on disk:
//   convert_ds_engram --init --out Engram-Q8_0.gguf --spec 1:384006168 --spec 14:384016682
//   convert_ds_engram --write-layer 1  --shard model-00047-of-00048.safetensors --out Engram-Q8_0.gguf
//   convert_ds_engram --write-layer 14 --shard model-00048-of-00048.safetensors --out Engram-Q8_0.gguf
// Or run --self-test to verify FP8+UE8M0 -> Q8_0 accuracy and GGUF header round-trip.

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "ggml.h"
#include "gguf.h"

namespace {

constexpr int kCols = 256;
constexpr int kBlockSize = 32;
constexpr int kBlocksPerRow = kCols / kBlockSize;  // 8
constexpr size_t kQ8RowBytes = kBlocksPerRow * 34; // 272 bytes (8 * (fp16 + 32*int8))
constexpr uint32_t kAlign = 32;

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34, "block_q8_0 must be 34 bytes");

float g_fp8_lut[256];
float g_e8m0_lut[256];

void init_luts() {
    for (int b = 0; b < 256; ++b) {
        const float s = (b & 0x80) ? -1.0f : 1.0f;
        const int e = (b >> 3) & 0x0F;
        const int m = b & 0x07;
        if (e == 15 && m == 7) {
            g_fp8_lut[b] = 0.0f;  // guard NaN
        } else if (e == 0) {
            g_fp8_lut[b] = s * (m / 8.0f) * std::ldexp(1.0f, -6);
        } else {
            g_fp8_lut[b] = s * (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7);
        }
    }
    for (int s = 0; s < 256; ++s) {
        g_e8m0_lut[s] = (s == 255) ? 0.0f : std::ldexp(1.0f, s - 127);
    }
}

inline void convert_rows_fp8_to_q8_0(const uint8_t * w_ptr, const uint8_t * s_ptr, BlockQ8_0 * out, size_t n_rows) {
    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t * wr = w_ptr + r * kCols;
        const uint8_t * sr = s_ptr + r * kBlocksPerRow;
        BlockQ8_0 * dst = out + r * kBlocksPerRow;
        for (int b = 0; b < kBlocksPerRow; ++b) {
            const float sc = g_e8m0_lut[sr[b]];
            const uint8_t * wb = wr + b * kBlockSize;
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float v = g_fp8_lut[wb[j]] * sc;
                vals[j] = v;
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            dst[b].d = ggml_fp32_to_fp16(d);
            for (int j = 0; j < 32; ++j) {
                const int q = (int) std::lrintf(vals[j] * id);
                dst[b].qs[j] = (int8_t) std::max(-127, std::min(127, q));
            }
        }
    }
}

void write_u32(std::vector<uint8_t> & buf, uint32_t v) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
    buf.insert(buf.end(), p, p + 4);
}
void write_u64(std::vector<uint8_t> & buf, uint64_t v) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
    buf.insert(buf.end(), p, p + 8);
}
void write_str(std::vector<uint8_t> & buf, const std::string & s) {
    write_u64(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}

struct LayerSpec {
    int layer_id;
    uint64_t rows;
};

struct StTensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

StTensor parse_st_tensor(const std::string & hdr, const std::string & name) {
    const std::string key = "\"" + name + "\"";
    const size_t pos = hdr.find(key);
    if (pos == std::string::npos) throw std::runtime_error("safetensors missing tensor: " + name);
    const size_t obj_start = hdr.find('{', pos + key.size());
    const size_t obj_end = hdr.find('}', obj_start);
    if (obj_start == std::string::npos || obj_end == std::string::npos)
        throw std::runtime_error("malformed safetensors entry for " + name);
    const std::string sub = hdr.substr(obj_start, obj_end - obj_start + 1);
    StTensor t;
    std::smatch m;
    if (!std::regex_search(sub, m, std::regex("\"dtype\"\\s*:\\s*\"([^\"]+)\"")))
        throw std::runtime_error("missing dtype for " + name);
    t.dtype = m[1].str();
    if (!std::regex_search(sub, m, std::regex("\"shape\"\\s*:\\s*\\[([^\\]]+)\\]")))
        throw std::runtime_error("missing shape for " + name);
    {
        std::string s = m[1].str();
        std::regex num_re("(\\d+)");
        for (auto it = std::sregex_iterator(s.begin(), s.end(), num_re); it != std::sregex_iterator(); ++it)
            t.shape.push_back(std::stoull((*it)[1].str()));
    }
    if (!std::regex_search(sub, m, std::regex("\"data_offsets\"\\s*:\\s*\\[\\s*(\\d+)\\s*,\\s*(\\d+)\\s*\\]")))
        throw std::runtime_error("missing data_offsets for " + name);
    t.off_begin = std::stoull(m[1].str());
    t.off_end = std::stoull(m[2].str());
    return t;
}

void pread_all(int fd, void * dst, size_t n, uint64_t off) {
    uint8_t * p = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, n - done, (off_t) (off + done));
        if (r <= 0) throw std::runtime_error("pread failed at offset " + std::to_string(off + done));
        done += (size_t) r;
    }
}

void pwrite_all(int fd, const void * src, size_t n, uint64_t off) {
    const uint8_t * p = static_cast<const uint8_t *>(src);
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, p + done, n - done, (off_t) (off + done));
        if (w <= 0) throw std::runtime_error("pwrite failed at offset " + std::to_string(off + done));
        done += (size_t) w;
    }
}

void init_gguf_file(const std::string & out_path, const std::string & name, const std::vector<LayerSpec> & specs) {
    std::vector<uint8_t> hdr;
    hdr.reserve(4096);
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    write_u32(hdr, 3);                    // GGUF v3
    write_u64(hdr, specs.size());         // tensor_count
    write_u64(hdr, 3);                    // metadata_kv_count

    // KV 0: general.architecture = "deepseek41-engram"
    write_str(hdr, "general.architecture");
    write_u32(hdr, GGUF_TYPE_STRING);
    write_str(hdr, "deepseek41-engram");

    // KV 1: general.name
    write_str(hdr, "general.name");
    write_u32(hdr, GGUF_TYPE_STRING);
    write_str(hdr, name);

    // KV 2: general.alignment = 32
    write_str(hdr, "general.alignment");
    write_u32(hdr, GGUF_TYPE_UINT32);
    write_u32(hdr, kAlign);

    uint64_t rel_off = 0;
    for (const auto & sp : specs) {
        write_str(hdr, "blk." + std::to_string(sp.layer_id) + ".engram_embd.weight");
        write_u32(hdr, 2);                   // n_dims
        write_u64(hdr, kCols);               // ne[0] = 256
        write_u64(hdr, sp.rows);             // ne[1] = rows
        write_u32(hdr, GGML_TYPE_Q8_0);      // type = Q8_0 (8)
        write_u64(hdr, rel_off);
        const uint64_t sz = sp.rows * kQ8RowBytes;
        rel_off += (sz + kAlign - 1) / kAlign * kAlign;
    }

    while (hdr.size() % kAlign != 0) hdr.push_back(0);
    const uint64_t total_size = hdr.size() + rel_off;

    const int fd = ::open(out_path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("cannot create " + out_path);
    pwrite_all(fd, hdr.data(), hdr.size(), 0);
    if (::ftruncate(fd, (off_t) total_size) != 0) {
        ::close(fd);
        throw std::runtime_error("ftruncate failed for " + out_path);
    }
    ::close(fd);

    // Verify header parses cleanly with ggml's GGUF parser
    gguf_init_params gp{true, nullptr};
    gguf_context * ctx = gguf_init_from_file(out_path.c_str(), gp);
    if (!ctx) throw std::runtime_error("gguf_init_from_file verification failed for " + out_path);
    const size_t data_off = gguf_get_data_offset(ctx);
    fprintf(stderr, "convert_ds_engram: initialized %s (header=%zu, total=%.2f GiB, %zu tensors)\n",
            out_path.c_str(), data_off, total_size / 1073741824.0, specs.size());
    gguf_free(ctx);
}

void write_layer_from_shard(const std::string & out_path, int layer_id, const std::string & shard_path, int n_threads) {
    // 1. Find target tensor offset and expected shape from the output GGUF header
    gguf_init_params gp{true, nullptr};
    gguf_context * ctx = gguf_init_from_file(out_path.c_str(), gp);
    if (!ctx) throw std::runtime_error("cannot open output GGUF: " + out_path);
    const std::string gg_name = "blk." + std::to_string(layer_id) + ".engram_embd.weight";
    const int64_t tid = gguf_find_tensor(ctx, gg_name.c_str());
    if (tid < 0) {
        gguf_free(ctx);
        throw std::runtime_error("tensor not found in output GGUF: " + gg_name);
    }
    const int64_t * ne = gguf_get_tensor_ne(ctx, tid);
    const uint64_t expected_cols = (uint64_t) ne[0];
    const uint64_t expected_rows = (uint64_t) ne[1];
    const uint64_t dst_base = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, tid);
    const ggml_type gtype = gguf_get_tensor_type(ctx, tid);
    gguf_free(ctx);
    if (gtype != GGML_TYPE_Q8_0 || expected_cols != kCols)
        throw std::runtime_error("output GGUF tensor type/cols mismatch for " + gg_name);

    // 2. Parse safetensors header
    const int sfd = ::open(shard_path.c_str(), O_RDONLY);
    if (sfd < 0) throw std::runtime_error("cannot open shard: " + shard_path);
    uint64_t hdr_len = 0;
    pread_all(sfd, &hdr_len, 8, 0);
    std::string hdr(hdr_len, '\0');
    pread_all(sfd, hdr.data(), hdr_len, 8);
    const uint64_t st_data_base = 8 + hdr_len;

    const std::string w_name = "layers." + std::to_string(layer_id) + ".engram.embed.weight";
    const std::string s_name = "layers." + std::to_string(layer_id) + ".engram.embed.scale";
    const StTensor tw = parse_st_tensor(hdr, w_name);
    const StTensor ts = parse_st_tensor(hdr, s_name);
    if (tw.dtype != "F8_E4M3" || (ts.dtype != "F8_E8M0" && ts.dtype != "U8"))
        throw std::runtime_error("unexpected dtypes: " + tw.dtype + " / " + ts.dtype);
    if (tw.shape.size() != 2 || tw.shape[0] != expected_rows || tw.shape[1] != kCols)
        throw std::runtime_error("weight shape mismatch for " + w_name);
    if (ts.shape.size() != 2 || ts.shape[0] != expected_rows || ts.shape[1] != kBlocksPerRow)
        throw std::runtime_error("scale shape mismatch for " + s_name);

    const int ofd = ::open(out_path.c_str(), O_RDWR);
    if (ofd < 0) {
        ::close(sfd);
        throw std::runtime_error("cannot open output for writing: " + out_path);
    }

    const size_t chunk_rows = 262144;  // 64 MiB weight + 2 MiB scale -> 68 MiB Q8_0
    std::vector<uint8_t> w_buf(chunk_rows * kCols);
    std::vector<uint8_t> s_buf(chunk_rows * kBlocksPerRow);
    std::vector<BlockQ8_0> q_buf(chunk_rows * kBlocksPerRow);

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t done_rows = 0;
    int last_pct = -1;
    while (done_rows < expected_rows) {
        const size_t n = (size_t) std::min<uint64_t>(chunk_rows, expected_rows - done_rows);
        pread_all(sfd, w_buf.data(), n * kCols, st_data_base + tw.off_begin + done_rows * kCols);
        pread_all(sfd, s_buf.data(), n * kBlocksPerRow, st_data_base + ts.off_begin + done_rows * kBlocksPerRow);

        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            const size_t r0 = n * (size_t) t / (size_t) n_threads;
            const size_t r1 = n * (size_t) (t + 1) / (size_t) n_threads;
            if (r1 <= r0) continue;
            workers.emplace_back([&, r0, r1]() {
                convert_rows_fp8_to_q8_0(w_buf.data() + r0 * kCols, s_buf.data() + r0 * kBlocksPerRow,
                                         q_buf.data() + r0 * kBlocksPerRow, r1 - r0);
            });
        }
        for (auto & th : workers) th.join();

        pwrite_all(ofd, q_buf.data(), n * kQ8RowBytes, dst_base + done_rows * kQ8RowBytes);
        done_rows += n;

        const int pct = (int) (100 * done_rows / expected_rows);
        if (pct >= last_pct + 5 || done_rows == expected_rows) {
            last_pct = pct;
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double gb = (done_rows * (double) kQ8RowBytes) / 1e9;
            fprintf(stderr, "  layer %2d: %3d%% (%llu / %llu rows, %.1f GB in %.1fs, %.2f GB/s)\n",
                    layer_id, pct, (unsigned long long) done_rows, (unsigned long long) expected_rows,
                    gb, sec, gb / std::max(sec, 1e-6));
        }
    }

    ::fsync(ofd);
    ::close(ofd);
    ::close(sfd);
}

int run_self_test() {
    constexpr size_t N = 1024;
    std::vector<uint8_t> w(N * kCols), s(N * kBlocksPerRow);
    std::vector<BlockQ8_0> q(N * kBlocksPerRow);
    uint32_t rng = 123456789u;
    auto next_u8 = [&]() -> uint8_t {
        rng = rng * 1664525u + 1013904223u;
        return (uint8_t) (rng >> 24);
    };
    for (size_t i = 0; i < w.size(); ++i) {
        uint8_t b = next_u8();
        if ((b & 0x7F) == 0x7F) b = 0;  // skip NaN
        w[i] = b;
    }
    for (size_t i = 0; i < s.size(); ++i) {
        s[i] = (uint8_t) (115 + (next_u8() % 20));  // realistic E8M0 scales ~2^-12..2^7
    }
    convert_rows_fp8_to_q8_0(w.data(), s.data(), q.data(), N);

    const auto * tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<float> deq(kCols);
    double sum_sq_err = 0.0, sum_sq_ref = 0.0, max_rel = 0.0;
    for (size_t r = 0; r < N; ++r) {
        tr->to_float(q.data() + r * kBlocksPerRow, deq.data(), kCols);
        for (int b = 0; b < kBlocksPerRow; ++b) {
            const float sc = g_e8m0_lut[s[r * kBlocksPerRow + b]];
            float bmax = 0.0f;
            for (int j = 0; j < 32; ++j) bmax = std::max(bmax, std::fabs(g_fp8_lut[w[r * kCols + b * 32 + j]] * sc));
            for (int j = 0; j < 32; ++j) {
                const float ref = g_fp8_lut[w[r * kCols + b * 32 + j]] * sc;
                const float err = deq[b * 32 + j] - ref;
                sum_sq_err += (double) err * err;
                sum_sq_ref += (double) ref * ref;
                if (bmax > 0.0f) max_rel = std::max(max_rel, (double) std::fabs(err) / bmax);
            }
        }
    }
    const double rel_rmse = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-30));
    fprintf(stderr, "convert_ds_engram self-test: rel_rmse=%.3e max_block_rel=%.3e (theoretical max 3.94e-3)\n", rel_rmse, max_rel);
    if (rel_rmse > 1e-2 || max_rel > 4.5e-3) {
        fprintf(stderr, "SELF-TEST FAILED\n");
        return 1;
    }

    // Round-trip test GGUF header init
    const std::string tmp = "/tmp/test_engram_hdr.gguf";
    init_gguf_file(tmp, "self-test-engram", {{1, 16}, {14, 32}});
    gguf_init_params gp{true, nullptr};
    gguf_context * ctx = gguf_init_from_file(tmp.c_str(), gp);
    if (!ctx) return 1;
    const std::string arch = gguf_get_val_str(ctx, gguf_find_key(ctx, "general.architecture"));
    const bool ok = arch == "deepseek41-engram" && gguf_get_n_tensors(ctx) == 2 &&
                    gguf_find_tensor(ctx, "blk.1.engram_embd.weight") >= 0 &&
                    gguf_find_tensor(ctx, "blk.14.engram_embd.weight") >= 0;
    gguf_free(ctx);
    ::unlink(tmp.c_str());
    fprintf(stderr, "convert_ds_engram self-test: %s\n", ok ? "ALL OK" : "HEADER FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv) {
    init_luts();
    bool do_init = false;
    bool do_self_test = false;
    int write_layer = -1;
    int threads = std::max(1, std::min(24, (int) std::thread::hardware_concurrency()));
    std::string out_path, shard_path, name = "DeepSeek-V4.1-Flash-1214-Engram-Q8_0";
    std::vector<LayerSpec> specs;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--self-test") do_self_test = true;
        else if (a == "--init") do_init = true;
        else if (a == "--out") out_path = next();
        else if (a == "--name") name = next();
        else if (a == "--shard") shard_path = next();
        else if (a == "--write-layer") write_layer = std::stoi(next());
        else if (a == "--threads") threads = std::max(1, std::stoi(next()));
        else if (a == "--spec") {
            const std::string s = next();
            const size_t c = s.find(':');
            if (c == std::string::npos) throw std::runtime_error("--spec expects LAYER:ROWS");
            specs.push_back({std::stoi(s.substr(0, c)), std::stoull(s.substr(c + 1))});
        } else {
            throw std::runtime_error("unknown arg: " + a);
        }
    }

    if (do_self_test) return run_self_test();
    if (out_path.empty()) throw std::runtime_error("--out is required");
    if (do_init) {
        if (specs.empty()) throw std::runtime_error("--init requires at least one --spec LAYER:ROWS");
        init_gguf_file(out_path, name, specs);
    }
    if (write_layer >= 0) {
        if (shard_path.empty()) throw std::runtime_error("--write-layer requires --shard");
        write_layer_from_shard(out_path, write_layer, shard_path, threads);
    }
    return 0;
}
