#include "cpu/expert_pool.h"
#include "core/gguf_model.h"

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>

#include <cuda_runtime.h>

#include "core/util.h"
#include "cpu/kernels.h"
#include "cpu/mdot.h"
#include "ggml-cpu.h"
#include "kernels/gemv.h"
#include "kernels/rfmt_impl.h"

namespace bnk {

// ------------------------------------------------------------------------------------------ store
// MemAvailable in bytes (0 when unreadable): the container's own view under LXCFS
static size_t meminfo_available() {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
    fclose(f);
    return kb * 1024;
}

ExpertStore::~ExpertStore() {
    if (idx_map_) cudaFreeHost(idx_map_);
    if (base_) {
        if (pinned_) cudaHostUnregister(base_);
        munmap(base_, total_);
    }
}

ColdStore::~ColdStore() {
    if (pinned_) cudaHostUnregister(base_);
    if (base_) munmap(base_, total_);
}

void ColdStore::build(const Model & m, int threads, bool verbose) {
    const Config & c = m.cfg;
    off_.assign(c.n_layer, {});
    blob_.assign(c.n_layer, {});
    total_ = 0;
    int n = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        const LayerWeights & L = m.layers[il];
        for (const auto & g : L.cold) {
            const size_t b = (g.gate_bytes + g.up_bytes + g.down_bytes + 63) / 64 * 64;
            off_[il].push_back(total_);
            blob_[il].push_back(b);
            total_ += b * g.experts.size();
            max_blob_ = std::max(max_blob_, b);
            n += (int) g.experts.size();
        }
    }
    if (!total_) return;
    const double t0 = now_ms();
    void * p = mmap(nullptr, total_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) throw std::runtime_error("cannot reserve the cold expert arena");
    madvise(p, total_, MADV_HUGEPAGE);
    base_ = (uint8_t *) p;
    std::atomic<int> next{0};
    std::vector<std::pair<int, int>> jobs;   // (layer, group)
    for (int il = 0; il < c.n_layer; ++il)
        for (size_t g = 0; g < m.layers[il].cold.size(); ++g) jobs.push_back({il, (int) g});
    auto worker = [&]() {
        for (int j; (j = next.fetch_add(1)) < (int) jobs.size();) {
            const auto [il, gi] = jobs[j];
            const auto & g = m.layers[il].cold[gi];
            uint8_t * dst = base_ + off_[il][gi];
            const size_t b = blob_[il][gi];
            for (size_t i = 0; i < g.experts.size(); ++i) {
                memcpy(dst + i * b, g.gate_src + i * g.gate_bytes, g.gate_bytes);
                memcpy(dst + i * b + g.gate_bytes, g.up_src + i * g.up_bytes, g.up_bytes);
                memcpy(dst + i * b + g.gate_bytes + g.up_bytes, g.down_src + i * g.down_bytes, g.down_bytes);
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < std::max(1, threads); ++i) th.emplace_back(worker);
    for (auto & t : th) t.join();
    const double t1 = now_ms();
    pinned_ = cudaHostRegister(base_, total_, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess;
    if (!pinned_) cudaGetLastError();
    if (verbose)
        fprintf(stderr, "bnk: cold experts: %d in RAM, %.2f GiB (copied in %.1f s), %s\n", n, total_ / 1073741824.0,
                (t1 - t0) / 1000, pinned_ ? "page-locked for DMA" : "not page-locked");
}

void ExpertStore::layout(const Model & m) {
    const Config & c = m.cfg;
    layer_off_.resize(c.n_layer);
    blob_.resize(c.n_layer);
    rlay_.assign(c.n_layer, 0);
    gl_.assign(c.n_layer, RLayout{});
    dl_.assign(c.n_layer, RLayout{});
    gate_bytes_.resize(c.n_layer);
    up_bytes_.resize(c.n_layer);
    down_bytes_.resize(c.n_layer);
    total_ = 0;
    max_blob_ = 0;
    const bool use_sep_q8 = sep_q8_enabled();
    const bool use_sep_mxfp4 = sep_mxfp4_enabled();
    for (int il = 0; il < c.n_layer; ++il) {
        const LayerWeights & L = m.layers[il];
        const bool is_sep_q8 = use_sep_q8 && L.gate_type == GGML_TYPE_Q8_0 && L.up_type == GGML_TYPE_Q8_0 && L.down_type == GGML_TYPE_Q8_0;
        const bool is_sep_mx = use_sep_mxfp4 && L.gate_type == GGML_TYPE_MXFP4 && L.up_type == GGML_TYPE_MXFP4 && L.down_type == GGML_TYPE_MXFP4;
        const bool is_bf16 = L.gate_type == GGML_TYPE_BF16 && L.up_type == GGML_TYPE_BF16 && L.down_type == GGML_TYPE_BF16;
        if (is_sep_q8 || is_sep_mx || is_bf16) {
            const int fmt = is_bf16 ? F_BF16 : is_sep_q8 ? F_Q8_0 : F_MXFP4;
            rlay_[il] = 1;
            gl_[il] = r_layout(fmt, c.n_embd);
            dl_[il] = r_layout(fmt, c.n_ff_exp);
            gate_bytes_[il] = (size_t) c.n_ff_exp * gl_[il].row_bytes;
            up_bytes_[il] = (size_t) c.n_ff_exp * gl_[il].row_bytes;
            down_bytes_[il] = (size_t) c.n_embd * dl_[il].row_bytes;
        } else {
            gate_bytes_[il] = L.gate_bytes;
            up_bytes_[il] = L.up_bytes;
            down_bytes_[il] = L.down_bytes;
        }
        blob_[il] = (gate_bytes_[il] + up_bytes_[il] + down_bytes_[il] + 63) / 64 * 64;
        layer_off_[il] = total_;
        total_ += blob_[il] * c.n_expert;
        max_blob_ = std::max(max_blob_, blob_[il]);
    }
    total_ = 0;
}

int ExpertStore::take_blob(int il) {
    if (free_.empty() || free_[il].empty()) return -1;
    const int b = free_[il].back();
    free_[il].pop_back();
    return b;
}

void ExpertStore::release(int il, int e) {
    const int b = index_[il][e];
    if (b < 0) return;
    index_[il][e] = -1;
    if (idx_map_) idx_map_[(size_t) il * n_expert_ + e] = -1;
    free_[il].push_back(b);
}

void ExpertStore::build(const Model & m, int threads, bool verbose, const std::vector<char> * skip, int spare) {
    const Config & c = m.cfg;
    layer_off_.resize(c.n_layer);
    blob_.resize(c.n_layer);
    rlay_.assign(c.n_layer, 0);
    gl_.assign(c.n_layer, RLayout{});
    dl_.assign(c.n_layer, RLayout{});
    gate_bytes_.resize(c.n_layer);
    up_bytes_.resize(c.n_layer);
    down_bytes_.resize(c.n_layer);
    total_ = 0;
    // with a skip list the arena holds only the experts not skipped (those resident in VRAM without a host copy:
    // docs/DEEPSEEK.md); index_[il][e] is the expert's blob number in its layer, -1 when skipped
    index_.assign(c.n_layer, {});
    free_.assign(c.n_layer, {});
    int kept = 0, n_rlay_layers = 0;
    const bool use_sep_q8 = sep_q8_enabled();
    const bool use_sep_mxfp4 = sep_mxfp4_enabled();
    for (int il = 0; il < c.n_layer; ++il) {
        const LayerWeights & L = m.layers[il];
        const bool is_sep_q8 = use_sep_q8 && L.gate_type == GGML_TYPE_Q8_0 && L.up_type == GGML_TYPE_Q8_0 && L.down_type == GGML_TYPE_Q8_0;
        const bool is_sep_mx = use_sep_mxfp4 && L.gate_type == GGML_TYPE_MXFP4 && L.up_type == GGML_TYPE_MXFP4 && L.down_type == GGML_TYPE_MXFP4;
        const bool is_bf16 = L.gate_type == GGML_TYPE_BF16 && L.up_type == GGML_TYPE_BF16 && L.down_type == GGML_TYPE_BF16;
        if (is_sep_q8 || is_sep_mx || is_bf16) {
            const int fmt = is_bf16 ? F_BF16 : is_sep_q8 ? F_Q8_0 : F_MXFP4;
            rlay_[il] = 1;
            gl_[il] = r_layout(fmt, c.n_embd);
            dl_[il] = r_layout(fmt, c.n_ff_exp);
            gate_bytes_[il] = (size_t) c.n_ff_exp * gl_[il].row_bytes;
            up_bytes_[il] = (size_t) c.n_ff_exp * gl_[il].row_bytes;
            down_bytes_[il] = (size_t) c.n_embd * dl_[il].row_bytes;
            ++n_rlay_layers;
        } else {
            gate_bytes_[il] = L.gate_bytes;
            up_bytes_[il] = L.up_bytes;
            down_bytes_[il] = L.down_bytes;
        }
        blob_[il] = (gate_bytes_[il] + up_bytes_[il] + down_bytes_[il] + 63) / 64 * 64;
        layer_off_[il] = total_;
        index_[il].assign(c.n_expert, -1);
        int n = 0;
        for (int e = 0; e < c.n_expert; ++e)
            if (!skip || !(*skip)[(size_t) il * c.n_expert + e]) index_[il][e] = n++;
        kept += n;
        for (int i = 0; i < spare; ++i) free_[il].push_back(n + i);   // the spare blobs, after the kept experts
        total_ += blob_[il] * (n + spare);
        max_blob_ = std::max(max_blob_, blob_[il]);
    }
    n_kept_ = kept;
    const double t0 = now_ms();
    void * p = mmap(nullptr, total_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) throw std::runtime_error("cannot reserve the expert arena");
    static const int thp = env_int("BNK_STORE_THP", 1);
    madvise(p, total_, thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    base_ = (uint8_t *) p;

    // copy in parallel; each job streams one contiguous range of one source tensor (a matrix of a run of
    // experts). A source in the page cache is copied from the mapping; one that is not is read from the file
    // directly (O_DIRECT, large reads: ~3.3 GB/s here, where faulting the mapping in managed ~1.5), which also
    // leaves the page cache alone - nothing to hand back before the page lock below
    constexpr int PARTS = 4;
    std::atomic<int> next{0};
    const int jobs = c.n_layer * 3 * PARTS;
    // Where the sources come from: a warm page cache (the last start's reads, or a prewarm) is copied from the
    // mapping (~20 GiB/s); a cold one is read from the files. With RAM to spare for the files beside the arena
    // (`keep`) those reads go through the page cache and stay there for the next start; without, they bypass it
    // (O_DIRECT) and the mapping path hands its pages back (MADV_PAGEOUT), as a full container stalls the page lock.
    bool stream = fast_read(), keep = false;
    if (stream) {
        double in = 0, all = 0;
        size_t src_total = 0;
        for (int il = 0; il < c.n_layer; ++il) {
            const LayerWeights & L = m.layers[il];
            src_total += (size_t) c.n_expert * (L.gate_bytes + L.up_bytes + L.down_bytes);
            if (il % std::max(1, c.n_layer / 8) == 0) {
                const size_t n = (size_t) c.n_expert * L.gate_bytes;
                in += resident_share(L.gate_src, n) * n;
                all += n;
            }
        }
        const size_t avail = meminfo_available();   // the arena is reserved but not touched yet: not counted in
        keep = getenv("BNK_KEEP_CACHE") ? atoi(getenv("BNK_KEEP_CACHE")) != 0
                                        : avail > total_ + src_total + (24ull << 30);
        stream = !(all > 0 && in / all >= 0.9);   // warm: copy from the mapping
    }
    const bool direct = stream && !keep;
    // Sort jobs by source address (shard/file order) and cap concurrent O_DIRECT disk readers to 4 so
    // sequential NVMe streaming doesn't thrash across 24 random offsets while all 24 cores repack in RAM.
    struct CopyJob { int il, mat, part; const uint8_t * src; };
    std::vector<CopyJob> job_list;
    job_list.reserve(jobs);
    for (int j = 0; j < jobs; ++j) {
        const int il = j / (3 * PARTS), mat = (j / PARTS) % 3, part = j % PARTS;
        const LayerWeights & L = m.layers[il];
        const int e0 = part * c.n_expert / PARTS;
        const uint8_t * src = mat == 0 ? L.gate_src : mat == 1 ? L.up_src : L.down_src;
        const size_t sz = mat == 0 ? L.gate_bytes : mat == 1 ? L.up_bytes : L.down_bytes;
        job_list.push_back({il, mat, part, src + (size_t) e0 * sz});
    }
    if (direct)
        std::sort(job_list.begin(), job_list.end(), [](const CopyJob & a, const CopyJob & b) { return a.src < b.src; });
    // Cap concurrent O_DIRECT NVMe readers (default 6) so sequential streaming hits full NVMe bandwidth
    // without 16-way seek thrashing, AND skip contiguous runs of >= 2 already-VRAM-resident experts!
    const int max_direct_readers = std::max(1, env_int("BNK_DIRECT_READERS", 8));
    std::mutex io_mu;
    std::condition_variable io_cv;
    int io_active = 0;
    auto io_acquire = [&]() {
        if (!direct) return;
        std::unique_lock<std::mutex> lk(io_mu);
        io_cv.wait(lk, [&]() { return io_active < max_direct_readers; });
        ++io_active;
    };
    auto io_release = [&]() {
        if (!direct) return;
        {
            std::lock_guard<std::mutex> lk(io_mu);
            --io_active;
        }
        io_cv.notify_one();
    };
    std::atomic<size_t> direct_bytes{0};
    auto worker = [&]() {
        constexpr size_t BUF = 32u << 20;
        uint8_t * buf = stream ? (uint8_t *) aligned_alloc(4096, BUF) : nullptr;
        std::vector<uint8_t> rbuf;
        for (int j; (j = next.fetch_add(1)) < jobs;) {
            const int il = job_list[j].il, mat = job_list[j].mat, part = job_list[j].part;
            const LayerWeights & L = m.layers[il];
            const int e0 = part * c.n_expert / PARTS, e1 = (part + 1) * c.n_expert / PARTS;
            const uint8_t * src = mat == 0 ? L.gate_src : mat == 1 ? L.up_src : L.down_src;
            const size_t sz = mat == 0 ? L.gate_bytes : mat == 1 ? L.up_bytes : L.down_bytes;
            const size_t dst_off = mat == 0 ? 0 : mat == 1 ? gate_bytes_[il] : gate_bytes_[il] + up_bytes_[il];
            uint8_t * const dst0 = base_ + layer_off_[il] + dst_off;
            const bool do_rlay = rlay_[il] != 0 && L.gate_type != GGML_TYPE_BF16;
            const RLayout RL = do_rlay ? (mat < 2 ? gl_[il] : dl_[il]) : RLayout{};
            const int nrows = mat < 2 ? c.n_ff_exp : c.n_embd;
            const size_t src_rb = sz / (size_t) nrows;
            auto repack_mat = [&](const uint8_t * s_mat, uint8_t * d_mat) {
                for (int r = 0; r < nrows; ++r)
                    rfmt_repack_row(RL, s_mat + (size_t) r * src_rb, d_mat + (size_t) r * RL.row_bytes);
            };
            if (buf) {
                // Stream kept runs (coalescing tiny 1-expert gaps to keep O_DIRECT reads large, while skipping
                // runs of >= 2 VRAM-resident experts so we don't read ~80 GiB of resident experts just to drop them).
                if (do_rlay && rbuf.size() < sz) rbuf.resize(sz);
                bool ok = true;
                for (int e = e0; e < e1 && ok;) {
                    if (index_[il][e] < 0) { ++e; continue; }
                    int r = e + 1;
                    while (r < e1) {
                        if (index_[il][r] >= 0) { ++r; continue; }
                        // Coalesce small <=3-expert resident gaps so O_DIRECT reads stay huge contiguous transfers
                        int g = 1;
                        while (g <= 3 && r + g < e1 && index_[il][r + g] < 0) ++g;
                        if (g <= 3 && r + g < e1) { r += g + 1; continue; }
                        break;
                    }
                    const int ea = e;
                    io_acquire();
                    struct IoGuard { decltype(io_release) & rel; ~IoGuard() { rel(); } } iog{io_release};
                    ok = stream_mapped(src + (size_t) ea * sz, (size_t) (r - ea) * sz, buf, BUF,
                                       [&](const uint8_t * d, size_t off, size_t n) {
                        while (n) {
                            const size_t k = off / sz, within = off % sz, take = std::min(n, sz - within);
                            const int b_idx = index_[il][ea + (int) k];
                            if (b_idx >= 0) {
                                uint8_t * dst_e = dst0 + (size_t) b_idx * blob_[il];
                                if (!do_rlay) {
                                    memcpy(dst_e + within, d, take);
                                } else if (within == 0 && take == sz) {
                                    repack_mat(d, dst_e);
                                } else {
                                    memcpy(rbuf.data() + within, d, take);
                                    if (within + take == sz) repack_mat(rbuf.data(), dst_e);
                                }
                            }
                            d += take; off += take; n -= take;
                        }
                    }, direct);
                    if (ok) direct_bytes += (size_t) (r - ea) * sz;
                    e = r;
                }
                if (ok) continue;
            }
            const uint8_t * s0 = src + (size_t) e0 * sz;
            const size_t len = (size_t) (e1 - e0) * sz;
            const uintptr_t pa = (uintptr_t) s0 & ~(uintptr_t) 4095;
            madvise((void *) pa, len + ((uintptr_t) s0 - pa), MADV_SEQUENTIAL);
            madvise((void *) pa, len + ((uintptr_t) s0 - pa), MADV_WILLNEED);
            for (int e = e0; e < e1; ++e) {
                const int b = index_[il][e];
                if (b >= 0) {
                    if (do_rlay) repack_mat(src + (size_t) e * sz, dst0 + (size_t) b * blob_[il]);
                    else memcpy(dst0 + (size_t) b * blob_[il], src + (size_t) e * sz, sz);
                }
            }
            // hand the copied file pages back: at ~192 GiB the page lock below has to migrate pages first and
            // stalls in reclaim with the shards still mapped (pve-container 6.1.15 / kernel 7.0.14-26)
            if (!keep) madvise((void *) pa, len + ((uintptr_t) s0 - pa), MADV_PAGEOUT);
        }
        free(buf);
    };
    std::vector<std::thread> th;
    for (int i = 0; i < threads; ++i) th.emplace_back(worker);
    for (auto & t : th) t.join();
    const double t1 = now_ms();
    pinned_ = cudaHostRegister(base_, total_, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess;
    if (!pinned_) cudaGetLastError();
    // the arena's device address and a mapped mirror of the blob index, for GPUs that read experts from here
    n_expert_ = c.n_expert;
    if (pinned_) {
        void * dp = nullptr, * ip = nullptr, * dip = nullptr;
        if (cudaHostGetDevicePointer(&dp, base_, 0) == cudaSuccess &&
            cudaHostAlloc(&ip, sizeof(int32_t) * c.n_layer * c.n_expert, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            cudaHostGetDevicePointer(&dip, ip, 0) == cudaSuccess) {
            dev_base_ = (const uint8_t *) dp;
            idx_map_ = (int32_t *) ip;
            dev_idx_ = (const int32_t *) dip;
            for (int il = 0; il < c.n_layer; ++il)
                for (int e = 0; e < c.n_expert; ++e) idx_map_[(size_t) il * c.n_expert + e] = index_[il][e];
        } else {
            cudaGetLastError();
            if (ip) cudaFreeHost(ip);
        }
    }
    if (verbose)
        fprintf(stderr, "bnk: experts: %d in RAM, %.2f GiB%s%s (copied in %.1f s, %.2f GiB/s, %s), %s\n", n_kept_, total_ / 1073741824.0,
                spare ? (" with " + std::to_string(spare) + " spare blobs a layer").c_str() : "",
                n_rlay_layers ? (" [separated R-layout: " + std::to_string(n_rlay_layers) + "/" + std::to_string(c.n_layer) + " layers]").c_str() : "",
                (t1 - t0) / 1000, total_ / 1073741824.0 / ((t1 - t0) / 1000),
                !fast_read() ? "through the mapping" : direct_bytes ? (direct ? "read directly" : "read, kept in the page cache")
                             : keep ? "from the page cache" : "from the page cache, handed back",
                pinned_ ? "page-locked for DMA" : "NOT page-locked (DMA falls back to staging)");
}

// ------------------------------------------------------------------------------------------ pool
// the CPUs this process may run on, one per physical core first (by core_id), then the SMT siblings: a container's
// cpuset is often a scattered subset of the host's threads, and two workers on one core share its execution units
static std::vector<int> cpu_order() {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    if (sched_getaffinity(0, sizeof cs, &cs) != 0) return {};
    std::vector<std::pair<int, int>> cpus;   // (core_id, cpu)
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &cs)) continue;
        int core = c;
        char path[96];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_id", c);
        if (FILE * f = fopen(path, "r")) {
            if (fscanf(f, "%d", &core) != 1) core = c;
            fclose(f);
        }
        cpus.push_back({core, c});
    }
    std::vector<int> order;
    std::vector<char> used(cpus.size(), 0);
    for (int round = 0; (int) order.size() < (int) cpus.size(); ++round) {
        std::vector<int> seen_core;
        for (size_t i = 0; i < cpus.size(); ++i) {
            if (used[i]) continue;
            if (std::find(seen_core.begin(), seen_core.end(), cpus[i].first) != seen_core.end()) continue;
            seen_core.push_back(cpus[i].first);
            used[i] = 1;
            order.push_back(cpus[i].second);
        }
    }
    return order;
}

SpinPool::SpinPool(int n_workers, int first_cpu) {
    done_.reset(new Flag[n_workers + 1]);
    const std::vector<int> order = first_cpu >= 0 ? cpu_order() : std::vector<int>{};
    if (first_cpu > 0 && !order.empty()) caller_cpu_ = order[0];
    for (int i = 0; i < n_workers; ++i) {
        workers_.emplace_back([this, i]() { loop(i + 1); });
        if (first_cpu >= 0 && (size_t) (first_cpu + i) < order.size()) {   // (the caller's thread takes order[0..first_cpu))
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(order[first_cpu + i], &cs);
            pthread_setaffinity_np(workers_.back().native_handle(), sizeof cs, &cs);
        }
    }
}

SpinPool::~SpinPool() {
    stop_ = true;
    gen_.fetch_add(1);
    gen_.notify_all();   // sleeping workers (BNK_CPU_WAIT=1) see stop_
    for (auto & t : workers_) t.join();
}

// BNK_CPU_WAIT=1: a waiting thread spins briefly, then yields its CPU, then (a worker) sleeps on a futex until the next
// run, so a worker preempted by another thread gets a CPU back at once. The pure spin (0, the default) waits out a
// scheduler slice whenever the pool and the process's other threads want more CPUs than there are: with the SMT
// siblings in the pool (more than 24 threads on this 24-core EPYC) a one-token call measured 0.6 ms or 9.4 ms by luck.
static int cpu_wait_mode() {
    static const int m = env_int("BNK_CPU_WAIT", 0);
    return m;
}
static constexpr int kWaitSpin = 50000;   // pause instructions (~65 cycles each on Zen 2: ~1.2 ms) before yielding
static constexpr int kWaitYield = 2000;   // sched_yield calls before a worker sleeps

void SpinPool::loop(int id) {
    uint64_t seen = 0;
    const int mode = cpu_wait_mode();
    while (true) {
        int spins = 0;
        uint64_t g;
        while ((g = gen_.load(std::memory_order_acquire)) == seen) {
            if (mode == 0) {
                if (++spins > 2000000) usleep(20);
                else __builtin_ia32_pause();
            } else if (++spins < kWaitSpin) {
                __builtin_ia32_pause();
            } else if (spins < kWaitSpin + kWaitYield) {
                sched_yield();
            } else {   // asleep until run() bumps gen_ (wait() returns at once if it already has)
                sleepers_.fetch_add(1);
                gen_.wait(seen);
                sleepers_.fetch_sub(1);
                spins = 0;
            }
        }
        seen = g;
        if (stop_) return;
        (*fn_)(id, size());
        done_[id].v.store(g, std::memory_order_release);
    }
}

void SpinPool::run(const std::function<void(int, int)> & fn) {
    fn_ = &fn;
    const uint64_t g = gen_.fetch_add(1) + 1;
    const int mode = cpu_wait_mode();
    if (mode && sleepers_.load()) gen_.notify_all();
    fn(0, size());
    for (size_t i = 1; i <= workers_.size(); ++i) {
        int spins = 0;
        while (done_[i].v.load(std::memory_order_acquire) != g) {
            if (mode && ++spins >= kWaitSpin) sched_yield();
            else __builtin_ia32_pause();
        }
    }
}

// ------------------------------------------------------------------------------------------ experts
void CpuExpertPool::init(const Model & m, const ExpertStore & st, int n_threads, bool pin_default) {
    m_ = &m;
    st_ = &st;
    // BNK_CPU_PIN=1: worker i on core i + 1 (the calling thread stays free: threads it creates later would
    // inherit a single-core mask); BNK_CPU_CHUNKS=n: n work ranges per thread, claimed dynamically
    const bool pin = env_int("BNK_CPU_PIN", pin_default ? 1 : 0) != 0;
    chunks_per_thread_ = std::max(1, env_int("BNK_CPU_CHUNKS", 1));
    chunks_env_ = getenv("BNK_CPU_CHUNKS") != nullptr;
    pool_ = std::make_unique<SpinPool>(n_threads - 1, pin ? 1 : -1);
}

void CpuExpertPool::set_chunks(int n) {
    if (!chunks_env_) chunks_per_thread_ = std::max(1, n);
}

static inline float silu(float x) { return x / (1.f + expf(-x)); }
static float g_cpu_limit = 0.f;   // SwiGLU clamp (DeepSeek-V4), 0 = none
void cpu_experts_set_swiglu_limit(float limit) { g_cpu_limit = limit; }

static inline void split(int n, int part, int nparts, int & b, int & e) {
    b = (int) ((int64_t) n * part / nparts);
    e = (int) ((int64_t) n * (part + 1) / nparts);
}

// Work ranges for one phase: a fixed slice per thread (chunks 1), chunks of equal size claimed from a counter, or
// guided claims (BNK_CPU_GUIDED=1, the default with chunks > 1): each takes the remaining work divided by twice the
// threads (at least `minc`), so the claims shrink as the phase ends and the threads finish together. A decode call is
// short (~0.7 ms for three DeepSeek experts) and each phase waits for its last range: with equal chunks that tail cost
// a fifth of the call. Every row is still computed by the same code, so the results do not depend on the split.
struct RangeClaim {
    std::atomic<int> pos{0}, chunk{0};
    int total = 0, nchunks = 1, nthreads = 1, minc = 16, mode = 0;   // 0 slice, 1 chunks, 2 guided
    RangeClaim(int total_, int chunks_per_thread, int threads, int minc_) : total(total_), nthreads(threads), minc(minc_) {
        static const bool guided = !getenv("BNK_CPU_GUIDED") || atoi(getenv("BNK_CPU_GUIDED")) != 0;
        mode = chunks_per_thread <= 1 ? 0 : guided ? 2 : 1;
        nchunks = std::max(1, std::min(total, chunks_per_thread * threads));
    }
    // the next range of `part` (first: whether this is its first call); false when the phase has no more work
    bool next(int part, int nparts, bool first, int & b, int & e) {
        if (mode == 0) {
            if (!first) return false;
            split(total, part, nparts, b, e);
            return b < e;
        }
        if (mode == 1) {
            const int c = chunk.fetch_add(1);
            if (c >= nchunks) return false;
            split(total, c, nchunks, b, e);
            return true;
        }
        const int cur = pos.load(std::memory_order_relaxed);
        const int take = std::max(minc, (total - cur) / (2 * nthreads));
        b = pos.fetch_add(take);
        if (b >= total) return false;
        e = std::min(total, b + take);
        return true;
    }
};

namespace {

// Temporarily pin the calling thread (part 0) onto the reserved physical core order[0] for the duration of
// a pool call, restoring its original affinity on exit so child threads never inherit a single-core mask.
// Eliminates the 1.25-1.5x SMT collision when Linux schedules part 0 onto one of the 23 pinned worker cores.
struct CallerPinGuard {
    cpu_set_t saved;
    bool active = false;
    explicit CallerPinGuard(int cpu) {
        static const bool on = env_int("BNK_CPU_PIN_CALLER", 1) != 0;
        if (!on || cpu < 0) return;
        const pthread_t self = pthread_self();
        if (pthread_getaffinity_np(self, sizeof saved, &saved) != 0) return;
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpu, &cs);
        if (pthread_setaffinity_np(self, sizeof cs, &cs) == 0) active = true;
    }
    ~CallerPinGuard() {
        if (active) pthread_setaffinity_np(pthread_self(), sizeof saved, &saved);
    }
};

}  // namespace

void CpuExpertPool::parallel(const std::function<void(int, int)> & fn) {
    std::lock_guard<std::mutex> lk(mu_);
    CallerPinGuard pin_guard(pool_ ? pool_->caller_cpu() : -1);
    if (pool_) pool_->run(fn); else fn(0, 1);
}

void CpuExpertPool::run(int il, int T, const float * x, const std::vector<ExpertTask> & tasks, float * out, int x_fmt) {
    run(*m_, *st_, il, T, x, tasks, out, x_fmt);
}

void CpuExpertPool::run(const Model & m, const ExpertStore & st, int il, int T, const float * x, const std::vector<ExpertTask> & tasks,
                        float * out, int x_fmt) {
    std::lock_guard<std::mutex> lk(mu_);
    CallerPinGuard pin_guard(pool_ ? pool_->caller_cpu() : -1);
    const double t0 = now_ms();
    const Config & c = m.cfg;
    const LayerWeights & L = m.layers[il];
    const int E = c.n_embd, F = c.n_ff_exp;
    const int nt = (int) tasks.size();
    if (nt == 0) {
        memset(out, 0, sizeof(float) * T * E);
        return;
    }
    const bool is_bf16 = L.gate_type == GGML_TYPE_BF16 && L.up_type == GGML_TYPE_BF16 && L.down_type == GGML_TYPE_BF16;
    if (is_bf16) {
        if ((int) exp_grp_.size() < c.n_expert) exp_grp_.assign(c.n_expert, -1);
        for (auto & g : groups_) g.clear();
        int ng = 0;
        for (int i = 0; i < nt; ++i) {
            int & g = exp_grp_[tasks[i].expert];
            if (g < 0) {
                g = ng++;
                if (ng > (int) groups_.size()) groups_.emplace_back();
            }
            groups_[g].push_back(i);
        }
        g_off_.resize(ng + 1);
        task_slot_.resize(nt);
        int gpos = 0;
        for (int gi = 0; gi < ng; ++gi) {
            exp_grp_[tasks[groups_[gi][0]].expert] = -1;
            g_off_[gi] = gpos;
            for (int idx : groups_[gi]) task_slot_[idx] = gpos++;
        }
        g_off_[ng] = gpos;
        gu_.resize((size_t) nt * 2 * F);
        if (rows_done_n_ < ng) {
            rows_done_.reset(new std::atomic<int>[ng]);
            rows_done_n_ = ng;
        }
        for (int i = 0; i < ng; ++i) rows_done_[i].store(0, std::memory_order_relaxed);
        const size_t gbytes = st.gate_bytes(il), ubytes = st.up_bytes(il);
        const size_t grow = (size_t) E * 2, urow = (size_t) E * 2, drow = (size_t) F * 2;
        const bool inline_p0 = (T <= 8);
        if (!inline_p0) {
            pool_->run([&](int part, int nparts) {
                int b, e;
                split(T, part, nparts, b, e);
                if (e > b) memset(out + (size_t) b * E, 0, sizeof(float) * (size_t) (e - b) * E);
            });
        }
        // Phase 1: full-precision BF16 gate/up x FP32 activations + in-place FP32 SwiGLU into gu_[gs][0..F)
        const int R = ng * 2 * F;
        RangeClaim claim1(R, chunks_per_thread_, pool_->size(), 16);
        pool_->run([&](int part, int nparts) {
            int b, e;
            thread_local std::vector<const float *> xpv;
            thread_local std::vector<float> valsv;
            xpv.resize(nt);
            valsv.resize(nt);
            const float ** xp = xpv.data();
            float * vals = valsv.data();
            for (bool first = true; claim1.next(part, nparts, first, b, e); first = false) {
                int g = b;
                while (g < e) {
                    const int gi = g / (2 * F);
                    const int r_end = std::min(e, (gi + 1) * 2 * F);
                    const std::vector<int> & grp = groups_[gi];
                    const int n = (int) grp.size();
                    const int s0 = g_off_[gi];
                    const uint8_t * blob = st.blob(il, tasks[grp[0]].expert);
                    for (int k = 0; k < n; ++k) xp[k] = x + (size_t) tasks[grp[k]].t * E;
                    for (; g < r_end;) {
                        const int r = g - gi * 2 * F;
                        const bool in_gate = (r < F);
                        const int rem = std::min(r_end - g, in_gate ? (F - r) : (2 * F - r));
                        const uint16_t * w0 = (const uint16_t *) (in_gate ? blob + (size_t) r * grow : blob + gbytes + (size_t) (r - F) * urow);
                        if (n == 1 && rem >= 4) {
                            float v0, v1, v2, v3;
                            mdot_bf16_4rows(E, w0, (size_t) E, xp[0], &v0, &v1, &v2, &v3);
                            float * dst = gu_.data() + (size_t) s0 * 2 * F + r;
                            dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                            g += 4;
                        } else {
                            mdot_bf16(E, w0, xp, n, vals);
                            for (int k = 0; k < n; ++k) gu_[(size_t) (s0 + k) * 2 * F + r] = vals[k];
                            ++g;
                        }
                    }
                    const int mine = r_end - std::max(b, gi * 2 * F);
                    if (rows_done_[gi].fetch_add(mine, std::memory_order_acq_rel) + mine == 2 * F) {
                        for (int k = 0; k < n; ++k) {
                            float * gu = gu_.data() + (size_t) (s0 + k) * 2 * F;
                            if (g_cpu_limit > 0.f) {
                                const float lim = g_cpu_limit;
                                for (int r = 0; r < F; ++r)
                                    gu[r] = silu(std::min(gu[r], lim)) * std::min(std::max(gu[F + r], -lim), lim);
                            } else {
                                for (int r = 0; r < F; ++r) gu[r] = silu(gu[r]) * gu[F + r];
                            }
                        }
                    }
                }
            }
        });
        // Phase 2: full-precision BF16 down x FP32 hidden activations, blocked over output rows
        RangeClaim claim2(E, chunks_per_thread_, pool_->size(), 16);
        pool_->run([&](int part, int nparts) {
            int b, e;
            thread_local std::vector<const float *> hpv;
            thread_local std::vector<float> valsv, tvb;
            hpv.resize(nt);
            valsv.resize(nt);
            constexpr int kRb = 16;
            tvb.resize((size_t) nt * kRb);
            const float ** hp = hpv.data();
            float * vals = valsv.data();
            for (bool first = true; claim2.next(part, nparts, first, b, e); first = false) {
                if (inline_p0) {
                    for (int t = 0; t < T; ++t) memset(out + (size_t) t * E + b, 0, sizeof(float) * (size_t) (e - b));
                }
                for (int r0 = b; r0 < e; r0 += kRb) {
                    const int nr = std::min(kRb, e - r0);
                    for (int gi = 0; gi < ng; ++gi) {
                        const std::vector<int> & grp = groups_[gi];
                        const int n = (int) grp.size();
                        const int s0 = g_off_[gi];
                        const uint8_t * w0 = st.blob(il, tasks[grp[0]].expert) + gbytes + ubytes;
                        for (int k = 0; k < n; ++k) hp[k] = gu_.data() + (size_t) (s0 + k) * 2 * F;
                        for (int rr = 0; rr < nr;) {
                            const uint16_t * wr = (const uint16_t *) (w0 + (size_t) (r0 + rr) * drow);
                            if (n == 1 && rr + 3 < nr) {
                                float v0, v1, v2, v3;
                                mdot_bf16_4rows(F, wr, (size_t) F, hp[0], &v0, &v1, &v2, &v3);
                                float * dst = tvb.data() + (size_t) s0 * kRb + rr;
                                dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                                rr += 4;
                            } else {
                                mdot_bf16(F, wr, hp, n, vals);
                                for (int k = 0; k < n; ++k) tvb[(size_t) (s0 + k) * kRb + rr] = vals[k];
                                ++rr;
                            }
                        }
                    }
                    for (int i = 0; i < nt; ++i) {
                        float * o = out + (size_t) tasks[i].t * E + r0;
                        const float * tv = tvb.data() + (size_t) task_slot_[i] * kRb;
                        const float wi = tasks[i].w;
                        for (int rr = 0; rr < nr; ++rr) o[rr] += wi * tv[rr];
                    }
                }
            }
        });
        last_ms = now_ms() - t0;
        return;
    }
    const bool sep_q8 = st.is_rlay(il) && L.gate_type == GGML_TYPE_Q8_0 && L.up_type == GGML_TYPE_Q8_0 && L.down_type == GGML_TYPE_Q8_0;
    const bool sep_mx = st.is_rlay(il) && L.gate_type == GGML_TYPE_MXFP4 && L.up_type == GGML_TYPE_MXFP4 && L.down_type == GGML_TYPE_MXFP4;
    const bool sep_any = sep_q8 || sep_mx;
    const RLayout gl = sep_any ? st.gate_layout(il) : RLayout{};
    const RLayout dl = sep_any ? st.down_layout(il) : RLayout{};
    const size_t gbytes = sep_any ? st.gate_bytes(il) : L.gate_bytes;
    const size_t ubytes = sep_any ? st.up_bytes(il) : L.up_bytes;
    const int nsb_E = E / 32, nsb_F = F / 32;
    const auto * tg = ggml_get_type_traits_cpu((ggml_type) L.gate_type);
    const auto * tu = ggml_get_type_traits_cpu((ggml_type) L.up_type);
    const auto * td = ggml_get_type_traits_cpu((ggml_type) L.down_type);
    if (tg->vec_dot_type != tu->vec_dot_type) throw std::runtime_error("gate/up vec_dot types differ");
    const ggml_type xt = tg->vec_dot_type;
    const bool down_q2 = L.down_type == GGML_TYPE_Q2_0;
    // the multi-token kernels from this many tokens on (mdot_min_tokens: 1 where they beat ggml's one-token dot)
    const bool gu_multi = mdot_supported(L.gate_type) && L.gate_type == L.up_type;
    const bool dn_multi = mdot_supported(L.down_type);
    const int gu_min = gu_multi ? mdot_min_tokens(L.gate_type) : 2, dn_min = dn_multi ? mdot_min_tokens(L.down_type) : 2;
    const size_t xrow = ggml_row_size(xt, E);
    const size_t hrow = down_q2 ? (F / 64) * sizeof(A8P64) : ggml_row_size(td->vec_dot_type, F);
    const size_t grow = sep_any ? gl.row_bytes : ggml_row_size((ggml_type) L.gate_type, E);
    const size_t urow = sep_any ? gl.row_bytes : ggml_row_size((ggml_type) L.up_type, E);
    const size_t drow = sep_any ? dl.row_bytes : ggml_row_size((ggml_type) L.down_type, F);
    auto xfrom = ggml_get_type_traits_cpu(xt)->from_float;
    auto hfrom = ggml_get_type_traits_cpu(td->vec_dot_type)->from_float;

    // group the tasks by expert in O(nt): one decode of each weight row serves all of the expert's tokens,
    // and contiguous group-local slots keep gu_/hq_/tvb inside L1/L2 instead of scattering across nt tasks
    if ((int) exp_grp_.size() < c.n_expert) exp_grp_.assign(c.n_expert, -1);
    for (auto & g : groups_) g.clear();
    int ng = 0;
    for (int i = 0; i < nt; ++i) {
        int & g = exp_grp_[tasks[i].expert];
        if (g < 0) {
            g = ng++;
            if (ng > (int) groups_.size()) groups_.emplace_back();
        }
        groups_[g].push_back(i);
    }
    g_off_.resize(ng + 1);
    task_slot_.resize(nt);
    int gpos = 0;
    for (int gi = 0; gi < ng; ++gi) {
        exp_grp_[tasks[groups_[gi][0]].expert] = -1;
        g_off_[gi] = gpos;
        for (int idx : groups_[gi]) task_slot_[idx] = gpos++;
    }
    g_off_[ng] = gpos;
    static const bool prof_on = getenv("BNK_POOL_PROF") != nullptr;
    const double tg1 = now_ms();

    gu_.resize((size_t) nt * 2 * F);
    if (sep_any) {
        hq_sep_.resize((size_t) nt * F + 64);
        hd_sep_.resize((size_t) nt * nsb_F + 16);
        if (sep_mx) hs12_sep_.resize((size_t) nt * nsb_F + 16);
    } else {
        hq_.resize(hrow * nt + 64);
    }
    if (rows_done_n_ < ng) {
        rows_done_.reset(new std::atomic<int>[ng]);
        rows_done_n_ = ng;
    }
    for (int i = 0; i < ng; ++i) rows_done_[i].store(0, std::memory_order_relaxed);
    // only the tokens the tasks name are quantized (a prompt group hands in thousands of rows for a few tasks)
    int tok_used_stk[16];
    std::vector<int> tok_used_vec;
    int * tok_used = tok_used_stk;
    int nu = 0;
    {
        if ((int) tok_slot_.size() < T) tok_slot_.resize(T);
        for (int t = 0; t < T; ++t) tok_slot_[t] = -1;
        for (int i = 0; i < nt; ++i) {
            const int t = tasks[i].t;
            if (tok_slot_[t] < 0) {
                tok_slot_[t] = nu++;
                if (nu <= 16) tok_used_stk[nu - 1] = t;
                else {
                    if (tok_used_vec.empty()) tok_used_vec.assign(tok_used_stk, tok_used_stk + 16);
                    tok_used_vec.push_back(t);
                    tok_used = tok_used_vec.data();
                }
            }
        }
        if (sep_any) {
            xq_sep_.resize((size_t) nu * E + 64);
            xd_sep_.resize((size_t) nu * nsb_E + 16);
            if (sep_mx) xs12_sep_.resize((size_t) nu * nsb_E + 16);
        } else {
            xq_.resize(xrow * nu);
        }
    }
    const bool prequant = (x_fmt == 1 && sep_mx && (E & 63) == 0);
    const int8_t * pq_in = prequant ? (const int8_t *) x : nullptr;
    const float * pd_in = prequant ? (const float *) (pq_in + (size_t) kMaxWindow * E) : nullptr;
    const int32_t * ps12_in = prequant ? (const int32_t *) (pd_in + (size_t) kMaxWindow * nsb_E) : nullptr;
    // For small decode/verify windows (nu <= 8, T <= 8), quantize inline on thread 0 (or skip completely when
    // prequantized on GPU!) and zero `out` per output-row slice inside Phase 2 -> eliminates a full 24-core barrier.
    const bool inline_p0 = (nu <= 8 && T <= 8);
    if (prequant) {
        if (!inline_p0) {
            pool_->run([&](int part, int nparts) {
                int b, e;
                split(T, part, nparts, b, e);
                if (e > b) memset(out + (size_t) b * E, 0, sizeof(float) * (size_t) (e - b) * E);
            });
        }
    } else if (inline_p0) {
        if (sep_any) {
            for (int u = 0; u < nu; ++u)
                quantize_sep_q8_0(x + (size_t) tok_used[u] * E, E, xq_sep_.data() + (size_t) u * E,
                                  xd_sep_.data() + (size_t) u * nsb_E,
                                  sep_mx ? xs12_sep_.data() + (size_t) u * nsb_E : nullptr);
        } else {
            for (int u = 0; u < nu; ++u) xfrom(x + (size_t) tok_used[u] * E, xq_.data() + (size_t) u * xrow, E);
        }
    } else {
        pool_->run([&](int part, int nparts) {
            int b, e;
            split(nu, part, nparts, b, e);
            if (sep_any) {
                for (int u = b; u < e; ++u)
                    quantize_sep_q8_0(x + (size_t) tok_used[u] * E, E, xq_sep_.data() + (size_t) u * E,
                                      xd_sep_.data() + (size_t) u * nsb_E,
                                      sep_mx ? xs12_sep_.data() + (size_t) u * nsb_E : nullptr);
            } else {
                for (int u = b; u < e; ++u) xfrom(x + (size_t) tok_used[u] * E, xq_.data() + (size_t) u * xrow, E);
            }
            split(T, part, nparts, b, e);
            if (e > b) memset(out + (size_t) b * E, 0, sizeof(float) * (size_t) (e - b) * E);
        });
    }

    const double tq = now_ms();
    // phase 1: fused 64-row (gate + up + AVX2 SwiGLU + pair-interleaved Q8_0 quantize in L1!) across all 24 cores
    // whenever sep_mx has >= 2 expert groups and each group has <= 16 tokens (zero gu_ writeback, zero SwiGLU tail!).
    int max_n = 0;
    for (int gi = 0; gi < ng; ++gi) max_n = std::max(max_n, (int) groups_[gi].size());
    const bool fused_p1 = sep_mx && (F % 64) == 0 && ng >= 2 && max_n <= 16;
    if (fused_p1) {
        const int nb64 = F / 64;
        const int total_blks = ng * nb64;
        RangeClaim claim_f(total_blks, chunks_per_thread_, pool_->size(), 1);
        pool_->run([&](int part, int nparts) {
            int b, e;
            const int8_t * aqp[16];
            const float * adp[16];
            const int32_t * asp[16];
            float vals[16], vals2[16], vals3[16], vals4[16];
            float g64[16][64], u64[16][64];
            for (bool first = true; claim_f.next(part, nparts, first, b, e); first = false) {
                for (int blk = b; blk < e; ++blk) {
                    const int gi = blk / nb64;
                    const int b64 = blk - gi * nb64;
                    const int r0 = b64 * 64;
                    const std::vector<int> & grp = groups_[gi];
                    const int n = (int) grp.size();
                    const int s0 = g_off_[gi];
                    const int ex0 = tasks[grp[0]].expert;
                    const uint8_t * blob = st.blob(il, ex0);
                    const float sg = L.exp_sgate.empty() ? 1.f : L.exp_sgate[ex0];
                    const float su = L.exp_sup.empty() ? 1.f : L.exp_sup[ex0];
                    for (int k = 0; k < n; ++k) {
                        if (prequant) {
                            const int tok = tasks[grp[k]].t;
                            aqp[k] = pq_in + (size_t) tok * E;
                            adp[k] = pd_in + (size_t) tok * nsb_E;
                            asp[k] = ps12_in + (size_t) tok * nsb_E;
                        } else {
                            const int slot = tok_slot_[tasks[grp[k]].t];
                            aqp[k] = xq_sep_.data() + (size_t) slot * E;
                            adp[k] = xd_sep_.data() + (size_t) slot * nsb_E;
                            asp[k] = xs12_sep_.data() + (size_t) slot * nsb_E;
                        }
                    }
                    const uint8_t * wg = blob + (size_t) r0 * grow;
                    const uint8_t * wu = blob + gbytes + (size_t) r0 * urow;
                    // Stream all 64 contiguous gate rows sequentially (~174 KB) before switching to the 64 contiguous
                    // up rows (~6.4 MiB away), keeping Zen 2's hardware L2 prefetcher & DRAM row buffers locked.
                    if (n == 1) {
                        for (int j = 0; j < 64; j += 4) {
                            mdot_sep_mxfp4_4rows(E, wg + (size_t) j * grow, grow, gl.off_b, aqp, adp, asp, 1, vals, vals2, vals3, vals4);
                            g64[0][j] = vals[0]; g64[0][j + 1] = vals2[0]; g64[0][j + 2] = vals3[0]; g64[0][j + 3] = vals4[0];
                        }
                        for (int j = 0; j < 64; j += 4) {
                            mdot_sep_mxfp4_4rows(E, wu + (size_t) j * urow, urow, gl.off_b, aqp, adp, asp, 1, vals, vals2, vals3, vals4);
                            u64[0][j] = vals[0]; u64[0][j + 1] = vals2[0]; u64[0][j + 2] = vals3[0]; u64[0][j + 3] = vals4[0];
                        }
                    } else if (n == 2) {
                        for (int j = 0; j < 64; j += 2) {
                            mdot_sep_mxfp4_2rows(E, wg + (size_t) j * grow, wg + (size_t) (j + 1) * grow, gl.off_b, aqp, adp, 2, vals, vals2, asp);
                            g64[0][j] = vals[0]; g64[0][j + 1] = vals2[0];
                            g64[1][j] = vals[1]; g64[1][j + 1] = vals2[1];
                        }
                        for (int j = 0; j < 64; j += 2) {
                            mdot_sep_mxfp4_2rows(E, wu + (size_t) j * urow, wu + (size_t) (j + 1) * urow, gl.off_b, aqp, adp, 2, vals, vals2, asp);
                            u64[0][j] = vals[0]; u64[0][j + 1] = vals2[0];
                            u64[1][j] = vals[1]; u64[1][j + 1] = vals2[1];
                        }
                    } else {
                        for (int j = 0; j < 64; ++j) {
                            mdot_sep_mxfp4(E, wg + (size_t) j * grow, gl.off_b, aqp, adp, n, vals, asp);
                            for (int k = 0; k < n; ++k) g64[k][j] = vals[k];
                        }
                        for (int j = 0; j < 64; ++j) {
                            mdot_sep_mxfp4(E, wu + (size_t) j * urow, gl.off_b, aqp, adp, n, vals, asp);
                            for (int k = 0; k < n; ++k) u64[k][j] = vals[k];
                        }
                    }
                    for (int k = 0; k < n; ++k) {
                        const int gs = s0 + k;
                        silu_mul_quant_sep_q8_0(g64[k], u64[k], 64, sg, su, g_cpu_limit,
                                                hq_sep_.data() + (size_t) gs * F + r0,
                                                hd_sep_.data() + (size_t) gs * nsb_F + b64 * 2,
                                                hs12_sep_.data() + (size_t) gs * nsb_F + b64 * 2);
                    }
                }
            }
        });
    } else {
    // phase 1: the gate/up rows of every expert group, split evenly
    const int R = ng * 2 * F;
    // work is cut into chunks_per_thread x threads ranges claimed from a counter (1: one fixed slice each)
    RangeClaim claim1(R, chunks_per_thread_, pool_->size(), 16);
    pool_->run([&](int part, int nparts) {
      int b, e;
      for (bool first = true; claim1.next(part, nparts, first, b, e); first = false) {
        thread_local std::vector<const void *> ysv;
        thread_local std::vector<const int8_t *> aqv;
        thread_local std::vector<const float *> adv;
        thread_local std::vector<const int32_t *> asv;
        thread_local std::vector<float> valsv;
        ysv.resize(nt);
        aqv.resize(nt);
        adv.resize(nt);
        asv.resize(nt);
        valsv.resize(nt);
        const void ** ys = ysv.data();
        const int8_t ** aqp = aqv.data();
        const float ** adp = adv.data();
        const int32_t ** asp = asv.data();
        float * vals = valsv.data();
        int g = b;
        while (g < e) {
            const int gi = g / (2 * F);
            const int r_end = std::min(e, (gi + 1) * 2 * F);
            const std::vector<int> & grp = groups_[gi];
            const int n = (int) grp.size();
            const int s0 = g_off_[gi];
            const uint8_t * blob = st.blob(il, tasks[grp[0]].expert);
            if (sep_any) {
                for (int k = 0; k < n; ++k) {
                    if (prequant) {
                        const int tok = tasks[grp[k]].t;
                        aqp[k] = pq_in + (size_t) tok * E;
                        adp[k] = pd_in + (size_t) tok * nsb_E;
                        asp[k] = ps12_in + (size_t) tok * nsb_E;
                    } else {
                        const int slot = tok_slot_[tasks[grp[k]].t];
                        aqp[k] = xq_sep_.data() + (size_t) slot * E;
                        adp[k] = xd_sep_.data() + (size_t) slot * nsb_E;
                        if (sep_mx) asp[k] = xs12_sep_.data() + (size_t) slot * nsb_E;
                    }
                }
                thread_local std::vector<float> vals2v, vals3v, vals4v;
                if (sep_mx && (int) vals2v.size() < n) { vals2v.resize(n); vals3v.resize(n); vals4v.resize(n); }
                float * vals2 = vals2v.data(), * vals3 = vals3v.data(), * vals4 = vals4v.data();
                for (; g < r_end;) {
                    const int r = g - gi * 2 * F;
                    const bool in_gate = (r < F);
                    const int rem_mat = in_gate ? (F - r) : (2 * F - r);
                    const int rem = std::min(r_end - g, rem_mat);
                    const uint8_t * w0 = in_gate ? blob + (size_t) r * grow : blob + gbytes + (size_t) (r - F) * urow;
                    const size_t stride = in_gate ? grow : urow;
                    if (sep_mx && n <= 4 && rem >= 4) {
                        mdot_sep_mxfp4_4rows(E, w0, stride, gl.off_b, aqp, adp, asp, n, vals, vals2, vals3, vals4);
                        for (int k = 0; k < n; ++k) {
                            float * dst = gu_.data() + (size_t) (s0 + k) * 2 * F + r;
                            dst[0] = vals[k]; dst[1] = vals2[k]; dst[2] = vals3[k]; dst[3] = vals4[k];
                        }
                        g += 4;
                    } else if (sep_mx && rem >= 2) {
                        mdot_sep_mxfp4_2rows(E, w0, w0 + stride, gl.off_b, aqp, adp, n, vals, vals2, asp);
                        for (int k = 0; k < n; ++k) {
                            gu_[(size_t) (s0 + k) * 2 * F + r] = vals[k];
                            gu_[(size_t) (s0 + k) * 2 * F + r + 1] = vals2[k];
                        }
                        g += 2;
                    } else {
                        if (sep_mx) mdot_sep_mxfp4(E, w0, gl.off_b, aqp, adp, n, vals, asp);
                        else mdot_sep_q8_0(E, w0, gl.off_b, aqp, adp, n, vals);
                        for (int k = 0; k < n; ++k) gu_[(size_t) (s0 + k) * 2 * F + r] = vals[k];
                        ++g;
                    }
                }
            } else {
                for (int k = 0; k < n; ++k) ys[k] = xq_.data() + (size_t) tok_slot_[tasks[grp[k]].t] * xrow;
                for (; g < r_end; ++g) {
                    const int r = g - gi * 2 * F;
                    const uint8_t * w = r < F ? blob + (size_t) r * grow : blob + gbytes + (size_t) (r - F) * urow;
                    if (gu_multi && n >= gu_min) {
                        mdot(L.gate_type, E, w, ys, n, vals);
                    } else {
                        for (int k = 0; k < n; ++k) (r < F ? tg : tu)->vec_dot(E, &vals[k], 0, w, 0, ys[k], 0, 1);
                    }
                    for (int k = 0; k < n; ++k) gu_[(size_t) (s0 + k) * 2 * F + r] = vals[k];
                }
            }
            const int mine = r_end - std::max(b, gi * 2 * F);
            if (rows_done_[gi].fetch_add(mine, std::memory_order_acq_rel) + mine == 2 * F) {
                // NVFP4 global scales (model.h): gate and up here, down on the output rows below
                const int ex0 = tasks[grp[0]].expert;
                const float sg = L.exp_sgate.empty() ? 1.f : L.exp_sgate[ex0], su = L.exp_sup.empty() ? 1.f : L.exp_sup[ex0];
                for (int k = 0; k < n; ++k) {
                    const int gs = s0 + k;
                    float * gu = gu_.data() + (size_t) gs * 2 * F;
                    if (sep_any) {
                        silu_mul_quant_sep_q8_0(gu, gu + F, F, sg, su, g_cpu_limit,
                                                hq_sep_.data() + (size_t) gs * F, hd_sep_.data() + (size_t) gs * nsb_F,
                                                sep_mx ? hs12_sep_.data() + (size_t) gs * nsb_F : nullptr);
                    } else {
                        if (g_cpu_limit > 0.f) {
                            const float lim = g_cpu_limit;
                            for (int r = 0; r < F; ++r)
                                gu[r] = silu(std::min(gu[r] * sg, lim)) * std::min(std::max(gu[F + r] * su, -lim), lim);
                        } else {
                            for (int r = 0; r < F; ++r) gu[r] = silu(gu[r] * sg) * gu[F + r] * su;
                        }
                        if (down_q2) quantize_a8p64(gu, F, (A8P64 *) (hq_.data() + (size_t) gs * hrow));
                        else hfrom(gu, hq_.data() + (size_t) gs * hrow, F);
                    }
                }
            }
        }
      }
    });
    }

    const double tp1 = now_ms();
    // phase 2: output rows, split evenly; each row decodes every group's down row once, then each token sums its
    // experts in task order (the same order a one-token window uses, so speculation reproduces plain decoding)
    RangeClaim claim2(E, chunks_per_thread_, pool_->size(), 16);
    pool_->run([&](int part, int nparts) {
      int b, e;
      for (bool first = true; claim2.next(part, nparts, first, b, e); first = false) {
        if (inline_p0) {
            for (int t = 0; t < T; ++t)
                if (!prequant || tok_slot_[t] >= 0) memset(out + (size_t) t * E + b, 0, sizeof(float) * (size_t) (e - b));
        }
        thread_local std::vector<const void *> hsv;
        thread_local std::vector<const int8_t *> hqv;
        thread_local std::vector<const float *> hdv;
        thread_local std::vector<const int32_t *> hspv;
        thread_local std::vector<float> valsv, tvv;
        hsv.resize(nt);
        hqv.resize(nt);
        hdv.resize(nt);
        hspv.resize(nt);
        valsv.resize(nt);
        tvv.resize(nt);
        const void ** hs = hsv.data();
        const int8_t ** hqp = hqv.data();
        const float ** hdp = hdv.data();
        const int32_t ** hsp = hspv.data();
        float * vals = valsv.data();
        float * tv = tvv.data();
        // Blocked over output rows whenever >= 2 distinct experts share the layer (including DSpark verify windows!):
        // streams rb_cfg contiguous down rows of each expert sequentially before hopping to the next 18.8 MB blob,
        // keeping Zen 2's hardware stream prefetcher & dTLB locked and reusing each expert's L1-hot activations.
        // The products and per-token sums are in the exact same order, so output is bit-identical.
        // BNK_CPU_DOWN_BLOCK: rows per block (0 = row-at-a-time), used from BNK_CPU_DOWN_BLOCK_MIN groups.
        static const int rb_cfg = (int) env_double("BNK_CPU_DOWN_BLOCK", 16);
        static const int rb_min = (int) env_double("BNK_CPU_DOWN_BLOCK_MIN", 1);
        if (rb_cfg > 1 && ng >= rb_min) {
            thread_local std::vector<float> tvb;
            tvb.resize((size_t) nt * rb_cfg);
            for (int r0 = b; r0 < e; r0 += rb_cfg) {
                const int nr = std::min(rb_cfg, e - r0);
                for (int gi = 0; gi < ng; ++gi) {
                    const std::vector<int> & grp = groups_[gi];
                    const int n = (int) grp.size();
                    const int s0 = g_off_[gi];
                    const uint8_t * w0 = st.blob(il, tasks[grp[0]].expert) + gbytes + ubytes;
                    const float sd = L.exp_sdown.empty() ? 1.f : L.exp_sdown[tasks[grp[0]].expert];
                    if (sep_any) {
                        for (int k = 0; k < n; ++k) {
                            hqp[k] = hq_sep_.data() + (size_t) (s0 + k) * F;
                            hdp[k] = hd_sep_.data() + (size_t) (s0 + k) * nsb_F;
                            if (sep_mx) hsp[k] = hs12_sep_.data() + (size_t) (s0 + k) * nsb_F;
                        }
                        thread_local std::vector<float> vals2v, vals3v, vals4v;
                        if (sep_mx && (int) vals2v.size() < n) { vals2v.resize(n); vals3v.resize(n); vals4v.resize(n); }
                        float * vals2 = vals2v.data(), * vals3 = vals3v.data(), * vals4 = vals4v.data();
                        for (int rr = 0; rr < nr;) {
                            if (sep_mx && n <= 4 && rr + 3 < nr) {
                                const uint8_t * wa = w0 + (size_t) (r0 + rr) * drow;
                                mdot_sep_mxfp4_4rows(F, wa, drow, dl.off_b, hqp, hdp, hsp, n, vals, vals2, vals3, vals4);
                                for (int k = 0; k < n; ++k) {
                                    float * dst = tvb.data() + (size_t) (s0 + k) * rb_cfg + rr;
                                    dst[0] = vals[k] * sd; dst[1] = vals2[k] * sd; dst[2] = vals3[k] * sd; dst[3] = vals4[k] * sd;
                                }
                                rr += 4;
                            } else if (sep_mx && rr + 1 < nr) {
                                const uint8_t * wa = w0 + (size_t) (r0 + rr) * drow;
                                mdot_sep_mxfp4_2rows(F, wa, wa + drow, dl.off_b, hqp, hdp, n, vals, vals2, hsp);
                                for (int k = 0; k < n; ++k) {
                                    tvb[(size_t) (s0 + k) * rb_cfg + rr] = vals[k] * sd;
                                    tvb[(size_t) (s0 + k) * rb_cfg + rr + 1] = vals2[k] * sd;
                                }
                                rr += 2;
                            } else {
                                const uint8_t * w = w0 + (size_t) (r0 + rr) * drow;
                                if (sep_mx) mdot_sep_mxfp4(F, w, dl.off_b, hqp, hdp, n, vals, hsp);
                                else mdot_sep_q8_0(F, w, dl.off_b, hqp, hdp, n, vals);
                                for (int k = 0; k < n; ++k) tvb[(size_t) (s0 + k) * rb_cfg + rr] = vals[k] * sd;
                                ++rr;
                            }
                        }
                    } else {
                        for (int k = 0; k < n; ++k) hs[k] = hq_.data() + (size_t) (s0 + k) * hrow;
                        for (int rr = 0; rr < nr; ++rr) {
                            const uint8_t * w = w0 + (size_t) (r0 + rr) * drow;
                            if (dn_multi && n >= dn_min) {
                                mdot(L.down_type, F, w, hs, n, vals);
                            } else if (down_q2) {
                                for (int k = 0; k < n; ++k) vals[k] = dot_q2_0(w, (const A8P64 *) hs[k], F);
                            } else {
                                for (int k = 0; k < n; ++k) td->vec_dot(F, &vals[k], 0, w, 0, hs[k], 0, 1);
                            }
                            for (int k = 0; k < n; ++k) tvb[(size_t) (s0 + k) * rb_cfg + rr] = vals[k] * sd;
                        }
                    }
                }
                for (int i = 0; i < nt; ++i) {
                    float * o = out + (size_t) tasks[i].t * E + r0;
                    const float * t = tvb.data() + (size_t) task_slot_[i] * rb_cfg;
                    const float wi = tasks[i].w;
                    for (int rr = 0; rr < nr; ++rr) o[rr] += wi * t[rr];
                }
            }
            continue;
        }
        for (int r = b; r < e; ++r) {
            for (int gi = 0; gi < ng; ++gi) {
                const std::vector<int> & grp = groups_[gi];
                const int n = (int) grp.size();
                const int s0 = g_off_[gi];
                const uint8_t * w = st.blob(il, tasks[grp[0]].expert) + gbytes + ubytes + (size_t) r * drow;
                if (sep_any) {
                    for (int k = 0; k < n; ++k) {
                        hqp[k] = hq_sep_.data() + (size_t) (s0 + k) * F;
                        hdp[k] = hd_sep_.data() + (size_t) (s0 + k) * nsb_F;
                        if (sep_mx) hsp[k] = hs12_sep_.data() + (size_t) (s0 + k) * nsb_F;
                    }
                    if (sep_mx) mdot_sep_mxfp4(F, w, dl.off_b, hqp, hdp, n, vals, hsp);
                    else mdot_sep_q8_0(F, w, dl.off_b, hqp, hdp, n, vals);
                } else {
                    for (int k = 0; k < n; ++k) hs[k] = hq_.data() + (size_t) (s0 + k) * hrow;
                    if (dn_multi && n >= dn_min) {
                        mdot(L.down_type, F, w, hs, n, vals);
                    } else if (down_q2) {
                        for (int k = 0; k < n; ++k) vals[k] = dot_q2_0(w, (const A8P64 *) hs[k], F);
                    } else {
                        for (int k = 0; k < n; ++k) td->vec_dot(F, &vals[k], 0, w, 0, hs[k], 0, 1);
                    }
                }
                const float sd = L.exp_sdown.empty() ? 1.f : L.exp_sdown[tasks[grp[0]].expert];
                for (int k = 0; k < n; ++k) tv[s0 + k] = vals[k] * sd;
            }
            for (int i = 0; i < nt; ++i) out[(size_t) tasks[i].t * E + r] += tasks[i].w * tv[task_slot_[i]];
        }
      }
    });
    if (prof_on) fprintf(stderr, "pool prof: nt %d ng %d: group %.2f quant %.2f gate/up %.2f down %.2f ms\n", nt, ng, tg1 - t0, tq - tg1, tp1 - tq, now_ms() - tp1);
    last_ms = now_ms() - t0;
}

}  // namespace bnk
