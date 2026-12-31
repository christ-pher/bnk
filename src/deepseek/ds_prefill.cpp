// Batched prompt processing for the DeepSeek engine (docs/DEEPSEEK.md). A group of up to pf_group_ tokens runs
// layer-major: each layer first takes the group's chunks one after another through the fp16 tensor-core GEMMs
// (weights dequantized on the fly), the engine's own attention / compressor / indexer / Engram kernels and the shared
// expert, then the layer's routed experts over the whole group at once on the tensor cores: resident experts from the
// VRAM cache, the others streamed from the host store into two staging buffers in waves (the copy engine kept busy,
// the next layer's first wave prefetched by rank during this layer's attention), the rest on the CPU pool. The split
// between PCIe and the CPU follows a cost model whose constants are corrected from the measured copy and CPU times.
// Every non-resident expert crosses PCIe once per layer per group instead of once per chunk, which is what long
// prompts are bound by.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <condition_variable>
#include <thread>

#include <sys/mman.h>
#include <unistd.h>

#include <cublas_v2.h>

#include "deepseek/ds_engine.h"
#include "kernels/gemm.h"
#include "kernels/ops.h"

namespace bnk {

static const float * F(const QMat & m) { return (const float *) m.data; }

// BNK_DS_PF_PROF=1: wall time per phase of the prompt path (synchronously measured, so a little slower)
static const bool g_pf_prof = getenv("BNK_DS_PF_PROF") != nullptr;
struct PfProf {
    double engram_host = 0, eg_wait = 0, setup = 0, attn = 0, route = 0, enqueue = 0, cpu = 0, gather = 0, head = 0, total = 0;
    double copy_mb = 0, peer_mb = 0, prefetch_mb = 0, prefetch_used_mb = 0;
    int64_t cpu_pairs = 0, gpu_pairs = 0, staged = 0, resident = 0;
};
static thread_local PfProf g_prof;
static inline double prof_lap(cudaStream_t st, double & t) {
    if (!g_pf_prof) return 0;
    CUDA_CHECK(cudaStreamSynchronize(st));
    const double now = now_ms(), d = now - t;
    t = now;
    return d;
}

// ------------------------------------------------------------------------------------------------ worker
DsEngine::Worker::Worker() {
    th = std::thread([this]() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&]() { return quit || job; });
            if (!job) return;
            auto f = std::move(job);
            job = nullptr;
            lk.unlock();
            try {
                f();
            } catch (...) {
                lk.lock();
                err = std::current_exception();
                lk.unlock();
            }
            lk.lock();
            busy = false;
            cv.notify_all();
        }
    });
}

DsEngine::Worker::~Worker() {
    {
        std::lock_guard<std::mutex> lk(mu);
        quit = true;
    }
    cv.notify_all();
    th.join();
}

void DsEngine::Worker::post(std::function<void()> f) {
    wait();
    std::lock_guard<std::mutex> lk(mu);
    job = std::move(f);
    busy = true;
    cv.notify_all();
}

void DsEngine::Worker::wait() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&]() { return !busy; });
    if (err) {
        auto e = err;
        err = nullptr;
        std::rethrow_exception(e);
    }
}

// ------------------------------------------------------------------------------------------------ buffers
size_t DsEngine::pf_carve(int N, int G, uint8_t * base) {
    const DsConfig & c = model_.ds;
    const int E = c.n_embd, HC = c.hc_dim(), H = c.n_head, D = c.head_dim, QL = c.q_lora, OG = c.o_groups, OL = c.o_lora;
    const int IH = c.idx_heads, ID = c.idx_dim, Fx = c.n_ff, k = c.n_used, NE = c.n_expert;
    const int NG = N * G, P = NG * k;
    auto & p = pf_;
    bool cand_here = false;
    for (int il = 0; il < c.n_layer; ++il)
        if (pf_owns(il)) cand_here |= c.cand_src >= 0 && il >= c.cand_src;
    int n_eg = 0;
    for (int il : c.engram_layers) n_eg += pf_owns(il);
    auto align256 = [](size_t x) { return (x + 255) & ~(size_t) 255; };
    size_t off = 0;
    auto put = [&]<typename T>(DevBuf<T> & b, size_t cnt) {
        off = align256(off);
        if (base) b.view((T *) (base + off), cnt);
        off += cnt * sizeof(T);
    };
    // Persistent group-sized buffers (live across both Phase A attention/shared and Phase B MoE)
    put(p.res, (size_t) NG * HC);
    put(p.xn, (size_t) NG * E);
    put(p.pre_a, (size_t) NG * c.hc);
    put(p.pre_b, (size_t) NG * c.hc);
    put(p.post, (size_t) NG * c.hc);
    put(p.comb, (size_t) NG * c.hc * c.hc);
    put(p.shared, (size_t) NG * E);
    put(p.vl, (size_t) NG);
    if (n_blocks_max_ && cand_here) {
        put(p.cand, (size_t) NG * ds_candidate_words(n_blocks_max_));
        if (c.cand_blocks > 0) {
            put(p.cand_ids, (size_t) NG * c.cand_blocks);
            put(p.cand_cnt, (size_t) NG);
        }
    }
    put(p.idx, (size_t) NG * c.idx_topk);

    // Alias non-overlapping Phase A (attention/engram/shared loop) and Phase B (pf_moe + hc_post) scratch buffers
    // inside a single slab at the tail of arena_b!
    const size_t scratch_off = align256(off);
    const int xc_rows = std::max(1, NG / 4);
    if (base) p.xc_rows = xc_rows;
    auto carve_phase_a = [&](uint8_t * sb) {
        size_t o = 0;
        auto s = [&]<typename T>(DevBuf<T> & b, size_t cnt) {
            o = align256(o);
            if (sb) b.view((T *) (sb + o), cnt);
            o += cnt * sizeof(T);
        };
        s(p.mixed, (size_t) N * E); s(p.xnc, (size_t) N * E); s(p.out, (size_t) N * E);
        s(p.attn_pre, (size_t) N * c.hc); s(p.postc, (size_t) N * c.hc); s(p.combc, (size_t) N * c.hc * c.hc);
        s(p.hc_dots, (size_t) N * 24); s(p.hc_rss, (size_t) N);
        s(p.qr, (size_t) N * QL); s(p.qrn, (size_t) N * QL); s(p.q, (size_t) N * H * D); s(p.kvr, (size_t) N * D);
        s(p.attn_o, (size_t) N * H * D); s(p.oa, (size_t) N * OG * OL); s(p.ckv, (size_t) N * D); s(p.sc, (size_t) N * D);
        s(p.kwin, (size_t) (N + c.window) * D);
        s(p.iq, (size_t) N * IH * ID); s(p.iw, (size_t) N * IH);
        s(p.scores, (size_t) p.score_rows * lds_);
        if (n_blocks_max_) s(p.cand_scratch, (size_t) p.score_rows * n_blocks_max_);
        s(p.sg, (size_t) N * 2 * Fx); s(p.sh, (size_t) N * Fx);
        if (n_eg) {
            const int64_t cols = (int64_t) c.eg_cols() * c.eg_dim;
            s(p.eg_emb, (size_t) N * cols);
            s(p.eg_kv, (size_t) N * (c.hc + 1) * E);
        }
        return align256(o);
    };
    auto carve_phase_b = [&](uint8_t * sb) {
        size_t o = 0;
        auto s = [&]<typename T>(DevBuf<T> & b, size_t cnt) {
            o = align256(o);
            if (sb) b.view((T *) (sb + o), cnt);
            o += cnt * sizeof(T);
        };
        s(p.moe, (size_t) NG * E); s(p.cpu, (size_t) NG * E);
        s(p.rlog, (size_t) NG * NE); s(p.w, P); s(p.w2, P); s(p.ids, P); s(p.ids2, P);
        s(p.perm, P + 4); s(p.inv, P + 4);
        s(p.xg, (size_t) NG * E); s(p.hh, (size_t) P * Fx); s(p.dd, (size_t) (P + 1) * E);
        s(p.xc, (size_t) xc_rows * E);
        return align256(o);
    };
    const size_t scratch_bytes = std::max(carve_phase_a(nullptr), carve_phase_b(nullptr));
    if (base) {
        uint8_t * sb = base + scratch_off;
        p.scratch.view(sb, scratch_bytes);
        carve_phase_a(sb);
        carve_phase_b(sb);
    }
    return align256(scratch_off + scratch_bytes);
}

void DsEngine::pf_acquire(int G_use, size_t stage_override, int N_use) {
    if (!pf_elastic_ || pf_on_) return;
    DeviceScope ds(dev_);
    auto & p = pf_;
    G_use = std::max(1, std::min(p.n_chunks_max, G_use));
    // For single-chunk prompts/tails (G_use == 1, e.g. GPU 2's 128-token tail on 4K), carve arena_b to the actual
    // row count N_use instead of full pf_max_=2048 so GPU 2 needs ~0.2 GiB and lends 0 bytes from its expert cache!
    const int carve_N = (G_use == 1 && N_use > 0 && N_use < pf_max_) ? std::max(64, (N_use + 63) / 64 * 64) : pf_max_;
    const size_t arena_need = vmem_round(pf_carve(carve_N, G_use, nullptr));
    size_t stage_need = stage_override > 0 ? std::min(pf_stage_target_, vmem_round(stage_override)) : pf_stage_target_;
    const bool compact_fast = (G_use == 1 && carve_N <= 1024);
    const size_t slack = compact_fast ? (32ull << 20) : (64ull << 20);
    budget_.sync();
    // Zero-Lend Compact Fast Path: for short single-chunk prompts (e.g. 512-token follow-up turns), scale the
    // double-buffered staging down to fit inside free VRAM (>= 64 MiB/buf = 3 MXFP4 experts/wave) so we lend
    // 0 bytes from the expert cache and eliminate ~150 ms of lend + restore overhead completely!
    if (compact_fast) {
        const size_t min_stage = std::min(stage_need, vmem_round(64ull << 20));
        if (budget_.free() < arena_need + 2 * stage_need + slack &&
            budget_.free() >= arena_need + 2 * min_stage + slack) {
            const size_t g = vmem_granularity();
            const size_t avail_each = (budget_.free() - arena_need - slack) / 2;
            stage_need = std::max(min_stage, (avail_each / g) * g);
        }
    }
    const size_t total_need = arena_need + 2 * stage_need + slack;
    budget_.begin_pool();
    struct PoolDrain { VramBudget & b; ~PoolDrain() { b.drain_pool(); } } pool_guard{budget_};
    if (budget_.free() < total_need) {
        const size_t deficit = total_need - budget_.free() + (32ull << 20);
        const double tl0 = now_ms();
        const size_t lent = cache_.lend(deficit, pf_lent_, st_);
        budget_.sync();
        if (lent > 0 && opt_.verbose)
            fprintf(stderr, "bnk: GPU %d elastic prefill (G=%d): lent %.2f GiB from expert cache in %.0f ms (%.2f GiB free)\n",
                    dev_, G_use, lent / 1073741824.0, now_ms() - tl0, budget_.free() / 1073741824.0);
    }
    try {
        p.arena_b.ensure(arena_need);
        pf_carve(carve_N, G_use, p.arena_b.as<uint8_t>());
        for (int i = 0; i < 2; ++i) {
            p.stage_b[i].ensure(stage_need);
            p.stage[i] = p.stage_b[i].as<uint8_t>();
        }
        p.stage_bytes = p.stage_b[0].mapped();
        pf_p2p_pending_ = false;
        pf_on_ = true;
    } catch (...) {
        pf_on_ = true;
        pf_release();
        throw;
    }
}

void DsEngine::pf_release() {
    if (!pf_elastic_ || !pf_on_) return;
    DeviceScope ds(dev_);
    auto & p = pf_;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    if (p.copy) CUDA_CHECK(cudaStreamSynchronize(p.copy));
    budget_.begin_pool();
    struct PoolDrain { VramBudget & b; ~PoolDrain() { b.drain_pool(); } } pool_guard{budget_};
    p.arena_b.shrink_to(0);
    for (int i = 0; i < 2; ++i) p.stage_b[i].shrink_to(0);
    p.stage_bytes = 0;
    pf_p2p_pending_ = false;
    cache_.restore_lent(pf_lent_, st_);
    pf_on_ = false;
}

void DsEngine::pf_send_p2p() {
    if (!pf_p2p_pending_ || !next_ || !next_->pf_p2p_) return;
    pf_p2p_pending_ = false;
    DeviceScope ds(dev_);
    const DsConfig & c = model_.ds;
    const size_t N = (size_t) pf_p2p_N_, HC = (size_t) c.hc_dim();
    CUDA_CHECK(cudaMemcpyPeerAsync(next_->pf_.res.p, next_->dev_, pf_.res.p, dev_, N * HC * 4, st_));
    CUDA_CHECK(cudaMemcpyPeerAsync(next_->pf_.pre_a.p, next_->dev_, pf_p2p_pre_, dev_, N * (size_t) c.hc * 4, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void DsEngine::prefill_alloc(int N, int G) {
    const DsConfig & c = model_.ds;
    const int E = c.n_embd, H = c.n_head, D = c.head_dim, QL = c.q_lora, OG = c.o_groups, OL = c.o_lora;
    const int Fx = c.n_ff, k = c.n_used, NE = c.n_expert;
    const int NG = N * G, P = NG * k;
    auto & p = pf_;
    p.n_chunks_max = G;
    if (kv_bnkv()) {
        p.bnkv_stage_rows = std::min(opt_.max_ctx, 65536);
        p.bnkv_stage_ckc.alloc((size_t) p.bnkv_stage_rows * D);
        p.bnkv_staged_ks = -1;
        p.bnkv_staged_rows = 0;
        p.bnkv_staged_seq = nullptr;
    }
    // the indexer's scores for a piece of the chunk at a time: at most ~128 MiB
    p.score_rows = std::max(1, std::min(N, (int) ((128u << 20) / (lds_ * 4))));
    p.n_sub = (N + p.score_rows - 1) / p.score_rows;
    p.pos.alloc((size_t) G * p.n_sub + 1);
    p.tok.alloc(N);
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_par, (size_t) G * sizeof(WinParams), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc((void **) &p.d_par, (size_t) G * sizeof(WinParams)));
    int n_eg = 0;
    for (int il : c.engram_layers) n_eg += pf_owns(il);
    if (n_eg) {
        p.eg_rows_per_layer = (size_t) NG * c.eg_cols() * model_.engram_tab[0]->row_bytes();
        CUDA_CHECK(cudaHostAlloc((void **) &p.eg_rows, p.eg_rows_per_layer * c.engram_layers.size(), cudaHostAllocMapped));
        p.eg_rows_slot[0] = p.eg_rows;
        bool has_downstream_eg = false;
        for (int il : c.engram_layers) if (pf_owns(il) && il > 4) has_downstream_eg = true;
        if (has_downstream_eg && !first()) {
            CUDA_CHECK(cudaHostAlloc((void **) &p.eg_rows_slot[1], p.eg_rows_per_layer * c.engram_layers.size(), cudaHostAllocMapped));
            p.eg_pre_worker[0] = std::make_unique<Worker>();
            p.eg_pre_worker[1] = std::make_unique<Worker>();
        }
    }
    // Reserve the entire group-sized + Phase A/B scratch arena as ONE elastic 16 MiB bulk VMM slab.
    // When pf_elastic_ is enabled, 0 bytes stay mapped during decode -> +2.1-3.0 GiB/GPU for ExpertCache!
    p.arena_max_bytes = vmem_round(pf_carve(N, G, nullptr));
    p.arena_b.reserve(p.arena_max_bytes, &budget_, "prefill arena", false, vmem_bulk_piece());
    if (!pf_elastic_) {
        p.arena_b.ensure(p.arena_max_bytes);
        pf_carve(N, G, p.arena_b.as<uint8_t>());
    }
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_ids, (size_t) P * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_ids2, (size_t) P * 4, cudaHostAllocDefault));
    // the host side of the expert tables and the CPU answer: mapped, read by kernels (not copy-engine transfers: those
    // would queue behind the expert prefetch and stall the compute stream, see ds_copy_from_host)
    const size_t P16 = ((size_t) P * 4 + 15) / 16 * 16;
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_perm, P16, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_inv, P16, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_w, (size_t) P * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_x, (size_t) NG * E * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_cpu, (size_t) NG * E * 4, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_cpu_map, (size_t) NG * 4, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_cpu_tok, (size_t) NG * 4, cudaHostAllocMapped));
    p.max_blocks = P / kTcTile + NE + 1;
    p.items_bytes = ((size_t) NE * sizeof(TcItem) + (size_t) p.max_blocks * sizeof(TcBlock) + 15) / 16 * 16;
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_items, p.items_bytes, cudaHostAllocMapped));
    p.items.alloc(p.items_bytes);
    CUDA_CHECK(cudaHostGetDevicePointer((void **) &p.d_h_perm, p.h_perm, 0));
    CUDA_CHECK(cudaHostGetDevicePointer((void **) &p.d_h_inv, p.h_inv, 0));
    CUDA_CHECK(cudaHostGetDevicePointer((void **) &p.d_h_cpu, p.h_cpu, 0));
    CUDA_CHECK(cudaHostGetDevicePointer((void **) &p.d_h_cpu_map, p.h_cpu_map, 0));
    CUDA_CHECK(cudaHostGetDevicePointer((void **) &p.d_h_cpu_tok, p.h_cpu_tok, 0));
    CUDA_CHECK(cudaHostGetDevicePointer((void **) &p.d_h_items, p.h_items, 0));
    p.stage_idx.assign(NE, -1);
    p.stage_buf.assign(NE, 0);
    CUDA_CHECK(cudaStreamCreateWithFlags(&p.copy, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&p.copied[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&p.used[i], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&p.xready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_ep_xg, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_ep_done, cudaEventDisableTiming));
    for (int i = 0; i < kPfWaves; ++i) {
        CUDA_CHECK(cudaEventCreate(&p.wt0[i]));
        CUDA_CHECK(cudaEventCreate(&p.wt1[i]));
    }
    // GEMM workspace: cap to 80 MiB FP16 (40M elems) — Gemm::run_h automatically row-slices larger matrices
    // (like eg_wkv on Engram layers, saving ~220 MiB VRAM on GPUs 0 & 1 for extra resident experts!).
    size_t maxw = 0;
    for (int il = help_elastic_ ? l0_ : pf_l0(); il < l1_; ++il) {   // (an elastic helper's larger weights go by row ranges)
        const DsLayer & L = model_.layers[il];
        for (const QMat * m : {&L.q_a, &L.q_b, &L.kv, &L.o_a, &L.o_b, &L.sh_gu, &L.sh_gate, &L.sh_up, &L.sh_down, &L.eg_wkv, &L.comp_kv,
                               &L.comp_gate, &L.idx_q_b, &L.idx_proj})
            if (m->valid() || m->rows > 0) maxw = std::max(maxw, (size_t) m->rows * m->cols);
        maxw = std::max(maxw, (size_t) OG * OL * (H * D / OG));
    }
    const size_t min_oa = (size_t) OG * OL * (H * D / OG);
    maxw = std::max(min_oa, std::min<size_t>(maxw, 40ull << 20));
    const int64_t maxk = std::max<int64_t>({(int64_t) E, (int64_t) QL, (int64_t) H * D / OG, (int64_t) OG * OL, (int64_t) Fx,
                                            (int64_t) c.eg_cols() * c.eg_dim});
    gemm_.init(st_, maxw, (size_t) N * maxk);
    pf_pcie_us_mb_ = env_double("BNK_PCIE_US_PER_MB", opt_.pcie_us_per_mb);
}

// the group's Engram table rows of one Engram layer for tokens [t0, t1) of the group:
// Deduplicates repeated n-gram rows (~48% duplicates on real code/text!) and sorts unique rows in file-offset order
// before issuing parallel MADV_WILLNEED + copies, then scatters duplicate slots in RAM — halving NVMe IOPS & syscalls!
void DsEngine::pf_engram_gather_into(const std::vector<int32_t> & hist, int pos0, int e, int t0, int t1,
                                     uint8_t * dst_base, int max_th_cap) {
    const DsConfig & c = model_.ds;
    auto & p = pf_;
    if (!dst_base) return;
    const double tg = now_ms();
    const int cols = c.eg_cols();
    const TensorRef & tab = *model_.engram_tab[e];
    const size_t rb = tab.row_bytes();
    uint8_t * dst = dst_base + e * p.eg_rows_per_layer;
    static const bool willneed = env_int("BNK_DS_EG_WILLNEED", 1) != 0;
    const long page = sysconf(_SC_PAGESIZE);
    const int n = t1 - t0;
    if (n <= 0) return;

    // 1. Compute all (row, slot) pairs and sort by row index (file offset) to deduplicate & sweep monotonically
    struct Item { uint64_t row; uint32_t slot; };
    const size_t total = (size_t) n * cols;
    std::vector<Item> items(total);
    {
        uint64_t rows[64];
        size_t idx = 0;
        for (int t = t0; t < t1; ++t) {
            engram_hash(e, hist, pos0 + t, rows);
            const uint32_t base_slot = (uint32_t) t * (uint32_t) cols;
            for (int col = 0; col < cols; ++col)
                items[idx++] = Item{rows[col], base_slot + (uint32_t) col};
        }
    }
    std::sort(items.begin(), items.end(), [](const Item & a, const Item & b) { return a.row < b.row; });

    // 2. Build compact unique-run list [run_beg[u] .. run_beg[u+1]) sharing the exact same Engram row
    std::vector<uint32_t> run_beg;
    run_beg.reserve(total / 2 + 2);
    for (size_t i = 0; i < total; ) {
        run_beg.push_back((uint32_t) i);
        const uint64_t r = items[i].row;
        while (i < total && items[i].row == r) ++i;
    }
    const size_t n_uniq = run_beg.size();
    run_beg.push_back((uint32_t) total);

    // 3. Parallel sorted read of unique rows only (with MADV_WILLNEED lookahead) + in-RAM scatter for duplicates
    auto part = [&](size_t u0, size_t u1) {
        constexpr size_t kAhead = 64;
        size_t advised = u0;
        auto adv_to = [&](size_t lim) {
            if (!willneed) return;
            for (; advised < lim && advised < u1; ++advised) {
                const uint64_t r = items[run_beg[advised]].row;
                const uintptr_t addr = (uintptr_t) (tab.data + r * rb), a0 = addr & ~(uintptr_t) (page - 1);
                madvise((void *) a0, (size_t) (addr - a0) + rb, MADV_WILLNEED);
            }
        };
        adv_to(u0 + kAhead);
        for (size_t u = u0; u < u1; ++u) {
            if (u + kAhead > advised) adv_to(u + kAhead);
            const uint32_t i0 = run_beg[u], i1 = run_beg[u + 1];
            const uint64_t r = items[i0].row;
            uint8_t * first_dst = dst + (size_t) items[i0].slot * rb;
            memcpy(first_dst, tab.data + r * rb, rb);
            for (uint32_t k = i0 + 1; k < i1; ++k)
                memcpy(dst + (size_t) items[k].slot * rb, first_dst, rb);
        }
    };
    static const int max_th = env_int("BNK_DS_EG_THREADS", 32);
    const int eff_max = max_th_cap > 0 ? std::min(max_th, max_th_cap) : max_th;
    const int nth = std::max(1, std::min<int>(eff_max, (int) (n_uniq / 128)));
    if (nth == 1) part(0, n_uniq);
    else {
        std::vector<std::thread> th;
        for (int i = 0; i < nth; ++i) th.emplace_back(part, n_uniq * i / nth, n_uniq * (i + 1) / nth);
        for (auto & t : th) t.join();
    }
    std::lock_guard<std::mutex> lk(head_->stats_mu_);
    head_->times.ple_ms += now_ms() - tg;
    pf_eg_ms_ += now_ms() - tg;   // (overlapped with the GPU work of the layers before)
}

void DsEngine::pf_engram_gather(int N, int e, int t0, int t1) {
    pf_engram_gather_into(cur_->history, pos() - N, e, t0, t1, pf_.eg_rows_slot[0]);
}

void DsEngine::pf_engram_pregather_start(int pos0, int N, int buf) {
    auto & p = pf_;
    static const bool pre_on = env_int("BNK_DS_EG_PREGATHER", 1) != 0;
    if (!pre_on || !p.eg_pre_worker[buf] || !p.eg_rows_slot[buf] || !head_->pf_.eg_hist_ref) return;
    const DsConfig & c = model_.ds;
    const std::vector<int32_t> * hist = head_->pf_.eg_hist_ref;
    if (pos0 < 0 || (size_t) (pos0 + N) > hist->size()) return;
    std::vector<int> egs;
    for (size_t e = 0; e < c.engram_layers.size(); ++e)
        if (pf_owns(c.engram_layers[e]) && c.engram_layers[e] > 4) egs.push_back((int) e);
    if (egs.empty()) return;
    p.eg_pre_pos0[buf] = -1;
    p.eg_pre_N[buf] = 0;
    // Cap background pre-gather to 4 threads so it finishes in ~250 ms (inside Stage 1's ~3300 ms window)
    // without competing against the 24-core CPU MoE pool!
    static const int pre_th = std::max(1, env_int("BNK_DS_EG_PRE_THREADS", 4));
    p.eg_pre_worker[buf]->post([this, hist, pos0, N, buf, egs = std::move(egs)]() {
        for (int e : egs) pf_engram_gather_into(*hist, pos0, e, 0, N, pf_.eg_rows_slot[buf], pre_th);
        pf_.eg_pre_pos0[buf] = pos0;
        pf_.eg_pre_N[buf] = N;
    });
}

// ------------------------------------------------------------------------------------------------ a chunk's layer
void DsEngine::pf_engram(int il, int c_, int N) {
    const DsConfig & c = model_.ds;
    const DsLayer & L = model_.layers[il];
    const int e = c.engram_index(il), E = c.n_embd;
    auto & p = pf_;
    const TensorRef & tab = *model_.engram_tab[e];
    const size_t o = (size_t) c_ * pf_max_;
    const int64_t rows = (int64_t) N * c.eg_cols(), D = (int64_t) c.eg_cols() * c.eg_dim;
    uint8_t * eg_base = p.eg_rows_slot[p.eg_active_buf] ? p.eg_rows_slot[p.eg_active_buf] : p.eg_rows;
    QMat rm{eg_base + e * p.eg_rows_per_layer + o * c.eg_cols() * tab.row_bytes(), (int) tab.type, rows, tab.ne[0], tab.row_bytes()};
    dequant_rows(rm, 0, rows, p.eg_emb, st_);
    gemm_.run(L.eg_wkv, p.eg_emb, D, N, p.eg_kv, (int64_t) (c.hc + 1) * E);
    ds_engram_gate(p.res.p + o * c.hc_dim(), p.eg_kv, (int64_t) (c.hc + 1) * E, p.eg_kv.p + (size_t) c.hc * E, (int64_t) (c.hc + 1) * E,
                   F(L.eg_gate), N, c.hc, E, c.eps, st_, p.vl_on ? p.vl.p + o : nullptr);
}

// attention of chunk c_ (N rows at position pos0) from p.xnc into p.out
void DsEngine::pf_attn(int il, int c_, int N, int pos0, int chunk_trim, int swa_lo, bool skip_compress) {
    const DsConfig & c = model_.ds;
    const DsLayer & L = model_.layers[il];
    const int E = c.n_embd, H = c.n_head, D = c.head_dim, QL = c.q_lora, R = c.n_rot, IH = c.idx_heads, ID = c.idx_dim;
    const int ratio = c.ratio[il];
    const bool src = c.is_kv_src(il) && !skip_compress, isrc = c.is_idx_src(il);
    auto & p = pf_;
    const int origin = std::max({0, pos0 - c.window, swa_lo});
    const int * d_pos0 = &p.d_par[c_].pos0;
    // every projection of the layer input first (Gemm::run converts its own input into the same fp16 workspace)
    f32_to_f16(p.xnc, gemm_.xbuf(), (int64_t) N * E, st_);
    gemm_.run_h(L.q_a, gemm_.xbuf(), E, N, p.qr, QL);
    gemm_.run_h(L.kv, gemm_.xbuf(), E, N, p.kvr, D);
    if (src) {
        gemm_.run_h(L.comp_kv, gemm_.xbuf(), E, N, p.ckv, D);
        if (ratio > 1) gemm_.run_h(L.comp_gate, gemm_.xbuf(), E, N, p.sc, D);
    }
    if (isrc) gemm_.run_h(L.idx_proj, gemm_.xbuf(), E, N, p.iw, IH);
    // then those of the normalized Q latent
    rmsnorm_rows(p.qr, F(L.q_a_norm), p.qrn, N, QL, QL, QL, c.eps, st_);
    gemm_.run(L.q_b, p.qrn, QL, N, p.q, (int64_t) H * D);
    if (isrc) gemm_.run(L.idx_q_b, p.qrn, QL, N, p.iq, (int64_t) IH * ID);
    ds_rope_heads(p.q, N, H, D, R, d_pos0, rope_of(il), st_);
    // the window keys of the chunk in a linear buffer (the ring holds 136 slots): the positions before the chunk
    // from the ring first, then the chunk's own rows
    if (pos0 > origin) ds_ring_read(cur_->ring[il], origin, p.kwin, origin, pos0, D, st_);
    ds_kv_prep(p.kvr, F(L.kv_norm), p.kwin, N, D, R, d_pos0, rope_of(il), c.eps, st_, origin);
    if (src) {
        if (kv_bnkv())
            ds_compress_bnkv(p.ckv, ratio > 1 ? p.sc.p : nullptr, cur_->st_kv[il], cur_->st_sc[il], F(L.comp_norm),
                             (const half *) L.idx_k.data, F(L.idx_k_norm), cur_->ckc_q4[il], cur_->ckc_sc[il],
                             cur_->ckc_host_dev[il], cur_->ikc[il], N, ratio, D, ID, R, d_pos0, rope_comp_, c.eps, st_,
                             cur_->ckc_cache_tag[il].p, cur_->ckc_qh[il].p, ds_bnkv_zh_mode(kv_mode()));
        else
            ds_compress(p.ckv, ratio > 1 ? p.sc.p : nullptr, cur_->st_kv[il], cur_->st_sc[il], F(L.comp_norm), (const half *) L.idx_k.data,
                        F(L.idx_k_norm), cur_->ckc[il], cur_->ikc[il], N, ratio, D, ID, R, d_pos0, rope_comp_, c.eps, st_);
        ds_compress_commit(p.ckv, ratio > 1 ? p.sc.p : nullptr, cur_->st_kv[il], cur_->st_sc[il], N, ratio, D, d_pos0, st_);
    }
    const float scale = 1.f / sqrtf((float) D);
    if (ratio) {
        const int ks = c.kv_src[il];
        if (isrc) {
            ds_rope_heads(p.iq, N, IH, ID, R, d_pos0, rope_comp_, st_);
            static const bool compact_idx = env_int("BNK_DS_INDEX_COMPACT", 1) != 0;
            const bool use_compact = compact_idx && c.cand_src >= 0 && c.cand_blocks > 0 && c.cand_bs > 0 && p.cand_ids.p != nullptr;
            for (int r0 = 0, j = 0; r0 < N; r0 += p.score_rows, ++j) {
                const int n = std::min(p.score_rows, N - r0);
                // Prefill is eager, so only launch keys visible to this tile's last row.
                const int n_max = (pos0 + r0 + n) / ratio;
                const int * pj = p.pos.p + c_ * p.n_sub + j;
                const size_t row = (size_t) c_ * pf_max_ + chunk_trim + r0;   // the chunk's rows in the group-sized buffers
                if (use_compact && il > c.cand_src) {
                    const int64_t lds_c = (int64_t) c.cand_blocks * c.cand_bs;
                    ds_index_scores_cand_compact(p.iq.p + (size_t) r0 * IH * ID, cur_->ikc[ks], p.iw.p + (size_t) r0 * IH,
                                                 p.scores, lds_c, n, IH, ID, ratio, c.cand_bs, c.cand_blocks, pj,
                                                 p.cand_ids.p + row * c.cand_blocks, p.cand_cnt.p + row, st_);
                    ds_topk_select_cand_compact(p.scores, lds_c, n, ratio, c.cand_bs, c.cand_blocks, c.idx_topk, pj,
                                                p.cand_ids.p + row * c.cand_blocks, p.cand_cnt.p + row,
                                                p.idx.p + row * c.idx_topk, st_);
                    continue;
                }
                const uint32_t * cand = !use_compact && c.cand_src >= 0 && il > c.cand_src ? p.cand.p + row * ds_candidate_words(n_blocks_max_) : nullptr;
                static const bool sparse_scores = env_int("BNK_DS_INDEX_MASK_SCORES", 0) != 0;
                const bool can_prune = (int64_t) n_max > (int64_t) c.cand_blocks * c.cand_bs;
                static const bool tc_scores = env_int("BNK_DS_INDEX_TC", 0) != 0;
                static const bool tc_cand = env_int("BNK_DS_INDEX_TC_CAND", 1) != 0;
                static const int tc_cand_max = env_int("BNK_DS_INDEX_TC_CAND_MAX", 160000);
                // The output projection has not started, so its buffer can hold head dots or compact block lists.
                // - Unmasked (Layer 2) or cand with n_max <= 160K: TC dense (3.1 ms at 64K vs 9.9 ms masked).
                // - cand with n_max > 160K (second half of 256K): compact8 (8.8 ms vs 13.2 ms TC vs 15.3 ms masked).
                const int cap_c8 = std::min(c.cand_blocks, (n_max + 7) / 8);
                const bool use_compact8 = sparse_scores && cand && can_prune && c.cand_bs == 8 &&
                                          (!tc_scores || !tc_cand || n_max > tc_cand_max) &&
                                          cap_c8 > 0 && p.out.n >= (size_t) n * (cap_c8 + 1);
                const bool tc_shape = !use_compact8 && tc_scores && (!cand || tc_cand) && n >= 16 && n_max >= 2048 &&
                                      (int64_t) IH * ID <= E;
                const int tc_tile = tc_shape ? (int) std::min<size_t>(kDsIndexTcKeyTile, p.out.n / ((size_t) n * IH)) / 128 * 128 : 0;
                if (use_compact8) {
                    int * c_blocks = (int *) p.out.p;
                    int * c_counts = c_blocks + (size_t) n * cap_c8;
                    ds_index_scores_compact8(p.iq.p + (size_t) r0 * IH * ID, cur_->ikc[ks], p.iw.p + (size_t) r0 * IH,
                                             p.scores, n, IH, ratio, n_max, lds_, pj, cand, cap_c8, c_blocks, c_counts, st_);
                } else if (tc_tile)
                    ds_index_scores_tc(gemm_, p.iq.p + (size_t) r0 * IH * ID, cur_->ikc[ks], p.iw.p + (size_t) r0 * IH,
                                       p.scores, n, IH, ID, ratio, pos0 + r0, n_max, lds_, tc_tile, gemm_.xbuf(), p.out, st_);
                else
                    ds_index_scores(p.iq.p + (size_t) r0 * IH * ID, cur_->ikc[ks], p.iw.p + (size_t) r0 * IH, p.scores, n, IH, ID, ratio, n_max,
                                    lds_, pj, st_, sparse_scores && can_prune ? cand : nullptr, c.cand_bs);
                if (il == c.cand_src) {
                    if (use_compact)
                        ds_cand_blocks_compact(p.scores, lds_, n, ratio, c.cand_bs, c.cand_blocks, (n_max + c.cand_bs - 1) / c.cand_bs, pj,
                                               p.cand_scratch, p.cand_ids.p + row * c.cand_blocks, p.cand_cnt.p + row, st_);
                    else
                        ds_cand_blocks(p.scores, lds_, n, ratio, c.cand_bs, c.cand_blocks, (n_max + c.cand_bs - 1) / c.cand_bs, pj,
                                       p.cand_scratch, p.cand.p + row * ds_candidate_words(n_blocks_max_), st_);
                }
                ds_topk_select(p.scores, lds_, n, ratio, c.idx_topk, pj, cand, c.cand_bs, p.idx.p + row * c.idx_topk, st_);
            }
        }
        if (kv_bnkv()) {
            const int n_rows = (pos0 + N) / ratio;
            if (n_rows <= p.bnkv_stage_rows) {
                const bool same = (p.bnkv_staged_ks == ks && p.bnkv_staged_seq == cur_);
                int from_row = 0;
                if (same) {
                    from_row = (il == ks && !skip_compress) ? std::min(p.bnkv_staged_rows, pos0 / ratio) : p.bnkv_staged_rows;
                }
                if (n_rows > from_row) {
                    if (kv_bnkv_zh()) {
                        ds_bnkv6_dequant_to_f16(cur_->ckc_q4[ks].p, cur_->ckc_qh[ks].p, cur_->ckc_sc[ks].p, from_row,
                                                n_rows - from_row, p.bnkv_stage_ckc.p + (size_t) from_row * D, st_,
                                                ds_bnkv_zh_mode(kv_mode()));
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(p.bnkv_stage_ckc.p + (size_t) from_row * D,
                                                   cur_->ckc_host[ks] + (size_t) from_row * D,
                                                   (size_t) (n_rows - from_row) * D * sizeof(half),
                                                   cudaMemcpyHostToDevice, st_));
                    }
                }
                p.bnkv_staged_ks = ks;
                p.bnkv_staged_seq = cur_;
                p.bnkv_staged_rows = same ? std::max(p.bnkv_staged_rows, n_rows) : n_rows;
                ds_attention(p.q, p.kwin, p.bnkv_stage_ckc.p,
                             p.idx.p + ((size_t) c_ * pf_max_ + chunk_trim) * c.idx_topk, c.idx_topk, F(L.sinks),
                             p.attn_o, N, H, D, c.window, R, d_pos0, rope_of(il), scale, st_, origin,
                             nullptr, nullptr, nullptr, 0, swa_lo);
            } else {
                ds_attention_bnkv(p.q, p.kwin, cur_->ckc_q4[ks].p, cur_->ckc_sc[ks].p, cur_->ckc_host_dev[ks],
                                  p.idx.p + ((size_t) c_ * pf_max_ + chunk_trim) * c.idx_topk, c.idx_topk, F(L.sinks),
                                  p.attn_o, N, H, D, c.window, R, d_pos0, rope_of(il), scale, st_, origin,
                                  DsBnkvCache{}, nullptr, 0, cur_->ckc_qh[ks].p, ds_bnkv_zh_mode(kv_mode()), swa_lo);
            }
        } else {
            ds_attention(p.q, p.kwin, cur_->ckc[ks].p,
                         p.idx.p + ((size_t) c_ * pf_max_ + chunk_trim) * c.idx_topk, c.idx_topk, F(L.sinks), p.attn_o,
                         N, H, D, c.window, R, d_pos0, rope_of(il), scale, st_, origin,
                         nullptr, nullptr, nullptr, 0, swa_lo);
        }
    } else {
        ds_attention(p.q, p.kwin, nullptr, nullptr, 0, F(L.sinks), p.attn_o, N, H, D, c.window, R, d_pos0, rope_of(il), scale, st_,
                     origin, nullptr, nullptr, nullptr, 0, swa_lo);
    }
    // the ring takes the chunk's last positions for the chunks and decode windows that follow
    ds_ring_fill(p.kwin, origin, cur_->ring[il], std::max(pos0, pos0 + N - kDsRing), pos0 + N, D, st_);
    const int OG = c.o_groups, GW = H * D / OG, OL = c.o_lora;
    // p.q is dead after attention and holds N * H * D floats (2x the FP16 scratch needed for project_groups).
    if ((size_t) L.o_a.rows * (size_t) L.o_a.cols <= gemm_.wcap() && L.o_a.rows == (int64_t) OG * OL && L.o_a.cols == GW) {
        gemm_.project_groups(L.o_a, p.attn_o.p, N, OG, p.oa.p, (half *) p.q.p);
    } else {
        for (int g = 0; g < OG; ++g)
            gemm_.run(qmat_rows(L.o_a, (int64_t) g * OL, OL), p.attn_o.p + (size_t) g * GW, (int64_t) H * D, N,
                      p.oa.p + (size_t) g * OL, (int64_t) OG * OL);
    }
    gemm_.run(L.o_b, p.oa, (int64_t) OG * OL, N, p.out, E);
    const float ablit_a = cur_->ablit_alpha;
    if (ablit_a != 0.f && ablit_has_layer(il)) {
        if (!ablit_info_.loaded) throw std::runtime_error("abliteration vector is not loaded");
        project_out_rows(p.out, ablit_vec_for(il), N, E, ablit_a, st_);
    }
}

// a skipped row's work at the skip layer (chunk c_ from p.xnc): its compressed KV and index keys, which the layers
// after it read for every earlier position; nothing of its attention or FFN
void DsEngine::pf_kv_only(int il, int c_, int N) {
    const DsConfig & c = model_.ds;
    const DsLayer & L = model_.layers[il];
    const int E = c.n_embd, D = c.head_dim, ID = c.idx_dim, R = c.n_rot, ratio = c.ratio[il];
    auto & p = pf_;
    const int * d_pos0 = &p.d_par[c_].pos0;
    f32_to_f16(p.xnc, gemm_.xbuf(), (int64_t) N * E, st_);
    gemm_.run_h(L.comp_kv, gemm_.xbuf(), E, N, p.ckv, D);
    if (ratio > 1) gemm_.run_h(L.comp_gate, gemm_.xbuf(), E, N, p.sc, D);
    if (kv_bnkv())
        ds_compress_bnkv(p.ckv, ratio > 1 ? p.sc.p : nullptr, cur_->st_kv[il], cur_->st_sc[il], F(L.comp_norm),
                         (const half *) L.idx_k.data, F(L.idx_k_norm), cur_->ckc_q4[il], cur_->ckc_sc[il],
                         cur_->ckc_host_dev[il], cur_->ikc[il], N, ratio, D, ID, R, d_pos0, rope_comp_, c.eps, st_,
                         cur_->ckc_cache_tag[il].p, cur_->ckc_qh[il].p, ds_bnkv_zh_mode(kv_mode()));
    else
        ds_compress(p.ckv, ratio > 1 ? p.sc.p : nullptr, cur_->st_kv[il], cur_->st_sc[il], F(L.comp_norm), (const half *) L.idx_k.data,
                    F(L.idx_k_norm), cur_->ckc[il], cur_->ikc[il], N, ratio, D, ID, R, d_pos0, rope_comp_, c.eps, st_);
    ds_compress_commit(p.ckv, ratio > 1 ? p.sc.p : nullptr, cur_->st_kv[il], cur_->st_sc[il], N, ratio, D, d_pos0, st_);
}

// The shared expert over an interval of the prompt group.
void DsEngine::pf_shared(int il, int row0, int N) {
    const DsConfig & c = model_.ds;
    const DsLayer & L = model_.layers[il];
    const int E = c.n_embd, Fx = c.n_ff;
    auto & p = pf_;
    const size_t o = (size_t) row0;
    f32_to_f16(p.xn.p + o * E, gemm_.xbuf(), (int64_t) N * E, st_);
    if (L.sh_gu.valid()) gemm_.run_h(L.sh_gu, gemm_.xbuf(), E, N, p.sg, 2 * Fx);
    else {
        gemm_.run_h(L.sh_gate, gemm_.xbuf(), E, N, p.sg, 2 * Fx);
        gemm_.run_h(L.sh_up, gemm_.xbuf(), E, N, p.sg.p + Fx, 2 * Fx);
    }
    ds_silu_mul_clamp(p.sg, p.sh, N, Fx, c.swiglu_limit, st_);
    gemm_.run(L.sh_down, p.sh, Fx, N, p.shared.p + o * E, E);
    const float ablit_a = cur_->ablit_alpha;
    if (ablit_a != 0.f && ablit_has_layer(il)) {
        if (!ablit_info_.loaded) throw std::runtime_error("abliteration vector is not loaded");
        project_out_rows(p.shared.p + o * E, ablit_vec_for(il), N, E, ablit_a, st_);
    }
}

// ------------------------------------------------------------------------------------------------ the experts
// the cost model's constants from the last layer's measurements (after the router sync: every timed copy is done)
void DsEngine::pf_update_costs() {
    auto & p = pf_;
    if (p.n_timed > 0 && p.timed_mb > 0) {
        double ms = 0;
        bool ok = true;
        for (int i = 0; i < p.n_timed && ok; ++i) {
            float f = 0;
            if (cudaEventElapsedTime(&f, p.wt0[i], p.wt1[i]) == cudaSuccess) ms += f;
            else { cudaGetLastError(); ok = false; }
        }
        if (ok && ms > 0) {
            const double us_mb = ms * 1000.0 / p.timed_mb;
            pf_pcie_us_mb_ = pf_pcie_us_mb_ <= 0 ? us_mb : 0.7 * pf_pcie_us_mb_ + 0.3 * us_mb;
        }
    }
    p.n_timed = 0;
    p.timed_mb = 0;
    if (p.cpu_pred_ms > 0 && p.cpu_meas_ms > 0) {
        const double r = p.cpu_meas_ms / p.cpu_pred_ms;
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        head_->pf_cpu_scale_ = 0.7 * head_->pf_cpu_scale_ + 0.3 * r * head_->pf_cpu_scale_;
        head_->pf_cpu_scale_ = std::min(100.0, std::max(0.01, head_->pf_cpu_scale_));
    }
    p.cpu_pred_ms = p.cpu_meas_ms = 0;
}

// The first waves of layer il's non-resident experts into up to nbuf staging buffers, in the given order, during the
// layer before (the copy engine would otherwise idle through the attention phase). The order is the next layer's
// routing guessed from this layer's FFN input (its router applied one layer early: what the tokens would pick there,
// most-used first; nearly all of it is right for a long chunk), or the ranking for a group's first layer.
void DsEngine::pf_prefetch(int il, const std::vector<int> & r, int nbuf, bool ep_peer) {
    DeviceScope dsc(dev_);
    auto & p = pf_;
    p.pre_layer = -1;
    p.pre_list.clear();
    p.pre_bufs.clear();
    p.pre_pos.clear();
    if ((!ep_peer && !pf_owns(il)) || r.empty() || nbuf <= 0) return;
    const size_t blob = store_->blob_bytes(il);
    const size_t cap = blob ? p.stage_bytes / blob : 0;
    if (!cap) return;
    const bool borrowed = !ep_peer && is_pf_only(il);
    DsEngine * owner_st = borrowed ? owner_of(il) : nullptr;
    const MoeLayerDesc d_own = (!ep_peer && owns(il)) ? cache_.desc(il) : MoeLayerDesc{};
    const MoeLayerDesc dpeer = (borrowed && owner_st) ? owner_st->cache_.desc(il) : MoeLayerDesc{};
    const bool rlay_match = !ep_peer && store_->is_rlay(il) && (borrowed ? (dpeer.blob == blob) : (d_own.blob == blob));
    static const bool peer_pre = env_int("BNK_DS_PF_PEER_PREFETCH", 1) != 0;
    // Prefetch host store blobs, local lent R-layout blobs, and (on helper stages) owner-resident peer experts
    // directly during attention so helper GPUs don't stall waiting for 2-3 peer waves after routing!
    struct Src { int e; const uint8_t * ptr; int peer_dev; };
    std::vector<Src> srcs;
    srcs.reserve(std::min(r.size(), (size_t) nbuf * cap));
    for (int e : r) {
        if (srcs.size() >= (size_t) nbuf * cap) break;
        if (!ep_peer && owns(il) && cache_.is_resident_now(il, e)) continue;
        if (const uint8_t * hb = store_->blob(il, e)) {
            srcs.push_back({e, hb, -1});
        } else if (!ep_peer && owns(il) && rlay_match && cache_.lent_blob_pinned(il, e)) {
            srcs.push_back({e, cache_.lent_blob(il, e), -1});
        } else if (borrowed && peer_pre && rlay_match && owner_st) {
            if (owner_st->cache_.is_resident_now(il, e)) {
                const int sl = owner_st->cache_.slot_of(il, e);
                srcs.push_back({e, dpeer.base + (size_t) sl * dpeer.blob, owner_st->dev_});
            } else if (owner_st->cache_.lent_blob_pinned(il, e)) {
                srcs.push_back({e, owner_st->cache_.lent_blob(il, e), -1});
            }
        }
    }
    size_t at = 0;
    for (int w = 0; w < nbuf && at < srcs.size(); ++w) {
        const size_t n = std::min(cap, srcs.size() - at);
        if (!n) break;
        const int b = p.toggle;
        p.toggle ^= 1;
        CUDA_CHECK(cudaStreamWaitEvent(p.copy, p.used[b], 0));
        size_t n_host = 0, n_peer_w = 0;
        for (size_t i = 0; i < n; ++i) {
            const Src & s = srcs[at + i];
            uint8_t * dst = p.stage[b] + i * blob;
            if (s.peer_dev >= 0) {
                CUDA_CHECK(cudaMemcpyPeerAsync(dst, dev_, s.ptr, s.peer_dev, blob, p.copy));
                ++n_peer_w;
            } else {
                CUDA_CHECK(cudaMemcpyAsync(dst, s.ptr, blob, cudaMemcpyHostToDevice, p.copy));
                ++n_host;
            }
        }
        CUDA_CHECK(cudaEventRecord(p.copied[b], p.copy));
        for (size_t i = 0; i < n; ++i) {
            p.pre_list.push_back(srcs[at + i].e);
            p.pre_bufs.push_back((char) b);
            p.pre_pos.push_back((int) i);
        }
        at += n;
        const double host_mib = n_host * blob / 1048576.0;
        const double peer_mib = n_peer_w * blob / 1048576.0;
        g_prof.copy_mb += host_mib;
        g_prof.peer_mb += peer_mib;
        if (g_pf_prof) g_prof.prefetch_mb += host_mib + peer_mib;
        p.link_free = std::max(now_ms(), p.link_free) + n * (pf_pcie_us_mb_ * blob / 1e6 / 1000.0);
    }
    if (p.pre_list.empty()) return;
    p.pre_layer = il;
}

// a failed router GEMM: cuBLAS's status and the CUDA error behind it (an earlier kernel's fault surfaces here)
[[noreturn]] static void router_failed(cublasStatus_t st, int il, int N) {
    const cudaError_t e = cudaGetLastError();
    throw std::runtime_error("prefill: router GEMM failed at layer " + std::to_string(il) + ", " + std::to_string(N) + " rows: cuBLAS " +
                             cublasGetStatusString(st) + ", CUDA " + cudaGetErrorString(e));
}

// 3-GPU Expert-Parallel (EP3) peer execution for one layer's routed experts: pulls FP16 inputs + FP32 routing
// weights from the layer owner over P2P, streams this peer's share of non-resident experts over its own independent
// PCIe 3.0 x16 link into its double-buffered staging, runs exact Tensor Core MoE, and writes its exact FP32 partial
// sum into p.moe for the owner to reduce.
void DsEngine::pf_ep_peer_run(int il, int N, int k, int P, const MoeLayerDesc & ds, const int32_t * h_ids,
                              const std::vector<int> & cnt, const std::vector<char> & pre_me,
                              const std::vector<int> & my_nr, const half * owner_xg, const float * owner_w,
                              int owner_dev, cudaEvent_t ev_xg) {
    DeviceScope dsc(dev_);
    const DsConfig & c = model_.ds;
    const int E = c.n_embd, Fx = c.n_ff, NE = c.n_expert;
    auto & p = pf_;
    const size_t blob = store_->blob_bytes(il);
    const size_t cap = blob ? p.stage_bytes / blob : 0;

    // 1. Identify which experts belong to this peer (prefetched + assigned PCIe waves) and pack their offsets [0, P_local)
    std::vector<char> mine(NE, 0);
    for (int e = 0; e < NE; ++e) if (pre_me[e] && cnt[e]) mine[e] = 1;
    for (int e : my_nr) if (cnt[e]) mine[e] = 1;

    std::vector<int> off_me(NE + 1, 0);
    for (int e = 0; e < NE; ++e) off_me[e + 1] = off_me[e] + (mine[e] ? cnt[e] : 0);
    const int P_local = off_me[NE];
    if (P_local == 0) {
        // Still record ev_ep_done if called unexpectedly, though caller skips inactive peers
        CUDA_CHECK(cudaEventRecord(p.ev_ep_done, st_));
        return;
    }

    // Build peer-local perm [0..P_local) and inv [0..P) (pairs for other GPUs / CPU map to zero row P_local)
    std::vector<int> fill(off_me.begin(), off_me.end() - 1);
    for (int i = 0; i < P; ++i) {
        const int e = h_ids[i];
        if (mine[e]) {
            const int at = fill[e]++;
            p.h_perm[at] = i / k;
            p.h_inv[i] = at;
        } else {
            p.h_inv[i] = P_local;
        }
    }

    // Stage indices for prefetched + wave experts
    std::fill(p.stage_idx.begin(), p.stage_idx.end(), -1);
    if (p.pre_layer == il) {
        for (size_t i = 0; i < p.pre_list.size(); ++i) {
            const int e = p.pre_list[i];
            if (pre_me[e]) {
                p.stage_idx[e] = p.pre_pos[i];
                p.stage_buf[e] = p.pre_bufs[i];
            }
        }
    }
    std::vector<std::pair<size_t, size_t>> waves;
    std::vector<int> wave_buf;
    for (size_t i = 0; i < my_nr.size();) {
        waves.push_back({i, std::min(my_nr.size(), i + cap)});
        i = waves.back().second;
        wave_buf.push_back(p.toggle);
        p.toggle ^= 1;
        for (size_t j = waves.back().first; j < waves.back().second; ++j) {
            p.stage_idx[my_nr[j]] = (int) (j - waves.back().first);
            p.stage_buf[my_nr[j]] = (char) wave_buf.back();
        }
    }

    // 2. Pull FP16 inputs + FP32 routing weights from owner over P2P (waits for owner's f32_to_f16)
    CUDA_CHECK(cudaStreamWaitEvent(st_, ev_xg, 0));
    CUDA_CHECK(cudaMemcpyPeerAsync(p.xg.p, dev_, owner_xg, owner_dev, (size_t) N * E * sizeof(half), st_));
    CUDA_CHECK(cudaMemcpyPeerAsync(p.w.p, dev_, owner_w, owner_dev, (size_t) P * sizeof(float), st_));
    ds_copy_from_host(p.d_h_perm, p.perm.p, ((size_t) P_local * 4 + 15) / 16 * 16, st_);
    ds_copy_from_host(p.d_h_inv, p.inv.p, ((size_t) P * 4 + 15) / 16 * 16, st_);
    ds_zero_half(p.dd.p + (size_t) P_local * E, (size_t) E, st_);

    // 3. Build TcItems and mixed 64 / 32 / 16 TcBlocks
    TcItem * h_it = (TcItem *) p.h_items;
    TcBlock * h_bl = (TcBlock *) (h_it + NE);
    int n_it = 0, n_bl = 0;
    const bool has_narrow = (ds.gate_type == GGML_TYPE_IQ2_XXS || ds.gate_type == GGML_TYPE_IQ2_XS ||
                             ds.gate_type == GGML_TYPE_IQ2_S || ds.gate_type == GGML_TYPE_MXFP4) &&
                            (ds.down_type == GGML_TYPE_IQ2_XXS || ds.down_type == GGML_TYPE_IQ2_XS ||
                             ds.down_type == GGML_TYPE_IQ2_S || ds.down_type == GGML_TYPE_MXFP4) &&
                            (!getenv("BNK_DS_TC_NARROW") || atoi(getenv("BNK_DS_TC_NARROW")) != 0);
    const bool has_mid = (ds.gate_type == GGML_TYPE_MXFP4 && ds.down_type == GGML_TYPE_MXFP4) &&
                         (!getenv("BNK_DS_TC_MID") || atoi(getenv("BNK_DS_TC_MID")) != 0);
    struct Set { int bl64_0, nbl64; int bl32_0, nbl32; int bl16_0, nbl16; int buf; };
    std::vector<Set> sets;
    std::vector<TcBlock> b64, b32, b16;
    auto add_set = [&](auto && take, int buf) {
        b64.clear(); b32.clear(); b16.clear();
        for (int e = 0; e < NE; ++e) {
            if (!mine[e] || !take(e)) continue;
            const uint8_t * src = p.stage[(int) p.stage_buf[e]] + (size_t) p.stage_idx[e] * blob;
            const int it = n_it++;
            h_it[it] = TcItem{src, off_me[e], cnt[e], e};
            for (int t0 = 0; t0 < cnt[e];) {
                const int rem = cnt[e] - t0;
                if (has_narrow && rem <= kTcNarrowTile) {
                    b16.push_back(TcBlock{it, t0});
                    t0 += rem;
                } else if (has_mid && rem <= kTcMidTile) {
                    b32.push_back(TcBlock{it, t0});
                    t0 += rem;
                } else {
                    b64.push_back(TcBlock{it, t0});
                    t0 += kTcTile;
                }
            }
            g_prof.staged++;
        }
        Set s{n_bl, (int) b64.size(), 0, 0, 0, 0, buf};
        for (const auto & bk : b64) h_bl[n_bl++] = bk;
        s.bl32_0 = n_bl; s.nbl32 = (int) b32.size();
        for (const auto & bk : b32) h_bl[n_bl++] = bk;
        s.bl16_0 = n_bl; s.nbl16 = (int) b16.size();
        for (const auto & bk : b16) h_bl[n_bl++] = bk;
        sets.push_back(s);
    };
    if (p.pre_layer == il && !p.pre_bufs.empty()) {
        for (int b : {p.pre_bufs.front(), (char) (p.pre_bufs.front() ^ 1)})
            if (std::find(p.pre_bufs.begin(), p.pre_bufs.end(), (char) b) != p.pre_bufs.end())
                add_set([&](int e) { return pre_me[e] && p.stage_buf[e] == (char) b; }, b);
    }
    for (size_t w = 0; w < waves.size(); ++w) {
        std::vector<char> in(NE, 0);
        for (size_t j = waves[w].first; j < waves[w].second; ++j) in[my_nr[j]] = 1;
        add_set([&](int e) { return in[e] != 0; }, wave_buf[w]);
    }
    if (n_bl > p.max_blocks) throw std::runtime_error("prefill ep peer: too many expert blocks");
    const size_t copy_items_b = ((size_t) NE * sizeof(TcItem) + (size_t) n_bl * sizeof(TcBlock) + 15) / 16 * 16;
    ds_copy_from_host(p.d_h_items, p.items.p, copy_items_b, st_);
    const TcItem * d_it = (const TcItem *) p.items.p;
    const TcBlock * d_bl = (const TcBlock *) (d_it + NE);
    auto run_set = [&](const Set & s) {
        if (s.nbl64) {
            moe_tc_gu_tile(d_it, d_bl + s.bl64_0, s.nbl64, ds, p.xg, E, p.perm, p.hh, E, Fx, st_, kTcTile);
            moe_tc_down_tile(d_it, d_bl + s.bl64_0, s.nbl64, ds, p.hh, p.dd, E, Fx, st_, kTcTile);
        }
        if (s.nbl32) {
            moe_tc_gu_tile(d_it, d_bl + s.bl32_0, s.nbl32, ds, p.xg, E, p.perm, p.hh, E, Fx, st_, kTcMidTile);
            moe_tc_down_tile(d_it, d_bl + s.bl32_0, s.nbl32, ds, p.hh, p.dd, E, Fx, st_, kTcMidTile);
        }
        if (s.nbl16) {
            moe_tc_gu_tile(d_it, d_bl + s.bl16_0, s.nbl16, ds, p.xg, E, p.perm, p.hh, E, Fx, st_, kTcNarrowTile);
            moe_tc_down_tile(d_it, d_bl + s.bl16_0, s.nbl16, ds, p.hh, p.dd, E, Fx, st_, kTcNarrowTile);
        }
    };

    // 4. Execute prefetched waves
    const size_t n_fixed = sets.size() - waves.size();
    for (size_t si = 0; si < n_fixed; ++si) {
        const Set & s = sets[si];
        if (!s.nbl64 && !s.nbl32 && !s.nbl16) continue;
        CUDA_CHECK(cudaStreamWaitEvent(st_, p.copied[s.buf], 0));
        run_set(s);
        CUDA_CHECK(cudaEventRecord(p.used[s.buf], st_));
    }

    // 5. Execute PCIe waves over this peer's independent PCIe 3.0 x16 link
    const double t_pcie_me = pf_pcie_us_mb_ * blob / 1e6 / 1000.0;
    for (size_t w = 0; w < waves.size(); ++w) {
        const int b = wave_buf[w];
        CUDA_CHECK(cudaStreamWaitEvent(p.copy, p.used[b], 0));
        if (p.n_timed < kPfWaves) CUDA_CHECK(cudaEventRecord(p.wt0[p.n_timed], p.copy));
        for (size_t j = waves[w].first; j < waves[w].second; ++j) {
            const int e = my_nr[j];
            CUDA_CHECK(cudaMemcpyAsync(p.stage[b] + (size_t) p.stage_idx[e] * blob, store_->blob(il, e),
                                       blob, cudaMemcpyHostToDevice, p.copy));
        }
        if (p.n_timed < kPfWaves) {
            CUDA_CHECK(cudaEventRecord(p.wt1[p.n_timed], p.copy));
            p.timed_mb += (waves[w].second - waves[w].first) * blob / 1048576.0;
            ++p.n_timed;
        }
        g_prof.copy_mb += (waves[w].second - waves[w].first) * blob / 1048576.0;
        p.link_free = std::max(now_ms(), p.link_free) + (waves[w].second - waves[w].first) * t_pcie_me;
        CUDA_CHECK(cudaEventRecord(p.copied[b], p.copy));
        const Set & s = sets[n_fixed + w];
        CUDA_CHECK(cudaStreamWaitEvent(st_, p.copied[b], 0));
        run_set(s);
        CUDA_CHECK(cudaEventRecord(p.used[b], st_));
    }

    // 6. Gather this peer's exact FP32 partial sum into p.moe and signal the owner
    moe_gather_sum(p.dd, p.inv, p.w, N, k, E, nullptr, nullptr, nullptr, p.moe, st_);
    CUDA_CHECK(cudaEventRecord(p.ev_ep_done, st_));
}

void DsEngine::pf_moe(int il, int N, int row0) {
    const DsConfig & c = model_.ds;
    const DsLayer & L = model_.layers[il];
    const int E = c.n_embd, k = c.n_used, Fx = c.n_ff, NE = c.n_expert, P = N * k;
    auto & p = pf_;
    const float * xn = p.xn.p + (size_t) row0 * E;
    const uint8_t * vl_rows = p.vl.p + row0;
    double tp = now_ms();
    // routing in strict fp32 (near ties pick the experts; gemm_.handle() has CUBLAS_TENSOR_OP_MATH set)
    {
        const float one = 1.f, zero = 0.f;
        const cublasStatus_t st = cublasGemmEx(gemm_.handle(), CUBLAS_OP_T, CUBLAS_OP_N, NE, N, E,
                                               &one, F(L.router), CUDA_R_32F, E, xn, CUDA_R_32F, E,
                                               &zero, p.rlog, CUDA_R_32F, NE,
                                               CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) router_failed(st, il, N);
    }
    ds_route(p.rlog, F(L.probs_b), N, NE, k, c.route_scale, c.route_norm, p.ids, p.w, st_, p.vl_on ? bias_vl(il) : nullptr, vl_rows);
    CUDA_CHECK(cudaMemcpyAsync(p.h_ids, p.ids.p, (size_t) P * 4, cudaMemcpyDeviceToHost, st_));
    static const bool vl_trace = env_int("BNK_DS_VL_TRACE", 0) != 0;
    if (vl_trace && p.vl_on && bias_vl(il)) {   // checks: how many image rows the vision bias sends to other experts
        ds_route(p.rlog, F(L.probs_b), N, NE, k, c.route_scale, c.route_norm, p.ids2, p.w2, st_);
        std::vector<int32_t> a(P), b(P);
        std::vector<uint8_t> vl(N);
        CUDA_CHECK(cudaMemcpyAsync(b.data(), p.ids2.p, (size_t) P * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(vl.data(), vl_rows, (size_t) N, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        memcpy(a.data(), p.h_ids, (size_t) P * 4);
        int img = 0, moved = 0, txt_moved = 0;
        for (int t = 0; t < N; ++t) {
            std::vector<int32_t> x(a.begin() + t * k, a.begin() + (t + 1) * k), y(b.begin() + t * k, b.begin() + (t + 1) * k);
            std::sort(x.begin(), x.end());
            std::sort(y.begin(), y.end());
            if (vl[t]) { ++img; moved += x != y; } else txt_moved += x != y;
        }
        fprintf(stderr, "bnk: vl trace layer %d: %d of %d image rows route elsewhere with the vision bias, %d of %d text rows\n", il, moved,
                img, txt_moved, N - img);
    }
    static const int guess_bufs = std::max(0, std::min(2, env_int("BNK_DS_PF_GUESS", 2)));
    const bool guess = guess_bufs > 0 && il + 1 < pf_lend_;
    if (guess) {   // the next layer's router on this layer's FFN input: its experts, to prefetch during its attention
        const DsLayer & L2 = model_.layers[il + 1];
        const float one = 1.f, zero = 0.f;
        const cublasStatus_t st = cublasGemmEx(gemm_.handle(), CUBLAS_OP_T, CUBLAS_OP_N, NE, N, E,
                                               &one, F(L2.router), CUDA_R_32F, E, xn, CUDA_R_32F, E,
                                               &zero, p.rlog, CUDA_R_32F, NE,
                                               CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) router_failed(st, il + 1, N);
        ds_route(p.rlog, F(L2.probs_b), N, NE, k, c.route_scale, c.route_norm, p.ids2, p.w2, st_, p.vl_on ? bias_vl(il + 1) : nullptr,
                 vl_rows);
        CUDA_CHECK(cudaMemcpyAsync(p.h_ids2, p.ids2.p, (size_t) P * 4, cudaMemcpyDeviceToHost, st_));
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    g_prof.route += now_ms() - tp;
    tp = now_ms();
    pf_update_costs();

    // the (token, slot) pairs grouped by expert
    std::vector<int> cnt(NE, 0), off(NE + 1, 0);
    for (int i = 0; i < P; ++i) {
        const int e = p.h_ids[i];
        if (e < 0 || e >= NE) {
            fprintf(stderr, "bnk: BUG: invalid routed expert id %d at GPU %d layer %d token %d/%d (slot %d, row0 %d, pos %d, ep %d, vl %d)\n",
                    e, dev_, il, i / k, N, i % k, row0, pos(), (int) head_->pf_ep_active_, (int) p.vl_on);
            throw std::runtime_error("pf_moe: NaN/invalid router expert id at layer " + std::to_string(il));
        }
        cnt[e]++;
    }
    for (int e = 0; e < NE; ++e) off[e + 1] = off[e] + cnt[e];
    {
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        head_->times.routed += P;
        head_->layer_routed[il] += P;
        if (head_->pf_prompt_counts_.size() == (size_t) c.n_layer * NE) {
            uint32_t * dst_c = head_->pf_prompt_counts_.data() + (size_t) il * NE;
            for (int e = 0; e < NE; ++e) dst_c[e] += (uint32_t) cnt[e];
        }
    }
    const size_t blob = store_->blob_bytes(il);
    const size_t cap = blob ? p.stage_bytes / blob : 0;
    const bool borrowed = is_pf_only(il);
    const bool ep_on = head_->pf_ep_active_ && !borrowed && head_->stages() >= 2;
    const MoeLayerDesc d = cache_.desc(il);
    MoeLayerDesc ds = d;
    if (!store_->is_rlay(il)) {
        const LayerWeights & Lw = model_.ev.layers[il];
        ds.rlay = 0;
        ds.blob = blob;
        ds.gate_bytes = Lw.gate_bytes;
        ds.up_bytes = Lw.up_bytes;
        ds.grow = ggml_row_size((ggml_type) Lw.gate_type, E);
        ds.drow = ggml_row_size((ggml_type) Lw.down_type, Fx);
        ds.gate_type = Lw.gate_type;
        ds.down_type = Lw.down_type;
    } else {
        const LayerWeights & Lw = model_.ev.layers[il];
        const RLayout & gl = store_->gate_layout(il), & dl = store_->down_layout(il);
        ds.rlay = 1;
        ds.blob = blob;
        ds.gate_bytes = store_->gate_bytes(il);
        ds.up_bytes = store_->up_bytes(il);
        ds.grow = gl.row_bytes;
        ds.drow = dl.row_bytes;
        ds.gate_type = Lw.gate_type;
        ds.down_type = Lw.down_type;
        const uint32_t g5[5] = {gl.off_a, gl.off_b, gl.off_c, gl.off_d, gl.off_e}, d5[5] = {dl.off_a, dl.off_b, dl.off_c, dl.off_d, dl.off_e};
        for (int i = 0; i < 5; ++i) { ds.go[i] = g5[i]; ds.dof[i] = d5[i]; }
    }

    // ---------------------------------------------------------------- EP3 multi-GPU + CPU co-execution path
    if (ep_on) {
        std::vector<DsEngine *> gpus;
        gpus.push_back(this);
        for (DsEngine * s = head_; s; s = s->next_.get())
            if (s != this) gpus.push_back(s);
        const int S = (int) gpus.size();
        for (int g = 1; g < S; ++g) {
            DeviceScope dsp(gpus[g]->dev_);
            gpus[g]->pf_update_costs();
        }
        // Track which GPU (0..S-1) or CPU (-1) owns each used non-resident expert
        std::vector<int8_t> exp_gpu(NE, -2);   // -2: unused/resident, -1: CPU, 0..S-1: GPU g
        std::vector<std::vector<char>> pre_g(S, std::vector<char>(NE, 0));
        std::vector<int> pre_used_g(S, 0);
        std::fill(p.stage_idx.begin(), p.stage_idx.end(), -1);
        for (int g = 0; g < S; ++g) {
            auto & pg = gpus[g]->pf_;
            if (pg.pre_layer == il) {
                for (size_t i = 0; i < pg.pre_list.size(); ++i) {
                    const int e = pg.pre_list[i];
                    if (cache_.is_resident_now(il, e) || exp_gpu[e] >= 0) continue;
                    pre_g[g][e] = 1;
                    if (g == 0) {
                        p.stage_idx[e] = pg.pre_pos[i];
                        p.stage_buf[e] = pg.pre_bufs[i];
                    }
                    if (cnt[e]) {
                        exp_gpu[e] = (int8_t) g;
                        pre_used_g[g]++;
                        if (g_pf_prof) g_prof.prefetch_used_mb += blob / 1048576.0;
                    }
                }
            }
        }
        // Forced experts on owner (temporarily lent tail VRAM slots) always run on owner GPU 0
        auto forced = [&](int e) { return cache_.lent_blob(il, e) != nullptr; };
        std::vector<int> nr_forced, nr_free;
        for (int e = 0; e < NE; ++e) {
            if (!cnt[e] || cache_.is_resident_now(il, e) || exp_gpu[e] >= 0) continue;
            if (forced(e)) nr_forced.push_back(e);
            else nr_free.push_back(e);
        }
        std::sort(nr_forced.begin(), nr_forced.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
        std::sort(nr_free.begin(), nr_free.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
        const size_t n_forced = nr_forced.size();
        const size_t cap_forced = d.blob ? p.stage_bytes / d.blob : 0;
        if (n_forced && !cap_forced) throw std::runtime_error("prefill ep: no staging room for lent experts");
        const size_t forced_waves = cap_forced ? (n_forced + cap_forced - 1) / cap_forced : 0;
        if (forced_waves >= (size_t) kPfWaves - 1) throw std::runtime_error("prefill ep: too many lent waves");

        double cpu_scale;
        {
            std::lock_guard<std::mutex> lk(head_->stats_mu_);
            cpu_scale = head_->pf_cpu_scale_;
        }
        static const double cpu_us = env_double("BNK_CPU_US_PER_EXPERT_TOKEN", opt_.cpu_us_per_expert_token);
        const double t_tok = cpu_scale * cpu_us * blob / 2.2e6 / 1000.0;   // single active stage -> contention = 1.0
        auto t_cpu = [&](int e) { return t_tok * (cnt[e] + 1); };
        double cpu_total = 0;
        for (int e : nr_free) cpu_total += t_cpu(e);

        static const bool balance = env_int("BNK_DS_PF_BALANCE", 1) != 0;
        std::vector<double> t_pcie_g(S), link_t(S);
        std::vector<size_t> cap_g(S), max_nr_g(S);
        std::vector<bool> peer_act(S, false);
        // P2P activation (FP16 xg) + partial sum (FP32 moe) transfer overhead per activated peer GPU
        const double p2p_mb = (double) N * E * 6.0 / 1e6;
        for (int g = 0; g < S; ++g) {
            t_pcie_g[g] = gpus[g]->pf_pcie_us_mb_ * blob / 1e6 / 1000.0;
            cap_g[g] = blob ? gpus[g]->pf_.stage_bytes / blob : 0;
            const size_t w_avail = (g == 0) ? (size_t) (kPfWaves - 1 - forced_waves) : (size_t) (kPfWaves - 1);
            max_nr_g[g] = cap_g[g] * w_avail;
            link_t[g] = balance ? std::max(0.0, gpus[g]->pf_.link_free - tp) : 0.0;
            if (g == 0) {
                link_t[0] += n_forced * t_pcie_g[0];
                peer_act[0] = true;
            } else if (pre_used_g[g] > 0) {
                peer_act[g] = true;
                link_t[g] += p2p_mb * gpus[g]->pf_pcie_us_mb_ / 1000.0;
            }
        }
        std::vector<std::vector<int>> my_nr(S);
        my_nr[0] = nr_forced;
        for (int e : nr_forced) exp_gpu[e] = 0;

        // Balanced greedy makespan partition across all S PCIe 3.0 x16 links + CPU
        for (size_t idx = 0; idx < nr_free.size(); ++idx) {
            const int e = nr_free[idx];
            double cur_gpu_max = 0.0;
            for (int g = 0; g < S; ++g) if (peer_act[g]) cur_gpu_max = std::max(cur_gpu_max, link_t[g]);
            const double cur_ms = std::max(cur_gpu_max, cpu_total);
            int best_g = -1;
            double best_new_t = 1e30;
            for (int g = 0; g < S; ++g) {
                const size_t used_free = (g == 0) ? (my_nr[0].size() - n_forced) : my_nr[g].size();
                if (used_free >= max_nr_g[g]) continue;
                const double extra_p2p = (g > 0 && !peer_act[g]) ? (p2p_mb * gpus[g]->pf_pcie_us_mb_ / 1000.0) : 0.0;
                const double cand_t = link_t[g] + extra_p2p + t_pcie_g[g];
                if (cand_t < best_new_t) { best_new_t = cand_t; best_g = g; }
            }
            if (best_g < 0) break;
            const double cpu_after = cpu_total - t_cpu(e);
            const double new_ms = std::max({cur_gpu_max, best_new_t, cpu_after});
            if (new_ms >= cur_ms) break;
            peer_act[best_g] = true;
            link_t[best_g] = best_new_t;
            cpu_total = cpu_after;
            my_nr[best_g].push_back(e);
            exp_gpu[e] = (int8_t) best_g;
        }
        for (int e : nr_free) if (exp_gpu[e] < 0) exp_gpu[e] = -1;   // CPU

        // Convert FP32 xn -> FP16 xg on owner and signal peers so they can pull xg while owner runs resident VRAM experts!
        f32_to_f16(xn, p.xg, (int64_t) N * E, st_);
        bool any_peer = false;
        for (int g = 1; g < S; ++g) if (peer_act[g]) any_peer = true;
        if (any_peer) CUDA_CHECK(cudaEventRecord(p.ev_ep_xg, st_));

        // Launch active peers asynchronously (each uses its own CUDA device, stream, and PCIe 3.0 x16 link)
        for (int g = 1; g < S; ++g) {
            if (!peer_act[g]) continue;
            gpus[g]->pf_ep_peer_run(il, N, k, P, ds, p.h_ids, cnt, pre_g[g], my_nr[g], p.xg.p, p.w.p, dev_, p.ev_ep_xg);
        }

        // Owner's waves (forced lent blobs first, then owner's free experts)
        std::vector<std::pair<size_t, size_t>> waves;
        std::vector<int> wave_buf;
        for (size_t i = 0; i < my_nr[0].size();) {
            const size_t wcap = i < n_forced ? cap_forced : cap_g[0];
            const size_t wend = i < n_forced ? n_forced : my_nr[0].size();
            waves.push_back({i, std::min(wend, i + wcap)});
            i = waves.back().second;
            wave_buf.push_back(p.toggle);
            p.toggle ^= 1;
            for (size_t j = waves.back().first; j < waves.back().second; ++j) {
                p.stage_idx[my_nr[0][j]] = (int) (j - waves.back().first);
                p.stage_buf[my_nr[0][j]] = (char) wave_buf.back();
            }
        }

        // Owner's permutation (resident + owner-staged) and CPU tasks
        std::vector<int> fill(off.begin(), off.end() - 1);
        std::vector<ExpertTask> cpu_tasks;
        for (int i = 0; i < P; ++i) {
            const int e = p.h_ids[i];
            const int at = fill[e]++;
            p.h_perm[at] = i / k;
            const bool owner_runs = cache_.is_resident_now(il, e) || exp_gpu[e] == 0;
            p.h_inv[i] = owner_runs ? at : P;   // CPU and peer pairs read the zero row on owner
            if (exp_gpu[e] == -1) cpu_tasks.push_back({i / k, i % k, e, 0.f});
        }
        ds_copy_from_host(p.d_h_perm, p.perm.p, ((size_t) P * 4 + 15) / 16 * 16, st_);
        ds_copy_from_host(p.d_h_inv, p.inv.p, ((size_t) P * 4 + 15) / 16 * 16, st_);
        ds_zero_half(p.dd.p + (size_t) P * E, (size_t) E, st_);

        int M = 0;
        bool compact = false;
        if (!cpu_tasks.empty()) {
            for (int t = 0; t < N; ++t) p.h_cpu_map[t] = -1;
            for (const auto & t : cpu_tasks)
                if (p.h_cpu_map[t.t] < 0) { p.h_cpu_map[t.t] = M; p.h_cpu_tok[M++] = t.t; }
            compact = M <= p.xc_rows;
            if (compact) {
                ds_rows_gather(xn, p.d_h_cpu_tok, p.xc.p, M, E, st_);
                CUDA_CHECK(cudaMemcpyAsync(p.h_x, p.xc.p, (size_t) M * E * 4, cudaMemcpyDeviceToHost, st_));
            } else {
                for (int t = 0; t < N; ++t) p.h_cpu_map[t] = p.h_cpu_map[t] >= 0 ? t : -1;
                CUDA_CHECK(cudaMemcpyAsync(p.h_x, xn, (size_t) N * E * 4, cudaMemcpyDeviceToHost, st_));
            }
            CUDA_CHECK(cudaMemcpyAsync(p.h_w, p.w.p, (size_t) P * 4, cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaEventRecord(p.xready, st_));
        }

        TcItem * h_it = (TcItem *) p.h_items;
        TcBlock * h_bl = (TcBlock *) (h_it + NE);
        int n_it = 0, n_bl = 0;
        const bool has_narrow = (ds.gate_type == GGML_TYPE_IQ2_XXS || ds.gate_type == GGML_TYPE_IQ2_XS ||
                                 ds.gate_type == GGML_TYPE_IQ2_S || ds.gate_type == GGML_TYPE_MXFP4) &&
                                (ds.down_type == GGML_TYPE_IQ2_XXS || ds.down_type == GGML_TYPE_IQ2_XS ||
                                 ds.down_type == GGML_TYPE_IQ2_S || ds.down_type == GGML_TYPE_MXFP4) &&
                                (!getenv("BNK_DS_TC_NARROW") || atoi(getenv("BNK_DS_TC_NARROW")) != 0);
        const bool has_mid = (ds.gate_type == GGML_TYPE_MXFP4 && ds.down_type == GGML_TYPE_MXFP4) &&
                             (!getenv("BNK_DS_TC_MID") || atoi(getenv("BNK_DS_TC_MID")) != 0);
        struct Set { int bl64_0, nbl64; int bl32_0, nbl32; int bl16_0, nbl16; int buf; };
        std::vector<Set> sets;
        std::vector<TcBlock> b64, b32, b16;
        auto add_set = [&](auto && take, int buf) {
            b64.clear(); b32.clear(); b16.clear();
            for (int e = 0; e < NE; ++e) {
                if (!cnt[e] || !take(e)) continue;
                const bool res_now = cache_.is_resident_now(il, e);
                const int sl = res_now ? cache_.slot_of(il, e) : -1;
                const size_t stride = (!pre_g[0][e] && forced(e)) ? d.blob : blob;
                const uint8_t * src = res_now ? d.base + (size_t) sl * d.blob : p.stage[(int) p.stage_buf[e]] + (size_t) p.stage_idx[e] * stride;
                const int it = n_it++;
                h_it[it] = TcItem{src, off[e], cnt[e], e};
                for (int t0 = 0; t0 < cnt[e];) {
                    const int rem = cnt[e] - t0;
                    if (has_narrow && rem <= kTcNarrowTile) {
                        b16.push_back(TcBlock{it, t0});
                        t0 += rem;
                    } else if (has_mid && rem <= kTcMidTile) {
                        b32.push_back(TcBlock{it, t0});
                        t0 += rem;
                    } else {
                        b64.push_back(TcBlock{it, t0});
                        t0 += kTcTile;
                    }
                }
                if (res_now) g_prof.resident++; else g_prof.staged++;
            }
            Set s{n_bl, (int) b64.size(), 0, 0, 0, 0, buf};
            for (const auto & bk : b64) h_bl[n_bl++] = bk;
            s.bl32_0 = n_bl; s.nbl32 = (int) b32.size();
            for (const auto & bk : b32) h_bl[n_bl++] = bk;
            s.bl16_0 = n_bl; s.nbl16 = (int) b16.size();
            for (const auto & bk : b16) h_bl[n_bl++] = bk;
            sets.push_back(s);
        };
        add_set([&](int e) { return cache_.is_resident_now(il, e); }, -1);
        if (p.pre_layer == il && !p.pre_bufs.empty())
            for (int b : {p.pre_bufs.front(), (char) (p.pre_bufs.front() ^ 1)})
                if (std::find(p.pre_bufs.begin(), p.pre_bufs.end(), (char) b) != p.pre_bufs.end())
                    add_set([&](int e) { return pre_g[0][e] && exp_gpu[e] == 0 && p.stage_buf[e] == (char) b; }, b);
        for (size_t w = 0; w < waves.size(); ++w) {
            std::vector<char> in(NE, 0);
            for (size_t j = waves[w].first; j < waves[w].second; ++j) in[my_nr[0][j]] = 1;
            add_set([&](int e) { return in[e] != 0; }, wave_buf[w]);
        }
        if (n_bl > p.max_blocks) throw std::runtime_error("prefill ep: too many expert blocks");
        const size_t copy_items_b = ((size_t) NE * sizeof(TcItem) + (size_t) n_bl * sizeof(TcBlock) + 15) / 16 * 16;
        ds_copy_from_host(p.d_h_items, p.items.p, copy_items_b, st_);
        const TcItem * d_it = (const TcItem *) p.items.p;
        const TcBlock * d_bl = (const TcBlock *) (d_it + NE);
        auto run_set = [&](const Set & s, const MoeLayerDesc & desc) {
            if (s.nbl64) {
                moe_tc_gu_tile(d_it, d_bl + s.bl64_0, s.nbl64, desc, p.xg, E, p.perm, p.hh, E, Fx, st_, kTcTile);
                moe_tc_down_tile(d_it, d_bl + s.bl64_0, s.nbl64, desc, p.hh, p.dd, E, Fx, st_, kTcTile);
            }
            if (s.nbl32) {
                moe_tc_gu_tile(d_it, d_bl + s.bl32_0, s.nbl32, desc, p.xg, E, p.perm, p.hh, E, Fx, st_, kTcMidTile);
                moe_tc_down_tile(d_it, d_bl + s.bl32_0, s.nbl32, desc, p.hh, p.dd, E, Fx, st_, kTcMidTile);
            }
            if (s.nbl16) {
                moe_tc_gu_tile(d_it, d_bl + s.bl16_0, s.nbl16, desc, p.xg, E, p.perm, p.hh, E, Fx, st_, kTcNarrowTile);
                moe_tc_down_tile(d_it, d_bl + s.bl16_0, s.nbl16, desc, p.hh, p.dd, E, Fx, st_, kTcNarrowTile);
            }
        };

        const size_t n_fixed = sets.size() - waves.size();
        for (size_t si = 0; si < n_fixed; ++si) {
            const Set & s = sets[si];
            if (!s.nbl64 && !s.nbl32 && !s.nbl16) continue;
            if (s.buf >= 0) CUDA_CHECK(cudaStreamWaitEvent(st_, p.copied[s.buf], 0));
            run_set(s, s.buf < 0 ? d : ds);
            if (s.buf >= 0) CUDA_CHECK(cudaEventRecord(p.used[s.buf], st_));
        }
        for (size_t w = 0; w < waves.size(); ++w) {
            const int b = wave_buf[w];
            const bool pw = waves[w].first < n_forced;
            CUDA_CHECK(cudaStreamWaitEvent(p.copy, p.used[b], 0));
            if (p.n_timed < kPfWaves && !pw) CUDA_CHECK(cudaEventRecord(p.wt0[p.n_timed], p.copy));
            bool wave_needs_bounce = false;
            if (pw) {
                for (size_t j = waves[w].first; j < waves[w].second; ++j) {
                    const int e = my_nr[0][j];
                    if (cache_.lent_blob(il, e) != nullptr && !cache_.lent_blob_pinned(il, e)) {
                        wave_needs_bounce = true;
                        break;
                    }
                }
            }
            if (wave_needs_bounce) {
                if (p.lent_pin_cap < p.stage_bytes) {
                    for (int i = 0; i < 2; ++i) {
                        if (p.lent_pin[i]) { cudaFreeHost(p.lent_pin[i]); p.lent_pin[i] = nullptr; }
                        CUDA_CHECK(cudaHostAlloc((void **) &p.lent_pin[i], p.stage_bytes, cudaHostAllocPortable));
                        if (!p.lent_copied[i]) CUDA_CHECK(cudaEventCreateWithFlags(&p.lent_copied[i], cudaEventDisableTiming));
                        p.lent_pin_busy[i] = false;
                    }
                    p.lent_pin_cap = p.stage_bytes;
                }
                if (p.lent_pin_busy[b]) CUDA_CHECK(cudaEventSynchronize(p.lent_copied[b]));
            }
            for (size_t j = waves[w].first; j < waves[w].second; ++j) {
                const int e = my_nr[0][j];
                if (pw) {
                    const size_t soff = (size_t) p.stage_idx[e] * d.blob;
                    uint8_t * dst = p.stage[b] + soff;
                    const uint8_t * lb = cache_.lent_blob(il, e);
                    if (!lb) throw std::runtime_error("prefill ep: missing lent expert blob");
                    if (cache_.lent_blob_pinned(il, e)) {
                        CUDA_CHECK(cudaMemcpyAsync(dst, lb, d.blob, cudaMemcpyHostToDevice, p.copy));
                    } else {
                        uint8_t * pin_src = p.lent_pin[b] + soff;
                        memcpy(pin_src, lb, d.blob);
                        CUDA_CHECK(cudaMemcpyAsync(dst, pin_src, d.blob, cudaMemcpyHostToDevice, p.copy));
                    }
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(p.stage[b] + (size_t) p.stage_idx[e] * blob, store_->blob(il, e),
                                               blob, cudaMemcpyHostToDevice, p.copy));
                }
            }
            if (wave_needs_bounce) {
                CUDA_CHECK(cudaEventRecord(p.lent_copied[b], p.copy));
                p.lent_pin_busy[b] = true;
            }
            if (p.n_timed < kPfWaves && !pw) {
                CUDA_CHECK(cudaEventRecord(p.wt1[p.n_timed], p.copy));
                p.timed_mb += (waves[w].second - waves[w].first) * blob / 1048576.0;
                ++p.n_timed;
            }
            const size_t sb_w = pw ? d.blob : blob;
            g_prof.copy_mb += (waves[w].second - waves[w].first) * sb_w / 1048576.0;
            if (!pw) p.link_free = std::max(now_ms(), p.link_free) + (waves[w].second - waves[w].first) * t_pcie_g[0];
            CUDA_CHECK(cudaEventRecord(p.copied[b], p.copy));
            const Set & s = sets[n_fixed + w];
            CUDA_CHECK(cudaStreamWaitEvent(st_, p.copied[b], 0));
            run_set(s, pw ? d : ds);
            CUDA_CHECK(cudaEventRecord(p.used[b], st_));
        }

        // Prepare il + 1 triple-prefetch lists: launch PEER prefetches immediately (peers use their own PCIe links,
        // overlapping with CPU + owner waves!), and defer OWNER's prefetch until after O's P2P reduce so O's P2P
        // copy never stalls behind 512 MiB of il+1 prefetch in Volta's Copy Engine FIFO!
        std::vector<int> owner_pre_order;
        if (guess) {
            std::vector<int> cnt2(NE, 0);
            for (int i = 0; i < P; ++i) cnt2[p.h_ids2[i]]++;
            static const bool guess_all = env_int("BNK_DS_PF_GUESS_ALL", 0) != 0;
            const int min_cnt = guess_all ? 1 : std::max(1, (int) std::ceil(t_pcie_g[0] / std::max(1e-9, t_tok)) - 1);
            std::vector<int> order;
            for (int e = 0; e < NE; ++e)
                if (cnt2[e] >= min_cnt && !cache_.is_resident_now(il + 1, e)) order.push_back(e);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return cnt2[a] > cnt2[b]; });
            std::vector<std::vector<int>> order_g(S);
            size_t rr = 0;
            for (int e : order) {
                if (store_->blob(il + 1, e)) order_g[(rr++) % S].push_back(e);
                else order_g[0].push_back(e);
            }
            owner_pre_order = std::move(order_g[0]);
            for (int g = 1; g < S; ++g) gpus[g]->pf_prefetch(il + 1, order_g[g], guess_bufs, true);
        } else {
            for (int g = 1; g < S; ++g) gpus[g]->pf_prefetch(il + 1, {}, 0, true);
        }

        g_prof.enqueue += now_ms() - tp;
        g_prof.gpu_pairs += P - (int64_t) cpu_tasks.size();
        g_prof.cpu_pairs += (int64_t) cpu_tasks.size();

        // CPU part while all S GPUs run Tensor Cores + triple-PCIe streaming in parallel
        const float * extra = nullptr;
        if (!cpu_tasks.empty()) {
            CUDA_CHECK(cudaEventSynchronize(p.xready));
            for (auto & t : cpu_tasks) t.w = p.h_w[t.t * k + t.slot];
            for (const auto & t : cpu_tasks)
                if (!store_->blob(il, t.expert)) throw std::runtime_error("prefill ep: expert without host copy sent to CPU");
            const double tc = now_ms();
            if (compact) {
                std::vector<ExpertTask> ct = cpu_tasks;
                for (auto & t : ct) t.t = p.h_cpu_map[t.t];
                cpu_->run(il, M, p.h_x, ct, p.h_cpu);
            } else {
                cpu_->run(il, N, p.h_x, cpu_tasks, p.h_cpu);
            }
            const double ms = now_ms() - tc;
            p.cpu_meas_ms = ms;
            p.cpu_pred_ms = cpu_total;
            g_prof.cpu += ms;
            {
                std::lock_guard<std::mutex> lk(head_->stats_mu_);
                head_->times.cpu_experts_ms += ms;
                head_->times.misses += (int64_t) cpu_tasks.size();
                head_->layer_misses[il] += (int64_t) cpu_tasks.size();
            }
            ds_rows_from_host(p.d_h_cpu, p.d_h_cpu_map, p.cpu.p, N, E, st_);
            extra = p.cpu.p;
        }
        // Gather owner GPU + shared + CPU -> p.moe
        moe_gather_sum(p.dd, p.inv, p.w, N, k, E, p.shared.p + (size_t) row0 * E, nullptr, extra, p.moe, st_);
        // Reduce exact FP32 partial sums from active peer GPUs over P2P (p.cpu is dead after moe_gather_sum!).
        for (int g = 1; g < S; ++g) {
            if (!peer_act[g]) continue;
            CUDA_CHECK(cudaStreamWaitEvent(st_, gpus[g]->pf_.ev_ep_done, 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(p.cpu.p, dev_, gpus[g]->pf_.moe.p, gpus[g]->dev_,
                                           (size_t) N * E * sizeof(float), st_));
            ds_add(p.moe, p.cpu, p.moe, (size_t) N * E, st_);
        }
        // Enqueue owner's il+1 prefetch now that P2P reduce is ahead in O's Copy Engine queue!
        if (guess) pf_prefetch(il + 1, owner_pre_order, guess_bufs, false);
        else pf_prefetch(il + 1, {}, 0, false);
        return;
    }

    // where each used non-resident expert runs: the prefetched wave (free), PCIe waves (most-used first, while that
    // beats the CPU), or the CPU
    std::vector<char> on_cpu(NE, 0), pre(NE, 0);
    std::fill(p.stage_idx.begin(), p.stage_idx.end(), -1);
    if (p.pre_layer == il)
        for (size_t i = 0; i < p.pre_list.size(); ++i) {
            const int e = p.pre_list[i];
            pre[e] = 1;
            p.stage_idx[e] = p.pre_pos[i];
            p.stage_buf[e] = p.pre_bufs[i];
            if (g_pf_prof && cnt[e] && !cache_.is_resident_now(il, e)) g_prof.prefetch_used_mb += blob / 1048576.0;
        }
    std::vector<int> nr;   // candidates for PCIe / CPU, most-used first
    for (int e = 0; e < NE; ++e)
        if (cnt[e] && !cache_.is_resident_now(il, e) && !pre[e]) nr.push_back(e);
    // Forced GPU experts (no host copy in store_):
    //  - on a prompt-only helper layer (il < l0_): owner stage's resident experts (from owner VRAM via P2P, or
    //    from owner's pinned lent_blob via H2D if the owner temporarily lent that tail slot!)
    //  - on an owned layer: experts whose tail VRAM slot is currently lent to pinned RAM (cache_.lent_blob())
    // All forced experts are R-layout (d_forced), streamed first and never routed to CPU.
    DsEngine * owner_st = borrowed ? owner_of(il) : nullptr;
    auto forced = [&](int e) {
        return borrowed ? !store_->blob(il, e) : (cache_.lent_blob(il, e) != nullptr);
    };
    std::sort(nr.begin(), nr.end(), [&](int a, int b) { return forced(a) != forced(b) ? forced(a) : cnt[a] > cnt[b]; });
    size_t n_forced = 0;
    while (n_forced < nr.size() && forced(nr[n_forced])) ++n_forced;
    const MoeLayerDesc dpeer = (borrowed && owner_st) ? owner_st->cache_.desc(il) : MoeLayerDesc{};
    const MoeLayerDesc & d_forced = borrowed ? dpeer : d;
    const size_t cap_forced = d_forced.blob ? p.stage_bytes / d_forced.blob : 0;
    if (n_forced && !cap_forced) throw std::runtime_error("prefill: no staging room for peer/lent experts");
    double cpu_scale;
    {
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        cpu_scale = head_->pf_cpu_scale_;
    }
    static const double cpu_us = env_double("BNK_CPU_US_PER_EXPERT_TOKEN", opt_.cpu_us_per_expert_token);
    static const double cpu_mult_env = env_double("BNK_DS_PF_CPU_MULT", 0.0);
    // When multiple stages pipeline concurrently, balance CPU vs PCIe across N active stages so 3 GPUs neither
    // starve the CPU (3.0x) nor saturate the shared CPU lock; with the zero-spill AVX2 MXFP4 kernel, 1 + 0.50*(N-1)
    // (2.0x for 3 stages, 1.5x for 2 stages) keeps CPU & PCIe finishing together. Override with BNK_DS_PF_CPU_MULT.
    const int act_s = std::max(1, head_->pf_active_stages_.load(std::memory_order_relaxed));
    // Stage-aware CPU contention priority on 3-GPU pipelines: Stage 0 (layers 0-7) has 8 layers and 0 P2P peer
    // transfers so it is the critical path, while Stage 2 (layers 14-20) has 11.5 GiB of free P2P peer transfers.
    // On large groups (N > 14336, i.e. 128K-256K at G=10) Stages 1-2 have 20-40 s of slack so a stronger bias
    // balances all 3 GPUs; on medium groups (32K-52K at G=6-7) use a gentler bias so Stages 1-2 never become slower.
    double stage_bias = 1.0;
    if (cpu_mult_env <= 0.0 && head_->stages() >= 3 && act_s >= 2 && N > 14336) {
        static const double b0 = env_double("BNK_DS_PF_CPU_BIAS0", 0.55);
        static const double b1 = env_double("BNK_DS_PF_CPU_BIAS1", 1.25);
        static const double b2 = env_double("BNK_DS_PF_CPU_BIAS2", 1.90);
        stage_bias = first() ? b0 : (next_ ? b1 : b2);
    }
    const double contention = cpu_mult_env > 0.0 ? cpu_mult_env : ((1.0 + 0.50 * (act_s - 1)) * stage_bias);
    const double t_pcie = pf_pcie_us_mb_ * blob / 1e6 / 1000.0;              // ms per expert over PCIe
    const double t_tok = contention * cpu_scale * cpu_us * blob / 2.2e6 / 1000.0; // ms per (expert, token) on the CPU (the
                                                                              // constant was measured on 2.2 MB experts)
    auto t_cpu = [&](int e) { return t_tok * (cnt[e] + 1); };                 // one decode of the rows plus a dot per token
    double cpu_total = 0;
    for (size_t i = n_forced; i < nr.size(); ++i) cpu_total += t_cpu(nr[i]);
    size_t n_pcie = n_forced;
    // the link starts behind what it still has queued (the prefetched waves): the CPU and it finish together
    static const bool balance = env_int("BNK_DS_PF_BALANCE", 1) != 0;
    double pcie_total = (balance ? std::max(0.0, p.link_free - tp) : 0) + n_forced * t_pcie;
    const size_t forced_waves = cap_forced ? (n_forced + cap_forced - 1) / cap_forced : 0;
    if (forced_waves >= (size_t) kPfWaves - 1) throw std::runtime_error("prefill: too many peer/lent waves");
    const size_t max_pcie = std::min(nr.size(), n_forced + cap * (size_t) (kPfWaves - 1 - forced_waves));
    while (n_pcie < max_pcie) {
        const double cpu_after = cpu_total - t_cpu(nr[n_pcie]);
        if (std::max(pcie_total + t_pcie, cpu_after) >= std::max(pcie_total, cpu_total)) break;
        pcie_total += t_pcie;
        cpu_total = cpu_after;
        ++n_pcie;
    }
    for (size_t i = n_pcie; i < nr.size(); ++i) on_cpu[nr[i]] = 1;
    // the waves: cap experts each, alternating buffers
    std::vector<std::pair<size_t, size_t>> waves;   // [from, to) into nr
    std::vector<int> wave_buf;
    for (size_t i = 0; i < n_pcie;) {
        const size_t wcap = i < n_forced ? cap_forced : cap, wend = i < n_forced ? n_forced : n_pcie;   // forced waves first
        waves.push_back({i, std::min(wend, i + wcap)});
        i = waves.back().second;
        wave_buf.push_back(p.toggle);
        p.toggle ^= 1;
        for (size_t j = waves.back().first; j < waves.back().second; ++j) {
            p.stage_idx[nr[j]] = (int) (j - waves.back().first);
            p.stage_buf[nr[j]] = (char) wave_buf.back();
        }
    }
    // the permutation (pairs grouped by expert) and the CPU tasks
    std::vector<int> fill(off.begin(), off.end() - 1);
    std::vector<ExpertTask> cpu_tasks;
    for (int i = 0; i < P; ++i) {
        const int e = p.h_ids[i];
        const int at = fill[e]++;
        p.h_perm[at] = i / k;
        p.h_inv[i] = on_cpu[e] ? P : at;   // CPU pairs read the zero row
        if (on_cpu[e]) cpu_tasks.push_back({i / k, i % k, e, 0.f});
    }
    ds_copy_from_host(p.d_h_perm, p.perm.p, ((size_t) P * 4 + 15) / 16 * 16, st_);
    ds_copy_from_host(p.d_h_inv, p.inv.p, ((size_t) P * 4 + 15) / 16 * 16, st_);
    ds_zero_half(p.dd.p + (size_t) P * E, (size_t) E, st_);
    f32_to_f16(xn, p.xg, (int64_t) N * E, st_);
    // the CPU tokens' rows (h_cpu_map: a token's row among them, -1 none), compact when they fit xc
    int M = 0;
    bool compact = false;
    if (!cpu_tasks.empty()) {
        for (int t = 0; t < N; ++t) p.h_cpu_map[t] = -1;
        for (const auto & t : cpu_tasks)
            if (p.h_cpu_map[t.t] < 0) { p.h_cpu_map[t.t] = M; p.h_cpu_tok[M++] = t.t; }
        compact = M <= p.xc_rows;
        if (compact) {
            ds_rows_gather(xn, p.d_h_cpu_tok, p.xc.p, M, E, st_);
            CUDA_CHECK(cudaMemcpyAsync(p.h_x, p.xc.p, (size_t) M * E * 4, cudaMemcpyDeviceToHost, st_));
        } else {
            for (int t = 0; t < N; ++t) p.h_cpu_map[t] = p.h_cpu_map[t] >= 0 ? t : -1;
            CUDA_CHECK(cudaMemcpyAsync(p.h_x, xn, (size_t) N * E * 4, cudaMemcpyDeviceToHost, st_));
        }
        CUDA_CHECK(cudaMemcpyAsync(p.h_w, p.w.p, (size_t) P * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaEventRecord(p.xready, st_));
    }
    // the GPU items: resident experts (R-layout cache slots) first, then the prefetched wave, then each PCIe wave;
    // the blocks of each set contiguous
    TcItem * h_it = (TcItem *) p.h_items;
    TcBlock * h_bl = (TcBlock *) (h_it + NE);
    int n_it = 0, n_bl = 0;
    const bool has_narrow = (ds.gate_type == GGML_TYPE_IQ2_XXS || ds.gate_type == GGML_TYPE_IQ2_XS ||
                             ds.gate_type == GGML_TYPE_IQ2_S || ds.gate_type == GGML_TYPE_MXFP4) &&
                            (ds.down_type == GGML_TYPE_IQ2_XXS || ds.down_type == GGML_TYPE_IQ2_XS ||
                             ds.down_type == GGML_TYPE_IQ2_S || ds.down_type == GGML_TYPE_MXFP4) &&
                            (!getenv("BNK_DS_TC_NARROW") || atoi(getenv("BNK_DS_TC_NARROW")) != 0);
    const bool has_mid = (ds.gate_type == GGML_TYPE_MXFP4 && ds.down_type == GGML_TYPE_MXFP4) &&
                         (!getenv("BNK_DS_TC_MID") || atoi(getenv("BNK_DS_TC_MID")) != 0);
    // Split every expert's tokens into exact mixed 64 / 32 (2 blk/SM) / 16 (2 blk/SM) tiles to eliminate tail padding!
    struct Set { int bl64_0, nbl64; int bl32_0, nbl32; int bl16_0, nbl16; int buf; };
    std::vector<Set> sets;
    std::vector<TcBlock> b64, b32, b16;
    auto add_set = [&](auto && take, int buf) {
        b64.clear(); b32.clear(); b16.clear();
        for (int e = 0; e < NE; ++e) {
            if (!cnt[e] || on_cpu[e] || !take(e)) continue;
            const bool res_now = cache_.is_resident_now(il, e);
            const int sl = res_now ? cache_.slot_of(il, e) : -1;
            const size_t stride = (!pre[e] && forced(e)) ? d_forced.blob : blob;
            const uint8_t * src = res_now ? d.base + (size_t) sl * d.blob : p.stage[(int) p.stage_buf[e]] + (size_t) p.stage_idx[e] * stride;
            const int it = n_it++;
            h_it[it] = TcItem{src, off[e], cnt[e], e};
            for (int t0 = 0; t0 < cnt[e];) {
                const int rem = cnt[e] - t0;
                if (has_narrow && rem <= kTcNarrowTile) {
                    b16.push_back(TcBlock{it, t0});
                    t0 += rem;
                } else if (has_mid && rem <= kTcMidTile) {
                    b32.push_back(TcBlock{it, t0});
                    t0 += rem;
                } else {
                    b64.push_back(TcBlock{it, t0});
                    t0 += kTcTile;
                }
            }
            if (res_now) g_prof.resident++; else g_prof.staged++;
        }
        Set s{n_bl, (int) b64.size(), 0, 0, 0, 0, buf};
        for (const auto & bk : b64) h_bl[n_bl++] = bk;
        s.bl32_0 = n_bl; s.nbl32 = (int) b32.size();
        for (const auto & bk : b32) h_bl[n_bl++] = bk;
        s.bl16_0 = n_bl; s.nbl16 = (int) b16.size();
        for (const auto & bk : b16) h_bl[n_bl++] = bk;
        sets.push_back(s);
    };
    add_set([&](int e) { return cache_.is_resident_now(il, e); }, -1);
    if (p.pre_layer == il)   // the prefetched sets, one per buffer, in the order they were copied
        for (int b : {p.pre_bufs.front(), (char) (p.pre_bufs.front() ^ 1)})
            if (std::find(p.pre_bufs.begin(), p.pre_bufs.end(), (char) b) != p.pre_bufs.end())
                add_set([&](int e) { return pre[e] && p.stage_buf[e] == (char) b; }, b);
    for (size_t w = 0; w < waves.size(); ++w) {
        std::vector<char> in(NE, 0);
        for (size_t j = waves[w].first; j < waves[w].second; ++j) in[nr[j]] = 1;
        add_set([&](int e) { return in[e] != 0; }, wave_buf[w]);
    }
    if (n_bl > p.max_blocks) throw std::runtime_error("prefill: too many expert blocks");
    ds_copy_from_host(p.d_h_items, p.items.p, p.items_bytes, st_);
    const TcItem * d_it = (const TcItem *) p.items.p;
    const TcBlock * d_bl = (const TcBlock *) (d_it + NE);
    auto run_set = [&](const Set & s, const MoeLayerDesc & desc) {
        if (s.nbl64) {
            moe_tc_gu_tile(d_it, d_bl + s.bl64_0, s.nbl64, desc, p.xg, E, p.perm, p.hh, E, Fx, st_, kTcTile);
            moe_tc_down_tile(d_it, d_bl + s.bl64_0, s.nbl64, desc, p.hh, p.dd, E, Fx, st_, kTcTile);
        }
        if (s.nbl32) {
            moe_tc_gu_tile(d_it, d_bl + s.bl32_0, s.nbl32, desc, p.xg, E, p.perm, p.hh, E, Fx, st_, kTcMidTile);
            moe_tc_down_tile(d_it, d_bl + s.bl32_0, s.nbl32, desc, p.hh, p.dd, E, Fx, st_, kTcMidTile);
        }
        if (s.nbl16) {
            moe_tc_gu_tile(d_it, d_bl + s.bl16_0, s.nbl16, desc, p.xg, E, p.perm, p.hh, E, Fx, st_, kTcNarrowTile);
            moe_tc_down_tile(d_it, d_bl + s.bl16_0, s.nbl16, desc, p.hh, p.dd, E, Fx, st_, kTcNarrowTile);
        }
    };
    // resident experts: no wait; the prefetched wave: its copies are in flight since the layer before
    const size_t n_fixed = sets.size() - waves.size();
    for (size_t si = 0; si < n_fixed; ++si) {
        const Set & s = sets[si];
        if (!s.nbl64 && !s.nbl32 && !s.nbl16) continue;
        if (s.buf >= 0) CUDA_CHECK(cudaStreamWaitEvent(st_, p.copied[s.buf], 0));
        run_set(s, s.buf < 0 ? d : ds);
        if (s.buf >= 0) CUDA_CHECK(cudaEventRecord(p.used[s.buf], st_));
    }
    // the PCIe waves: each one's copies after its buffer's last reader, its compute after its copies
    for (size_t w = 0; w < waves.size(); ++w) {
        const int b = wave_buf[w];
        const bool pw = waves[w].first < n_forced;   // forced wave: peer VRAM/lent (helper) or local lent (owned)
        CUDA_CHECK(cudaStreamWaitEvent(p.copy, p.used[b], 0));
        if (p.n_timed < kPfWaves && !pw) CUDA_CHECK(cudaEventRecord(p.wt0[p.n_timed], p.copy));
        size_t n_peer_c = 0, n_host_c = 0;
        // Only bounce through lent_pin if a lent_blob is NOT CUDA-pinned (when LentSet::pool is pre-pinned,
        // cudaMemcpyAsync streams directly at 13.1 GB/s with zero host memcpy and zero allocation stall!).
        bool wave_needs_bounce = false;
        if (pw) {
            for (size_t j = waves[w].first; j < waves[w].second; ++j) {
                const int e = nr[j];
                const ExpertCache & ec = borrowed ? owner_st->cache_ : cache_;
                if (ec.lent_blob(il, e) != nullptr && !ec.lent_blob_pinned(il, e)) {
                    wave_needs_bounce = true;
                    break;
                }
            }
        }
        if (wave_needs_bounce) {
            if (p.lent_pin_cap < p.stage_bytes) {
                for (int i = 0; i < 2; ++i) {
                    if (p.lent_pin[i]) { cudaFreeHost(p.lent_pin[i]); p.lent_pin[i] = nullptr; }
                    CUDA_CHECK(cudaHostAlloc((void **) &p.lent_pin[i], p.stage_bytes, cudaHostAllocPortable));
                    if (!p.lent_copied[i]) CUDA_CHECK(cudaEventCreateWithFlags(&p.lent_copied[i], cudaEventDisableTiming));
                    p.lent_pin_busy[i] = false;
                }
                p.lent_pin_cap = p.stage_bytes;
            }
            if (p.lent_pin_busy[b]) CUDA_CHECK(cudaEventSynchronize(p.lent_copied[b]));
        }
        for (size_t j = waves[w].first; j < waves[w].second; ++j) {
            const int e = nr[j];
            if (pw) {
                const size_t soff = (size_t) p.stage_idx[e] * d_forced.blob;
                uint8_t * dst = p.stage[b] + soff;
                const ExpertCache & ec = borrowed ? owner_st->cache_ : cache_;
                const uint8_t * lb = ec.lent_blob(il, e);
                if (lb) {
                    if (ec.lent_blob_pinned(il, e)) {
                        CUDA_CHECK(cudaMemcpyAsync(dst, lb, d_forced.blob, cudaMemcpyHostToDevice, p.copy));
                    } else {
                        uint8_t * pin_src = p.lent_pin[b] + soff;
                        memcpy(pin_src, lb, d_forced.blob);
                        CUDA_CHECK(cudaMemcpyAsync(dst, pin_src, d_forced.blob, cudaMemcpyHostToDevice, p.copy));
                    }
                    ++n_host_c;
                } else {
                    if (!borrowed) throw std::runtime_error("prefill: missing lent expert blob");
                    const int sl = owner_st->cache_.slot_of(il, e);
                    if (sl < 0 || !owner_st->cache_.is_resident_now(il, e))
                        throw std::runtime_error("prefill: an expert with neither a host copy nor an active slot on its owner stage");
                    CUDA_CHECK(cudaMemcpyPeerAsync(dst, dev_, dpeer.base + (size_t) sl * dpeer.blob,
                                                   owner_st->dev_, dpeer.blob, p.copy));
                    ++n_peer_c;
                }
            } else {
                CUDA_CHECK(cudaMemcpyAsync(p.stage[b] + (size_t) p.stage_idx[e] * blob, store_->blob(il, e), blob, cudaMemcpyHostToDevice, p.copy));
                ++n_host_c;
            }
        }
        if (wave_needs_bounce) {
            CUDA_CHECK(cudaEventRecord(p.lent_copied[b], p.copy));
            p.lent_pin_busy[b] = true;
        }
        if (p.n_timed < kPfWaves && !pw) {
            CUDA_CHECK(cudaEventRecord(p.wt1[p.n_timed], p.copy));
            p.timed_mb += (waves[w].second - waves[w].first) * blob / 1048576.0;
            ++p.n_timed;
        }
        const size_t sb_w = pw ? d_forced.blob : blob;
        g_prof.peer_mb += n_peer_c * sb_w / 1048576.0;
        g_prof.copy_mb += n_host_c * sb_w / 1048576.0;
        if (!pw) p.link_free = std::max(now_ms(), p.link_free) + (waves[w].second - waves[w].first) * t_pcie;
        CUDA_CHECK(cudaEventRecord(p.copied[b], p.copy));
        const Set & s = sets[n_fixed + w];
        CUDA_CHECK(cudaStreamWaitEvent(st_, p.copied[b], 0));
        run_set(s, pw ? d_forced : ds);
        CUDA_CHECK(cudaEventRecord(p.used[b], st_));
    }
    // the next layer's first waves meanwhile: the experts its guessed routing names, most-used first
    if (guess) {
        std::vector<int> cnt2(NE, 0);
        for (int i = 0; i < P; ++i) cnt2[p.h_ids2[i]]++;
        // only the experts the cost model would stream anyway: a prefetched expert counts as free on the GPU, so an
        // expert the CPU would answer faster (few tokens: a short chunk, the agent's per-turn suffix) must not be
        // prefetched, or its 9.4 MB copy lands on the critical path (64 new tokens: 2.3 s -> 0.7 s; BNK_DS_PF_GUESS_ALL=1
        // prefetches every guessed expert as before)
        static const bool guess_all = env_int("BNK_DS_PF_GUESS_ALL", 0) != 0;
        const int min_cnt = guess_all ? 1 : std::max(1, (int) std::ceil(t_pcie / std::max(1e-9, t_tok)) - 1);
        std::vector<int> order;
        for (int e = 0; e < NE; ++e)
            if (cnt2[e] >= min_cnt && !cache_.is_resident_now(il + 1, e)) order.push_back(e);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return cnt2[a] > cnt2[b]; });
        pf_prefetch(il + 1, order, guess_bufs);
    } else {
        pf_prefetch(il + 1, {}, 0);
    }
    g_prof.enqueue += now_ms() - tp;
    g_prof.gpu_pairs += P - (int64_t) cpu_tasks.size();
    g_prof.cpu_pairs += (int64_t) cpu_tasks.size();
    // the CPU part while the GPU works through the queue
    const float * extra = nullptr;
    if (!cpu_tasks.empty()) {
        CUDA_CHECK(cudaEventSynchronize(p.xready));
        for (auto & t : cpu_tasks) t.w = p.h_w[t.t * k + t.slot];
        for (const auto & t : cpu_tasks)
            if (!store_->blob(il, t.expert)) throw std::runtime_error("prefill: an expert without a host copy was sent to the CPU");
        const double tc = now_ms();
        if (compact) {
            std::vector<ExpertTask> ct = cpu_tasks;   // the tasks on the compact rows
            for (auto & t : ct) t.t = p.h_cpu_map[t.t];
            cpu_->run(il, M, p.h_x, ct, p.h_cpu);
        } else
            cpu_->run(il, N, p.h_x, cpu_tasks, p.h_cpu);
        const double ms = now_ms() - tc;
        // Only adapt single-GPU pf_cpu_scale_ when running without multi-stage mutex contention so the
        // contention multiplier (or BNK_DS_PF_CPU_MULT) is never cancelled out by pf_update_costs().
        if (contention <= 1.01) {
            p.cpu_meas_ms = ms;
            p.cpu_pred_ms = cpu_total;
        }
        g_prof.cpu += ms;
        {
            std::lock_guard<std::mutex> lk(head_->stats_mu_);
            head_->times.cpu_experts_ms += ms;
            head_->times.misses += (int64_t) cpu_tasks.size();
            head_->layer_misses[il] += (int64_t) cpu_tasks.size();
        }
        ds_rows_from_host(p.d_h_cpu, p.d_h_cpu_map, p.cpu.p, N, E, st_);
        extra = p.cpu.p;
    }
    // per token: the shared expert + the CPU part + its GPU experts
    moe_gather_sum(p.dd, p.inv, p.w, N, k, E, p.shared.p + (size_t) row0 * E, nullptr, extra, p.moe, st_);
}

// the logits of the group's last token (row 0 of the decode logits, last_T = 1)
void DsEngine::pf_head(int N) {
    const DsConfig & c = model_.ds;
    auto & p = pf_;
    ds_hc_pre(p.res.p + (size_t) (N - 1) * c.hc_dim(), pre_ + (size_t) (N - 1) * c.hc, mixed_, 1, c.hc, c.n_embd, st_);
    rmsnorm_rows(mixed_, F(model_.output_norm), xn_, 1, c.n_embd, c.n_embd, c.n_embd, c.eps, st_);
    quantize_act(xn_, c.n_embd, 1, c.n_embd, act_, st_);
    gemv(model_.output, &act_, nullptr, 0, 1, logits_, c.n_vocab, false, st_);
}

// ------------------------------------------------------------------------------------------------ the skip
// A long prompt's skip (docs/PREFILL-SKIP-PLAN.md, Project Maya #318): on V4.1 the layers from the first ratio-1 layer
// (20) on read the earlier positions only through that layer's compressed KV and index keys, and each looks back one
// window more than the layer before. So only the prompt's last (n_layer - yl) (window - 1) + window rows (2,668) need
// those layers for the last row's logits and the rings decode reads to be what the full work gives; the rows before
// need the layers before yl and yl's compressed KV. -1: no skip (BNK_DS_SKIP=0, another geometry, or a stage after
// the skip layer's that would need its rows).
int DsEngine::skip_layer() const {
    static const bool on = env_int("BNK_DS_SKIP", 1) != 0;
    const DsConfig & c = model_.ds;
    if (!on || pf_max_ <= 0) return -1;
    int yl = -1;
    for (int il = 0; il < c.n_layer && yl < 0; ++il)
        if (c.ratio[il] == 1) yl = il;
    if (yl <= 0 || !c.is_kv_src(yl) || c.cand_src > yl) return -1;
    for (int il = yl + 1; il < c.n_layer; ++il)
        if (c.ratio[il] != 1 || c.kv_src[il] != yl) return -1;
    for (int il : c.engram_layers)
        if (il >= yl) return -1;
    const DsEngine * s = head_;
    while (s && !s->owns(yl)) s = s->next_.get();
    return s ? yl : -1;
}

// the rows that go through every layer: one window by default, as DeepSeek's own serving replays the last 128 (not
// exact: the windows of layers 21-39 over the rows before the cut are empty; the copy test and the retrieval check of
// docs/PREFILL-SKIP-PLAN.md found no loss, the retrieval check's answers identical to the full work's 25/25).
// BNK_DS_SKIP_KEEP=N: N rows (at least a window); 0: the exact cone, (n_layer - yl) (window - 1) + window = 2,668
int DsEngine::skip_keep() const {
    const DsConfig & c = model_.ds;
    const int yl = skip_layer();
    if (yl < 0) return 0;
    static const int keep_env = env_int("BNK_DS_SKIP_KEEP", -1);
    return keep_env == 0 ? (c.n_layer - yl) * (c.window - 1) + c.window : std::max(keep_env, c.window);
}

// Push newly compressed rows [pos0/ratio, (pos0+N)/ratio) of any KV source mirrored by downstream stages.
void DsEngine::pf_push_kv(int pos0, int N, int lend) {
    if (kv_push_srcs_.empty() || !next_) return;
    const DsConfig & c = model_.ds;
    const int D = c.head_dim, ID = c.idx_dim;
    const size_t qh_row_b = ds_bnkv_qh_row_bytes(kv_mode(), D);
    Seq & src = *cur_;
    Seq & dst = *next_->cur_;
    for (int ks : kv_push_srcs_) {
        if (ks >= lend) continue;
        const int ratio = c.ratio[ks];
        const size_t row0 = (size_t) pos0 / ratio;
        const size_t row1 = (size_t) (pos0 + N) / ratio;
        if (row1 <= row0) continue;
        const size_t n_rows = row1 - row0;
        CUDA_CHECK(cudaMemcpyPeerAsync(dst.ikc[ks].p + row0 * ID, next_->dev_, src.ikc[ks].p + row0 * ID, dev_,
                                       n_rows * ID * sizeof(half), st_));
        if (kv_bnkv()) {
            CUDA_CHECK(cudaMemcpyPeerAsync(dst.ckc_q4[ks].p + row0 * (D / 2), next_->dev_,
                                           src.ckc_q4[ks].p + row0 * (D / 2), dev_, n_rows * (D / 2), st_));
            if (kv_bnkv_zh())
                CUDA_CHECK(cudaMemcpyPeerAsync(dst.ckc_qh[ks].p + row0 * qh_row_b, next_->dev_,
                                               src.ckc_qh[ks].p + row0 * qh_row_b, dev_, n_rows * qh_row_b, st_));
            CUDA_CHECK(cudaMemcpyPeerAsync(dst.ckc_sc[ks].p + row0 * 2, next_->dev_, src.ckc_sc[ks].p + row0 * 2, dev_,
                                           n_rows * 2 * sizeof(half), st_));
            if (!kv_bnkv_zh())
                CUDA_CHECK(cudaMemcpyAsync(dst.ckc_host[ks] + row0 * D, src.ckc_host[ks] + row0 * D,
                                           n_rows * D * sizeof(half), cudaMemcpyDefault, st_));
        } else {
            CUDA_CHECK(cudaMemcpyPeerAsync(dst.ckc[ks].p + row0 * D, next_->dev_, src.ckc[ks].p + row0 * D, dev_,
                                           n_rows * D * sizeof(half), st_));
        }
    }
}

void DsEngine::pf_post_stage(const int32_t * tokens, int N, int buf, double c0, bool skip, bool use_helper, bool layer_cone,
                             bool release_after, int swa_lo_dec) {
    // Pre-gather downstream stage's Layer 14 Engram rows into its ping-pong slot[buf] while THIS stage runs its
    // 3+ seconds of layers (the previous group on buf already completed on next_ before this stage's prior post!).
    if (next_ && next_->pf_.eg_pre_worker[buf]) next_->pf_engram_pregather_start(pos(), N, buf);
    prefill_group_here(tokens, N, buf, skip, use_helper, layer_cone, swa_lo_dec);
    if (next_) {
        next_->pf_worker_->wait();
        pf_send_p2p();
        next_->pf_worker_->post([next = next_.get(), tokens, N, buf, c0, skip, use_helper, layer_cone, release_after, swa_lo_dec]() {
            next->pf_post_stage(tokens, N, buf, c0, skip, use_helper, layer_cone, release_after, swa_lo_dec);
        });
        if (release_after && pf_elastic_ && pf_on_) pf_release();
    } else {
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        head_->times.total_ms += now_ms() - c0;
    }
}

void DsEngine::pf_wait_all() {
    for (DsEngine * s = next_.get(); s; s = s->next_.get()) {
        if (s->pf_worker_) s->pf_worker_->wait();
        for (int i = 0; i < 2; ++i)
            if (s->pf_.eg_pre_worker[i]) s->pf_.eg_pre_worker[i]->wait();
    }
}

// ------------------------------------------------------------------------------------------------ a group
void DsEngine::prefill_group(const int32_t * tokens, int N, bool skip, bool use_helper, bool layer_cone, int swa_lo_dec) {
    const double t0 = now_ms();
    for (DsEngine * s = this; s; s = s->next_.get()) {
        s->prefill_group_here(tokens, N, 0, skip, use_helper, layer_cone, swa_lo_dec);
        s->pf_send_p2p();
    }
    last_T = 1;
    std::lock_guard<std::mutex> lk(stats_mu_);
    times.total_ms += now_ms() - t0;
}

void DsEngine::prefill_group_here(const int32_t * tokens, int N, int buf, bool skip, bool use_helper, bool layer_cone,
                                  int swa_lo_dec) {
    cache_.wait_exchanges(st_);   // the exchange's copies settle before a prompt group reads the cache
    DeviceScope dsc(dev_);
    join_commit_here();
    const DsConfig & c = model_.ds;
    const int E = c.n_embd, HC = c.hc_dim();
    auto & p = pf_;
    if (N < 1 || N > pf_group_) throw std::runtime_error("prefill_group: bad size");
    if (cur_->pending_T) throw std::runtime_error("prefill_group: a verify window is pending");
    if (pos() + N > opt_.max_ctx) throw std::runtime_error("context full");
    const double t0 = now_ms();
    struct ActiveGuard {
        std::atomic<int> & c;
        bool active;
        ActiveGuard(std::atomic<int> & c_, bool a) : c(c_), active(a) { if (active) c.fetch_add(1, std::memory_order_relaxed); }
        ~ActiveGuard() { if (active) c.fetch_sub(1, std::memory_order_relaxed); }
    } active_guard(head_->pf_active_stages_, N >= 512);
    g_prof = PfProf{};
    { std::lock_guard<std::mutex> lk(head_->stats_mu_); pf_eg_ms_ = 0; }
    const int pos0 = pos();
    p.bnkv_staged_ks = -1;
    p.bnkv_staged_rows = 0;
    p.bnkv_staged_seq = nullptr;
    ensure_ctx_here(pos0 + N + kMaxWindow);
    cur_->history.insert(cur_->history.end(), tokens, tokens + N);
    // image cells (negative placeholder ids, src/vision/images.h): the encoder's rows replace their embeddings, they route
    // with the vision bias and take no Engram contribution (the reference's image_mask)
    p.vl_on = std::any_of(tokens, tokens + N, is_image_id);
    if (p.vl_on) {
        if (!probs_b_vl_.p || !head_->images()) throw std::runtime_error("the prompt has images but no vision encoder is loaded (--mmproj)");
        std::vector<uint8_t> vl(N);
        for (int i = 0; i < N; ++i) vl[i] = is_image_id(tokens[i]) ? 1 : 0;
        CUDA_CHECK(cudaMemcpyAsync(p.vl.p, vl.data(), (size_t) N, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));   // (pageable source)
    }
    // a skipped group: the layers before the skip layer, then its compressed KV only (yl < 0: as usual)
    const int yl = skip ? skip_layer() : -1;
    if (skip && yl < 0) throw std::runtime_error("prefill_group: a skipped group without a skip layer");
    const bool stage_helps = use_helper && pl0_ >= 0 && help_on_ && (yl < 0 || pl0_ <= yl);
    if (yl >= 0 && l0_ > yl && !stage_helps) {
        for (int l2 = l0_; l2 < l1_; ++l2) CUDA_CHECK(cudaMemsetAsync(cur_->ring[l2].p, 0, cur_->ring[l2].n * sizeof(half), st_));
        pf_push_kv(pos0, N, l0_);
        CUDA_CHECK(cudaStreamSynchronize(st_));
        cur_->pending_T = 0;
        return;
    }
    // with the prompt helper a skipped group stops at hand_ on stages that hand off and starts at pl0_ on helper stages
    const int lstart = stage_helps ? pl0_ : l0_;
    const int hand = (use_helper && hand_ >= 0 && hand_ > lstart) ? hand_ : -1;
    const int stage_top = stage_helps && l0_ > yl ? pl1_ : l1_;
    const int lend = hand >= 0 ? hand : yl >= 0 ? std::min(stage_top, yl + 1) : l1_;
    const int cone_start = layer_cone && l1_ > skip_layer() ? skip_layer() : -1;
    if (cone_start >= 0 && env_int("BNK_DS_PF_CONE_TRACE", 0))
        fprintf(stderr, "bnk: DeepSeek prefill cone GPU %d: layer %d keeps %d rows, layer %d keeps %d rows\n",
                dev_, cone_start, N, lend - 1, N - (lend - 1 - cone_start) * (c.window - 1));
    pf_lend_ = hand >= 0 ? hand : yl >= 0 ? std::min(stage_top, yl) : l1_;   // (pf_moe's guessed prefetch: none past this stage or into the skip layer)
    // the chunks: pf_max_ rows each, the remainder last
    const int nc = (N + pf_max_ - 1) / pf_max_;
    std::vector<int> csz(nc), coff(nc);
    for (int i = 0; i < nc; ++i) { coff[i] = i * pf_max_; csz[i] = std::min(pf_max_, N - coff[i]); }
    {
        std::vector<int32_t> ps((size_t) nc * p.n_sub, 0);
        for (int i = 0; i < nc; ++i) {
            p.h_par[i] = WinParams{pos0 + coff[i], csz[i], ++seq_, 0};
            for (int j = 0; j < p.n_sub; ++j) ps[(size_t) i * p.n_sub + j] = pos0 + coff[i] + j * p.score_rows;
        }
        CUDA_CHECK(cudaMemcpyAsync(p.d_par, p.h_par, (size_t) nc * sizeof(WinParams), cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(p.pos.p, ps.data(), ps.size() * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));   // (pageable source)
    }
    // the Engram rows of this stage's Engram layers, gathered on a thread while the earlier layers run: the earliest
    // layer first, a chunk at a time (each chunk of a layer waits only for its own rows).
    // If downstream pre-gather already filled eg_rows_slot[buf] while the previous stage ran (~3 s ahead), wait for
    // it (~0 ms) and skip redundant on-demand gathering completely!
    const int n_eg = (int) c.engram_layers.size();
    std::vector<int> eg_ready((size_t) n_eg * nc, 0);
    std::mutex eg_mu;
    std::condition_variable eg_cv;
    std::thread eg_th;
    p.eg_active_buf = 0;
    bool eg_pre_hit = false;
    if (p.eg_pre_worker[buf]) {
        const double tj = now_ms();
        p.eg_pre_worker[buf]->wait();
        if (p.eg_pre_pos0[buf] == pos0 && p.eg_pre_N[buf] == N) {
            eg_pre_hit = true;
            p.eg_active_buf = buf;
            if (g_pf_prof) g_prof.eg_wait += now_ms() - tj;
        }
    }
    if (p.eg_rows && !eg_pre_hit) {
        std::vector<int> order;
        for (int e = 0; e < n_eg; ++e) if (c.engram_layers[e] >= lstart && c.engram_layers[e] < lend) order.push_back(e);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return c.engram_layers[a] < c.engram_layers[b]; });
        if (!order.empty())
            eg_th = std::thread([&, order, N, nc]() {
                for (int e : order) {
                    if (N <= 4096) {
                        // Gather the entire group in ONE deduplicated, file-offset-sorted pass (eliminates
                        // cross-chunk duplicate Engram lookups too!).
                        pf_engram_gather(N, e, 0, N);
                        {
                            std::lock_guard<std::mutex> lk(eg_mu);
                            for (int i = 0; i < nc; ++i) eg_ready[(size_t) e * nc + i] = 1;
                        }
                        eg_cv.notify_all();
                    } else {
                        for (int i = 0; i < nc; ++i) {
                            pf_engram_gather(N, e, coff[i], coff[i] + csz[i]);
                            { std::lock_guard<std::mutex> lk(eg_mu); eg_ready[(size_t) e * nc + i] = 1; }
                            eg_cv.notify_all();
                        }
                    }
                }
            });
    }
    auto eg_join = [&](int il, int i) {
        const int e = c.engram_index(il);
        if (e < 0 || !eg_th.joinable()) return;
        const double tj = now_ms();
        std::unique_lock<std::mutex> lk(eg_mu);
        eg_cv.wait(lk, [&]() { return eg_ready[(size_t) e * nc + i] != 0; });
        g_prof.eg_wait += now_ms() - tj;
    };
    struct EgJoin { std::thread & t; ~EgJoin() { if (t.joinable()) t.join(); } } eg_guard{eg_th};
    pre_ = p.pre_a;
    pre_next_ = p.pre_b;
    if (first()) {
        const int32_t * tk = tokens;
        std::vector<int32_t> mapped;
        if (p.vl_on) {   // image cells start from the image token's row (then the encoder's rows replace it)
            images_->encode_all(tokens, N);
            mapped.assign(tokens, tokens + N);
            for (auto & t : mapped) if (is_image_id(t)) t = image_token_;
            tk = mapped.data();
        }
        CUDA_CHECK(cudaMemcpyAsync(p.tok.p, tk, (size_t) std::min(N, pf_max_) * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        for (int i = 0; i < nc; ++i) {   // the token table rows, a chunk at a time through the chunk buffers
            if (i) {
                CUDA_CHECK(cudaMemcpyAsync(p.tok.p, tk + coff[i], (size_t) csz[i] * 4, cudaMemcpyHostToDevice, st_));
                CUDA_CHECK(cudaStreamSynchronize(st_));
            }
            dequant_gather(model_.tok_embd, p.tok, csz[i], p.mixed, st_);
            if (p.vl_on) images_->put_rows(cur_->history, pos0 + coff[i], csz[i], p.mixed.p, st_);
            hc_init(p.mixed, p.res.p + (size_t) coff[i] * HC, csz[i], c.hc, E, st_);
        }
        ds_onehot(pre_, N, c.hc, st_);
    } else if (pf_p2p_) {
        // Zero-buffer direct P2P: previous stage already wrote directly into p.res and p.pre_a (pre_)!
        static const bool compact_idx = env_int("BNK_DS_INDEX_COMPACT", 1) != 0;
        if (need_cand_in_ && yl < 0 && n_blocks_max_ > 0) {
            if (compact_idx && c.cand_blocks > 0 && pf_cand_ids_in_[buf] && p.cand_ids.p) {
                CUDA_CHECK(cudaMemcpyAsync(p.cand_ids.p, pf_cand_ids_in_[buf],
                                           (size_t) N * c.cand_blocks * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
                CUDA_CHECK(cudaMemcpyAsync(p.cand_cnt.p, pf_cand_ids_in_[buf] + (size_t) pf_group_ * c.cand_blocks,
                                           (size_t) N * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(p.cand.p, pf_cand_in_[buf],
                                           (size_t) N * ds_candidate_words(n_blocks_max_) * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, st_));
            }
        }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(p.res.p, pf_xfer_in_[buf], (size_t) N * HC * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(pre_, pf_xfer_in_[buf] + (size_t) pf_group_ * HC, (size_t) N * c.hc * 4, cudaMemcpyHostToDevice, st_));
        static const bool compact_idx = env_int("BNK_DS_INDEX_COMPACT", 1) != 0;
        if (need_cand_in_ && yl < 0 && n_blocks_max_ > 0) {
            if (compact_idx && c.cand_blocks > 0 && pf_cand_ids_in_[buf] && p.cand_ids.p) {
                CUDA_CHECK(cudaMemcpyAsync(p.cand_ids.p, pf_cand_ids_in_[buf],
                                           (size_t) N * c.cand_blocks * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
                CUDA_CHECK(cudaMemcpyAsync(p.cand_cnt.p, pf_cand_ids_in_[buf] + (size_t) pf_group_ * c.cand_blocks,
                                           (size_t) N * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(p.cand.p, pf_cand_in_[buf],
                                           (size_t) N * ds_candidate_words(n_blocks_max_) * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, st_));
            }
        }
    }
    double tl = now_ms();
    if (g_pf_prof) g_prof.setup += tl - t0 - g_prof.engram_host + prof_lap(st_, tl);
    // the first layer's first wave by rank, while its attention runs (BNK_DS_PF_PREFETCH buffers; the later layers'
    // prefetches follow their guessed routing)
    // (a short group routes few tokens to each expert: the CPU answers most of them faster than the link, so the
    // rank-ordered prefetch only pays for groups of BNK_DS_PF_RANK_MIN (1,024) tokens or more)
    static const int rank_bufs = std::max(0, std::min(2, env_int("BNK_DS_PF_PREFETCH", 1)));
    static const int rank_min = env_int("BNK_DS_PF_RANK_MIN", 1024);
    p.pre_layer = -1;
    if (head_->pf_ep_active_) {
        std::vector<DsEngine *> gpus;
        gpus.push_back(this);
        for (DsEngine * s = head_; s; s = s->next_.get())
            if (s != this) gpus.push_back(s);
        for (DsEngine * g : gpus) g->pf_.pre_layer = -1;
        if (!pf_rank_.empty() && N >= rank_min && lstart != yl) {
            std::vector<std::vector<int>> rank_g(gpus.size());
            size_t rr = 0;
            for (int e : pf_rank_[lstart]) {
                if (cache_.is_resident_now(lstart, e)) continue;
                if (store_->blob(lstart, e)) rank_g[(rr++) % gpus.size()].push_back(e);
                else rank_g[0].push_back(e);
            }
            for (size_t g = 0; g < gpus.size(); ++g)
                gpus[g]->pf_prefetch(lstart, rank_g[g], rank_bufs, g > 0);
        }
    } else if (!pf_rank_.empty() && N >= rank_min && lstart != yl) {
        pf_prefetch(lstart, pf_rank_[lstart], rank_bufs);
    }
    static const bool pf_mhc_gemm = env_int("BNK_DS_PF_MHC_GEMM", 1) != 0;
    static const bool skip_mask = env_int("BNK_DS_SKIP_MASK", 1) != 0;
    const int yl_cfg = skip_layer();
    for (int il = lstart; il < lend; ++il) {
        const DsLayer & L = model_.layers[il];
        if (il == yl) {   // the skipped rows' compressed KV and index keys; the window rings of the layers from here
                          // on hold no positions of them (zeroed: only rows within the cone read those slots)
            for (int l2 = yl; l2 < l1_; ++l2)
                if (cur_->ring[l2].p)
                    CUDA_CHECK(cudaMemsetAsync(cur_->ring[l2].p, 0, cur_->ring[l2].n * sizeof(half), st_));
            for (int i = 0; i < nc; ++i) {
                const int n = csz[i];
                float * res_c = p.res.p + (size_t) coff[i] * HC, * pre_c = pre_ + (size_t) coff[i] * c.hc;
                if (pf_mhc_gemm) {
                    ds_hc_pre_norm_f16(res_c, pre_c, F(L.attn_norm), p.xnc, nullptr, nullptr, n, c.hc, E, c.eps, st_);
                } else {
                    ds_hc_pre(res_c, pre_c, p.mixed, n, c.hc, E, st_);
                    rmsnorm_rows(p.mixed, F(L.attn_norm), p.xnc, n, E, E, E, c.eps, st_);
                }
                pf_kv_only(il, i, n);
            }
            g_prof.attn += prof_lap(st_, tl);
            break;
        }
        // The shared decoder latents were produced at cone_start. Each later layer needs only
        // its suffix plus the local-window reach of the layer after it.
        const int row0 = cone_start >= 0 && il > cone_start ? (il - cone_start) * (c.window - 1) : 0;
        const int swa_lo_layer = (skip_mask && swa_lo_dec > 0 && yl_cfg >= 0 && il >= yl_cfg) ? swa_lo_dec : 0;
        for (int i = row0 / pf_max_; i < nc; ++i) {
            const int start = std::max(row0, coff[i]);
            const int trim = start - coff[i];
            const int n = csz[i] - trim;
            if (trim)
                ds_prefill_positions(&p.d_par[i].pos0, p.pos.p + i * p.n_sub, p.n_sub, pos0 + start, p.score_rows, st_);
            float * res_c = p.res.p + (size_t) start * HC, * pre_c = pre_ + (size_t) start * c.hc;
            if (c.engram_index(il) >= 0) {
                eg_join(il, i);
                pf_engram(il, i, n);
            }
            if (!tgt_index_.empty() && tgt_index_[il] >= 0)   // the DSpark drafter's capture (the prompt's tail seeds its rings)
                ds_hc_mean_ring(res_c, tgt_.p + (size_t) tgt_index_[il] * E, (int64_t) spark_->n_targets() * E, n, c.hc, E,
                                &p.d_par[i].pos0, kDsRing, st_);
            if (pf_mhc_gemm) {
                ds_hc_pre_norm_f16(res_c, pre_c, F(L.attn_norm), p.xnc, nullptr, p.hc_rss, n, c.hc, E, c.eps, st_);
                ds_hc_mixes_gemm(gemm_, res_c, F(L.hc_attn_fn), F(L.hc_attn_scale), F(L.hc_attn_base), p.attn_pre, p.postc,
                                 p.combc, n, c.hc, E, c.eps, c.hc_eps, c.sinkhorn, p.hc_dots, p.hc_rss, st_);
            } else {
                ds_hc_mixes(res_c, F(L.hc_attn_fn), F(L.hc_attn_scale), F(L.hc_attn_base), p.attn_pre, p.postc, p.combc, n, c.hc, E, c.eps,
                            c.hc_eps, c.sinkhorn, st_);
                ds_hc_pre(res_c, pre_c, p.mixed, n, c.hc, E, st_);
                rmsnorm_rows(p.mixed, F(L.attn_norm), p.xnc, n, E, E, E, c.eps, st_);
            }
            pf_attn(il, i, n, pos0 + start, trim, swa_lo_layer, false);
            if (pf_mhc_gemm) {
                ds_hc_post_pre_norm_f16(p.out, res_c, p.postc, p.combc, p.attn_pre, F(L.ffn_norm),
                                        p.xn.p + (size_t) start * E, nullptr, p.hc_rss, n, c.hc, E, c.eps, st_);
                ds_hc_mixes_gemm(gemm_, res_c, F(L.hc_ffn_fn), F(L.hc_ffn_scale), F(L.hc_ffn_base),
                                 pre_next_ + (size_t) start * c.hc, p.post.p + (size_t) start * c.hc,
                                 p.comb.p + (size_t) start * c.hc * c.hc, n, c.hc, E, c.eps, c.hc_eps, c.sinkhorn,
                                 p.hc_dots, p.hc_rss, st_);
            } else {
                ds_hc_post(p.out, res_c, p.postc, p.combc, n, c.hc, E, st_);
                ds_hc_mixes(res_c, F(L.hc_ffn_fn), F(L.hc_ffn_scale), F(L.hc_ffn_base), pre_next_ + (size_t) start * c.hc,
                            p.post.p + (size_t) start * c.hc, p.comb.p + (size_t) start * c.hc * c.hc, n, c.hc, E, c.eps, c.hc_eps,
                            c.sinkhorn, st_);
                ds_hc_pre(res_c, p.attn_pre, p.mixed, n, c.hc, E, st_);
                rmsnorm_rows(p.mixed, F(L.ffn_norm), p.xn.p + (size_t) start * E, n, E, E, E, c.eps, st_);
            }
            pf_shared(il, start, n);
        }
        g_prof.attn += prof_lap(st_, tl);
        pf_moe(il, N - row0, row0);
        ds_hc_post(p.moe, p.res.p + (size_t) row0 * HC, p.post.p + (size_t) row0 * c.hc,
                   p.comb.p + (size_t) row0 * c.hc * c.hc, N - row0, c.hc, E, st_);
        std::swap(pre_, pre_next_);
        g_prof.gather += prof_lap(st_, tl);
    }
    if (eg_th.joinable()) eg_th.join();
    if (!(use_helper && hand >= 0)) pf_push_kv(pos0, N, lend);
    pf_p2p_pending_ = false;
    if (yl >= 0 && ((owns(yl) && hand < 0) || (stage_helps && yl >= pl0_ && yl < pl1_))) {   // a skipped group ends at the skip layer: no logits, downstream stages skip layers
    } else if (last_) pf_head(N);
    else if (next_ && next_->pf_p2p_) {
        // Zero-buffer direct P2P: pf_send_p2p() copies p.res + pre_ directly into next_->pf_.res/pre_a once next_ is idle!
        static const bool compact_idx = env_int("BNK_DS_INDEX_COMPACT", 1) != 0;
        if (send_cand_out_ && yl < 0 && n_blocks_max_ > 0) {
            if (compact_idx && c.cand_blocks > 0 && pf_cand_ids_out_[buf] && p.cand_ids.p) {
                CUDA_CHECK(cudaMemcpyAsync(pf_cand_ids_out_[buf], p.cand_ids.p,
                                           (size_t) N * c.cand_blocks * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
                CUDA_CHECK(cudaMemcpyAsync(pf_cand_ids_out_[buf] + (size_t) pf_group_ * c.cand_blocks, p.cand_cnt.p,
                                           (size_t) N * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(pf_cand_out_[buf], p.cand.p,
                                           (size_t) N * ds_candidate_words(n_blocks_max_) * sizeof(uint32_t),
                                           cudaMemcpyDeviceToHost, st_));
            }
        }
        pf_p2p_pending_ = true;
        pf_p2p_N_ = N;
        pf_p2p_pre_ = pre_;
    } else {
        CUDA_CHECK(cudaMemcpyAsync(pf_xfer_out_[buf], p.res.p, (size_t) N * HC * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(pf_xfer_out_[buf] + (size_t) pf_group_ * HC, pre_, (size_t) N * c.hc * 4, cudaMemcpyDeviceToHost, st_));
        static const bool compact_idx = env_int("BNK_DS_INDEX_COMPACT", 1) != 0;
        if (send_cand_out_ && yl < 0 && n_blocks_max_ > 0) {
            if (compact_idx && c.cand_blocks > 0 && pf_cand_ids_out_[buf] && p.cand_ids.p) {
                CUDA_CHECK(cudaMemcpyAsync(pf_cand_ids_out_[buf], p.cand_ids.p,
                                           (size_t) N * c.cand_blocks * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
                CUDA_CHECK(cudaMemcpyAsync(pf_cand_ids_out_[buf] + (size_t) pf_group_ * c.cand_blocks, p.cand_cnt.p,
                                           (size_t) N * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(pf_cand_out_[buf], p.cand.p,
                                           (size_t) N * ds_candidate_words(n_blocks_max_) * sizeof(uint32_t),
                                           cudaMemcpyDeviceToHost, st_));
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    g_prof.head += prof_lap(st_, tl);
    cur_->pending_T = 0;
    const double ms = now_ms() - t0;
    if (g_pf_prof)
        fprintf(stderr, "bnk: prompt group %d tokens, %d chunks, layers %d-%d: %.0f ms (%.0f tok/s); engram host (overlapped) %.0f wait %.0f, setup %.0f, "
                        "attention+dense %.0f, route %.0f, enqueue %.0f, cpu %.0f, gather/wait %.0f, head/out %.0f ms; %.0f MiB over PCIe "
                        "(%.1f us/MB), experts %lld resident %lld staged, pairs %lld gpu %lld cpu, cpu scale %.2f\n",
                N, nc, lstart, lend - 1, ms, N / (ms / 1000), (double) pf_eg_ms_, g_prof.eg_wait, g_prof.setup, g_prof.attn, g_prof.route, g_prof.enqueue,
                g_prof.cpu, g_prof.gather, g_prof.head, g_prof.copy_mb, pf_pcie_us_mb_, (long long) g_prof.resident, (long long) g_prof.staged,
                (long long) g_prof.gpu_pairs, (long long) g_prof.cpu_pairs, head_->pf_cpu_scale_);
    if (g_pf_prof)
        fprintf(stderr, "bnk: prompt transfers %d tokens, layers %d-%d: %.1f MiB host, %.1f MiB peer, "
                        "%.1f of %.1f MiB prefetched used\n",
                N, lstart, lend - 1, g_prof.copy_mb, g_prof.peer_mb, g_prof.prefetch_used_mb, g_prof.prefetch_mb);
    std::lock_guard<std::mutex> lk(head_->stats_mu_);
    pf_ms_ += ms;
    pf_tokens_ += N;
}

// ------------------------------------------------------------------------------------------------ the helper
// The helper stage's mirror of layers [pl0_, pl1_) and their owner stage's own state, for positions [0, n):
// each layer's window ring, the kv sources' compressed KV and index keys (n / ratio rows) and open groups.
void DsEngine::help_sync(bool to_helper, int n) {
    const DsConfig & c = model_.ds;
    const int D = c.head_dim, ID = c.idx_dim;
    for (DsEngine * h = next_.get(); h; h = h->next_.get()) {
        if (h->pl0_ < 0 || h->pl1_ <= h->pl0_ || !h->help_on_) continue;
        if (to_helper) h->ensure_ctx_here(n + kMaxWindow);
        const double t0 = now_ms();
        size_t total = 0;
        for (int il = h->pl0_; il < h->pl1_; ++il) {
            DsEngine * own = owner_of(il);
            if (!own || own == h) continue;
            DsEngine * src = to_helper ? own : h, * dst = to_helper ? h : own;
            DeviceScope dsc(src->dev_);
            cudaStream_t st = src->st_;
            auto copy = [&](void * d, const void * s, size_t bytes) {
                if (bytes) CUDA_CHECK(cudaMemcpyPeerAsync(d, dst->dev_, s, src->dev_, bytes, st));
            };
            Seq & a = *src->cur_, & b = *dst->cur_;
            copy(b.ring[il].p, a.ring[il].p, (size_t) kDsRing * D * sizeof(half));
            total += (size_t) kDsRing * D * sizeof(half);
            if (!c.is_kv_src(il)) continue;
            const size_t rows = (size_t) n / c.ratio[il];
            if (kv_bnkv()) {
                const size_t qh_row_b = ds_bnkv_qh_row_bytes(kv_mode(), D);
                copy(b.ckc_q4[il].p, a.ckc_q4[il].p, rows * (D / 2));
                if (kv_bnkv_zh()) copy(b.ckc_qh[il].p, a.ckc_qh[il].p, rows * qh_row_b);
                copy(b.ckc_sc[il].p, a.ckc_sc[il].p, rows * 2 * sizeof(half));
                if (!kv_bnkv_zh() && rows) CUDA_CHECK(cudaMemcpyAsync(b.ckc_host[il], a.ckc_host[il], rows * D * sizeof(half), cudaMemcpyDefault, st));
                total += rows * (D / 2 + qh_row_b + 4);
            } else {
                copy(b.ckc[il].p, a.ckc[il].p, rows * D * sizeof(half));
                total += rows * D * sizeof(half);
            }
            copy(b.ikc[il].p, a.ikc[il].p, rows * ID * sizeof(half));
            total += rows * ID * sizeof(half);
            if (c.ratio[il] > 1) {
                copy(b.st_kv[il].p, a.st_kv[il].p, (size_t) (c.ratio[il] - 1) * D * sizeof(float));
                copy(b.st_sc[il].p, a.st_sc[il].p, (size_t) (c.ratio[il] - 1) * D * sizeof(float));
            }
        }
        for (DsEngine * st_sync = this; st_sync; st_sync = st_sync->next_.get()) {
            DeviceScope dsc(st_sync->dev_);
            CUDA_CHECK(cudaStreamSynchronize(st_sync->st_));
        }
        if (kv_bnkv() && !to_helper) {
            for (int il = h->pl0_; il < h->pl1_; ++il) {
                DsEngine * dst = owner_of(il);
                if (!dst || !c.is_kv_src(il) || !dst->cur_->ckc_cache_tag[il].p) continue;
                DeviceScope dsd(dst->dev_);
                ds_bnkv_cache_reset(DsBnkvCache{dst->cur_->ckc_cache[il].p, dst->cur_->ckc_cache_tag[il].p,
                                                dst->cur_->ckc_cache_stamp[il].p, dst->bnkv_miss_tok_.p,
                                                dst->bnkv_miss_cnt_.p, dst->bnkv_miss_bits_.p, dst->bnkv_step_ctr_.p},
                                    dst->st_);
                CUDA_CHECK(cudaStreamSynchronize(dst->st_));
            }
        }
        if (g_pf_prof)
            fprintf(stderr, "bnk: GPU %d prompt helper: layers %d-%d's state for %d positions %s (%.1f MiB) in %.1f ms\n",
                    h->dev_, h->pl0_, h->pl1_ - 1, n, to_helper ? "to helper" : "back to owner",
                    total / 1048576.0, now_ms() - t0);
    }
}

// ------------------------------------------------------------------------------------------------ the prompt
void DsEngine::prefill(const std::vector<int32_t> & tokens) {
    const size_t n = tokens.size();
    if (n == 0) return;
    const int orig_slot = current_slot();
    if (on_prefill_progress) {
        on_prefill_progress(0, n);
        if (current_slot() != orig_slot) select(orig_slot);
    }
    if (pf_max_ <= 0 && std::any_of(tokens.begin(), tokens.end(), is_image_id))
        throw std::runtime_error("images need the prompt path (--prefill-chunk)");
    size_t i = 0;
    if (pf_max_ > 0) {
        // Ensure every stage's elastic KV buffers cover the entire prompt up front so concurrent peer-mirroring
        // across pipelined stages never races with map_ctx.
        ensure_ctx(pos() + (int) n + kMaxWindow);
        // a long prompt's skip: the rows before its last skip_keep() go through the layers before the skip layer only
        // (their own groups: the cut is a group boundary), BNK_DS_SKIP_MIN (2,048) of them at least: the cut costs
        // stage 0 a group boundary (each streamed expert read once more), so 1,428 skipped rows of a 4K prompt lost 5%
        // (690 -> 659 tok/s) while 5,524 of an 8K one gained 35%
        static const int skip_min = std::max(1, env_int("BNK_DS_SKIP_MIN", 2048));
        // image cells go through prompt groups however few the rows after them (their embeddings are put in there)
        size_t img_end = 0;
        for (size_t k = n; k > 0 && !img_end; --k)
            if (is_image_id(tokens[k - 1])) img_end = k;
        const size_t keep = (size_t) skip_keep();
        const size_t cut = keep > 0 && n >= keep + (size_t) skip_min ? n - keep : 0;
        const int swa_lo_tail = cut > 0 ? pos() + (int) cut : 0;
        // Hybrid EP3 / Pipeline selection:
        // - For 1-2 groups (cut <= 2 * pf_group_, i.e. 512..16K), EP3 collaborates on EVERY layer across all S
        //   independent PCIe 3.0 x16 links + CPU, eliminating 40-67% pipeline bubbles and 611 ms helper borrow/restore.
        // - For 3+ full groups (32K+), 3-stage pipeline+helper overlaps attention+Engram+dense+MoE across all 3 GPUs
        //   simultaneously with zero activation P2P traffic.
        // BNK_DS_PF_EP=1 forces EP3 for all sizes; BNK_DS_PF_EP=0 disables EP3.
        static const int ep_env = env_int("BNK_DS_PF_EP", -1);
        static const size_t ep_max_cut = (size_t) env_int("BNK_DS_PF_EP_MAX", 24576);
        const bool ep_ok = (stages() >= 2) && all_p2p_;
        const bool use_ep = ep_ok && (ep_env > 0 || (ep_env < 0 && cut <= std::min(ep_max_cut, (size_t) 2 * (size_t) pf_group_)));
        // several stages: each non-head stage runs its own worker so all N PCIe links stream experts concurrently
        static const bool pipe = !getenv("BNK_PIPE_PROMPT") || atoi(getenv("BNK_PIPE_PROMPT")) != 0;
        const bool pipeline = !use_ep && next_ && pipe;
        if (pipeline) {
            for (DsEngine * s = next_.get(); s; s = s->next_.get())
                if (!s->pf_worker_) s->pf_worker_ = std::make_unique<Worker>();
        }
        static const bool cone = env_int("BNK_DS_PF_LAYER_CONE", 0) != 0;
        // Shrink only a single, full exact-retention tail. Earlier groups still build every shared latent.
        const bool use_cone = cone && cut && env_int("BNK_DS_SKIP_KEEP", -1) == 0 && keep <= (size_t) pf_group_;
        const DsConfig & dc = model_.ds;
        // Full-duplex prompt-seeded direct-DMA warmup: 3 swaps/layer (~70 ms) for n >= 2048, 2 swaps/layer (~45 ms)
        // for 512..2047 so follow-up turns keep both fast TTFT and hot decode expert residency!
        static const int warmup_swaps = env_int("BNK_DS_WARMUP_SWAPS", 3);
        const int eff_warmup = (n >= 2048) ? warmup_swaps : (n >= 512 ? std::min(2, warmup_swaps) : 0);
        const bool collect_counts = adapt_every_ > 0 && eff_warmup > 0;
        if (collect_counts) pf_prompt_counts_.assign((size_t) dc.n_layer * dc.n_expert, 0u);
        else pf_prompt_counts_.clear();
        // groups of even size: on 3-stage pipelines, dynamically cap group size by prompt length so 32K stays at
        // 3 groups (G=6, 10.9K/group), 52K runs 4 groups (G=7, 13K/group), and 96K-256K expands to full G=10
        // (20.5K/group) to cut PCIe expert streaming by ~38% without increasing 32K pipeline fill/drain bubbles.
        auto group_of = [&](size_t len, bool is_3gpu) {
            size_t eff_max = (size_t) pf_group_;
            if (!getenv("BNK_DS_PF_CHUNKS")) {
                if (use_ep) eff_max = std::min(eff_max, (size_t) pf_max_ * 4);
                else if (is_3gpu) {
                    if (len <= 40960) eff_max = std::min(eff_max, (size_t) pf_max_ * 6);
                    else if (len <= 73728) eff_max = std::min(eff_max, (size_t) pf_max_ * 7);
                }
            }
            size_t group = eff_max;
            if ((pipeline || use_ep) && len > eff_max) {
                size_t parts = (len + eff_max - 1) / eff_max;
                if (!use_ep && is_3gpu && parts < 3 && len >= 12288) parts = 3;
                group = (len + parts - 1) / parts;
                group = std::min<size_t>(eff_max, (group + 63) / 64 * 64);
            }
            return group;
        };
        bool posted = false;
        size_t handed = 0;
        int buf = 0;
        auto settle = [&]() {
            if (!posted) return;
            try { pf_wait_all(); } catch (...) {}
            posted = false;
        };
        // Elastic prefill workspace & staging acquisition (0 bytes mapped during decode -> +2.9 GiB/GPU for ExpertCache!)
        // Size arena_b + pf_xfer_dev_b_ to the actual max group chunks G_use needed by this prompt so short prompts
        // lend a fraction of the VRAM while 32K prompts automatically expand up to G=6 (12,288 tok/group)!
        // For very short prompts (< BNK_DS_PF_ELASTIC_MIN, default 256), decode windows beat lend/restore overhead.
        static const int elastic_min = env_int("BNK_DS_PF_ELASTIC_MIN", 256);
        const size_t pf_min_entry = pf_elastic_ ? (size_t) std::max(opt_.prefill_min, elastic_min) : (size_t) std::max(1, opt_.prefill_min);
        const bool will_use_pf = (cut > 0) || (n >= pf_min_entry) || (img_end > 0);
        // Once elastic prefill is already acquired (e.g. cut > 0), run the 128-token tail through pf_moe too
        // (using opt_.prefill_min, capped to keep when cut > 0 so SWA bounded-replay masking always applies)
        const size_t pf_min_eff = cut > 0 ? std::min<size_t>((size_t) std::max(1, opt_.prefill_min), keep)
                                          : (will_use_pf ? (size_t) std::max(1, opt_.prefill_min) : pf_min_entry);
        static const int help_min = std::max(0, env_int("BNK_DS_PF_HELP_MIN", 0));
        bool help = !use_ep && cut && n >= (size_t) help_min && hand_ >= 0 && has_helpers();
        const int yl_skip = cut ? skip_layer() : -1;
        size_t max_skip_N = 0, max_tail_N = 0;
        if (will_use_pf) {
            if (cut > 0) max_skip_N = std::min(cut, group_of(cut, help && stages() >= 3));
            if (n - cut >= pf_min_eff || cut < img_end)
                max_tail_N = std::min(n - cut, group_of(n - cut, false));
        }
        auto stage_g_use = [&](const DsEngine * s) -> std::tuple<int, size_t, int> {
            // Stages past skip_layer() that are not helping never run the large skipped groups (e.g. GPU 2 on 4K)
            // unless EP3 is active (where every GPU participates as a peer on every layer!).
            const bool runs_skip = cut > 0 && (use_ep || s->l0_ <= yl_skip || (help && s->pl0_ >= 0 && s->pl0_ <= yl_skip));
            const size_t my_N = runs_skip ? std::max(max_skip_N, max_tail_N) : max_tail_N;
            const int g = std::max(1, std::min(s->pf_.n_chunks_max, (int) ((my_N + pf_max_ - 1) / pf_max_)));
            const size_t stg = (g == 1 && my_N <= 512) ? (64ull << 20)
                             : (g <= 2)                ? (256ull << 20)
                                                       : 0;
            return {g, stg, (int) my_N};
        };
        bool pf_acquired = false;
        auto pf_acquire_all = [&]() {
            if (!pf_elastic_ || pf_acquired || !will_use_pf) return;
            std::vector<DsEngine *> sts;
            for (DsEngine * s = this; s; s = s->next_.get()) sts.push_back(s);
            std::exception_ptr ep;
            std::mutex ep_mu;
            if (sts.size() > 1) {
                std::vector<std::thread> th;
                for (DsEngine * s : sts) {
                    const auto [g, stg, my_n] = stage_g_use(s);
                    th.emplace_back([&, s, g, stg, my_n]() {
                        try { s->pf_acquire(g, stg, my_n); } catch (...) {
                            std::lock_guard<std::mutex> lk(ep_mu);
                            if (!ep) ep = std::current_exception();
                        }
                    });
                }
                for (auto & t : th) t.join();
            } else {
                const auto [g, stg, my_n] = stage_g_use(sts[0]);
                sts[0]->pf_acquire(g, stg, my_n);
            }
            if (ep) {
                for (DsEngine * s : sts) try { s->pf_release(); } catch (...) {}
                std::rethrow_exception(ep);
            }
            pf_acquired = true;
        };
        auto pf_release_all = [&]() {
            if (!pf_acquired) return;
            pf_acquired = false;
            std::vector<DsEngine *> sts;
            for (DsEngine * s = this; s; s = s->next_.get()) sts.push_back(s);
            if (sts.size() > 1) {
                std::vector<std::thread> th;
                for (DsEngine * s : sts) th.emplace_back([s]() { s->pf_release(); });
                for (auto & t : th) t.join();
            } else {
                sts[0]->pf_release();
            }
        };
        std::vector<DsEngine *> acquired;
        std::vector<std::pair<DsEngine *, int>> saved_hands;
        bool helped = false;   // the helpers' VRAM to give back
        auto release = [&]() {
            if (!helped) return;
            helped = false;
            for (auto & [st_h, old_h] : saved_hands) st_h->hand_ = old_h;
            saved_hands.clear();
            if (acquired.size() > 1) {
                std::vector<std::thread> th;
                for (DsEngine * s : acquired) th.emplace_back([s]() { s->help_release(); });
                for (auto & t : th) t.join();
            } else {
                for (DsEngine * s : acquired) s->help_release();
            }
            acquired.clear();
        };
        auto acquire_helpers = [&]() -> bool {
            if (helped) return true;
            std::vector<DsEngine *> helpers;
            for (DsEngine * s = next_.get(); s; s = s->next_.get())
                if (s->pl0_ >= 0) helpers.push_back(s);
            if (helpers.empty()) return false;
            std::vector<char> ok(helpers.size(), 0);
            const int cells_need = pos() + (int) (n - i) + kMaxWindow;
            if (helpers.size() > 1) {
                std::vector<std::thread> th;
                for (size_t hi = 0; hi < helpers.size(); ++hi)
                    th.emplace_back([&, hi]() {
                        try { ok[hi] = helpers[hi]->help_acquire(cells_need) ? 1 : 0; } catch (...) { ok[hi] = 0; }
                    });
                for (auto & t : th) t.join();
            } else {
                try { ok[0] = helpers[0]->help_acquire(cells_need) ? 1 : 0; } catch (...) { ok[0] = 0; }
            }
            bool any_ok = true;
            for (size_t hi = 0; hi < helpers.size(); ++hi) {
                DsEngine * s = helpers[hi];
                if (ok[hi]) {
                    acquired.push_back(s);
                } else {
                    for (size_t hj = hi + 1; hj < helpers.size(); ++hj)
                        if (ok[hj]) helpers[hj]->help_release();
                    if (!acquired.empty() && s->prev_) {
                        saved_hands.push_back({s->prev_, s->prev_->hand_});
                        s->prev_->hand_ = -1;
                        if (opt_.verbose)
                            fprintf(stderr, "bnk: GPU %d prompt helper unavailable; continuing with earlier helper stage(s)\n", s->dev_);
                        break;
                    }
                    any_ok = false;
                    break;
                }
            }
            if (!any_ok || acquired.empty()) {
                for (DsEngine * s : acquired) s->help_release();
                acquired.clear();
                for (auto & [st_h, old_h] : saved_hands) st_h->hand_ = old_h;
                saved_hands.clear();
                return false;
            }
            helped = true;
            return true;
        };
        // Gentle background Engram NVMe lookahead (MADV_WILLNEED) for downstream Engram layers (e.g. Layer 14 on GPU 2):
        // Layer 1 on GPU 0 is already hidden by Layer 0, whereas Layer 14 is GPU 2's VERY FIRST layer (no prior layer
        // to hide NVMe reads -> 532-2500 ms/group cold stall!). Advising ONLY downstream Engram layers (l > 4) for the
        // group GPU 0 just started (which GPU 2 won't reach for ~6-7 s) in paced 1024-token slices eliminates cold
        // Layer 14 NVMe stalls with zero mmap_lock / page-reclaim spikes!
        std::atomic<size_t> eg_target{0};
        std::atomic<bool> eg_stop{false};
        std::mutex eg_ahead_mu;
        std::condition_variable eg_ahead_cv;
        std::thread eg_ahead_th;
        static const bool eg_willneed = env_int("BNK_DS_EG_WILLNEED", 1) != 0;
        static const bool eg_lookahead = env_int("BNK_DS_EG_LOOKAHEAD", 1) != 0;
        std::vector<size_t> eg_downstream;
        for (size_t e = 0; e < dc.engram_layers.size(); ++e)
            if (dc.engram_layers[e] > 4 && e < model_.engram_tab.size() && model_.engram_tab[e] && model_.engram_tab[e]->data)
                eg_downstream.push_back(e);
        std::vector<int32_t> eg_hist_storage;
        if (will_use_pf && !eg_downstream.empty() && n >= 2048) {
            eg_hist_storage.reserve(cur_->history.size() + n);
            eg_hist_storage.insert(eg_hist_storage.end(), cur_->history.begin(), cur_->history.end());
            eg_hist_storage.insert(eg_hist_storage.end(), tokens.begin(), tokens.end());
            pf_.eg_hist_ref = &eg_hist_storage;
        }
        struct EgHistRefGuard {
            DsEngine * head;
            ~EgHistRefGuard() {
                head->pf_wait_all();
                head->pf_.eg_hist_ref = nullptr;
            }
        } eg_hist_ref_guard{this};
        if (will_use_pf && eg_willneed && eg_lookahead && !eg_downstream.empty() && n >= 2048) {
            const int base_pos = (int) cur_->history.size();
            const std::vector<int32_t> & eg_hist = eg_hist_storage;
            const int cols = dc.eg_cols();
            const long page = sysconf(_SC_PAGESIZE);
            eg_target.store(std::min<size_t>(n, (size_t) pf_group_), std::memory_order_relaxed);
            eg_ahead_th = std::thread([this, &eg_hist, eg_downstream = std::move(eg_downstream),
                                       base_pos, n, cols, page, &eg_target, &eg_stop, &eg_ahead_mu, &eg_ahead_cv]() {
                constexpr size_t kSlice = 1024;
                size_t advised_tok = 0;
                std::vector<uint64_t> row_ids;
                while (advised_tok < n && !eg_stop.load(std::memory_order_relaxed)) {
                    const size_t tgt = eg_target.load(std::memory_order_relaxed);
                    if (advised_tok >= tgt) {
                        std::unique_lock<std::mutex> lk(eg_ahead_mu);
                        eg_ahead_cv.wait(lk, [&]() {
                            return eg_stop.load(std::memory_order_relaxed) ||
                                   advised_tok < eg_target.load(std::memory_order_relaxed);
                        });
                        continue;
                    }
                    const size_t s0 = advised_tok;
                    const size_t s1 = std::min(tgt, s0 + kSlice);
                    for (size_t e : eg_downstream) {
                        if (eg_stop.load(std::memory_order_relaxed)) break;
                        const TensorRef & tab = *model_.engram_tab[e];
                        const size_t rb = tab.row_bytes();
                        row_ids.clear();
                        row_ids.reserve((s1 - s0) * (size_t) cols);
                        uint64_t rows[64];
                        for (size_t t = s0; t < s1; ++t) {
                            engram_hash((int) e, eg_hist, base_pos + (int) t, rows);
                            for (int c = 0; c < cols; ++c) row_ids.push_back(rows[c]);
                        }
                        std::sort(row_ids.begin(), row_ids.end());
                        row_ids.erase(std::unique(row_ids.begin(), row_ids.end()), row_ids.end());
                        for (uint64_t r : row_ids) {
                            const uintptr_t addr = (uintptr_t) (tab.data + r * rb), a0 = addr & ~(uintptr_t) (page - 1);
                            madvise((void *) a0, (size_t) (addr - a0) + rb, MADV_WILLNEED);
                        }
                    }
                    advised_tok = s1;
                    if (advised_tok < tgt && !eg_stop.load(std::memory_order_relaxed))
                        std::this_thread::sleep_for(std::chrono::milliseconds(4));
                }
            });
        }
        struct EgAheadGuard {
            std::atomic<bool> & stop;
            std::mutex & mu;
            std::condition_variable & cv;
            std::thread & th;
            ~EgAheadGuard() {
                if (th.joinable()) {
                    { std::lock_guard<std::mutex> lk(mu); stop.store(true, std::memory_order_relaxed); }
                    cv.notify_all();
                    th.join();
                }
            }
        } eg_ahead_guard{eg_stop, eg_ahead_mu, eg_ahead_cv, eg_ahead_th};

        // Acquire elastic prefill workspaces BEFORE helpers so nested LentSets release in strict LIFO order!
        pf_acquire_all();
        try {
            if (help) help = acquire_helpers();
            // When another conversation is decoding concurrently, on_prefill_progress runs interleaved decode rounds
            // (between_chunks -> forward_batch + adapt_exchange). Any lent tail expert-cache pages (helpers OR elastic
            // prefill) MUST be restored before invoking on_prefill_progress whenever another slot is busy!
            static const int help_burst = std::max(1, env_int("BNK_DS_PF_HELP_BURST", 2));
            if (help) help_sync(true, pos());
            // the skipped rows [0, cut) first, then the rest while at least prefill_min of it is left
            for (const bool skip : {true, false}) {
                if (skip && !cut) continue;
                bool use_helper = help && skip;
                const bool layer_cone = use_cone && !skip;
                if (!skip && helped) {   // the skipped groups are through the helper: restore helpers BEFORE progress/decode!
                    if (posted) {
                        pf_wait_all();
                        posted = false;
                    }
                    help_sync(false, pos());
                    release();
                    const bool more_pf = (n - i >= pf_min_eff) || (i < img_end);
                    if (handed > 0 && on_prefill_progress) {
                        if (pf_acquired && (other_busy() || !more_pf)) pf_release_all();
                        on_prefill_progress(handed, n);
                        if (current_slot() != orig_slot) select(orig_slot);
                        if (more_pf && !pf_acquired) pf_acquire_all();
                    }
                }
                const size_t end = skip ? cut : n, min_left = skip ? 1 : pf_min_eff;
                const size_t group = group_of(end - i, use_helper && acquired.size() >= 2);
                int burst_cnt = 0;
                while (end - i >= min_left || (!skip && i < img_end)) {
                    const int N = (int) std::min(group, end - i);
                    {
                        std::lock_guard<std::mutex> lk(eg_ahead_mu);
                        const size_t want = std::min<size_t>(n, i + (size_t) N);
                        if (want > eg_target.load(std::memory_order_relaxed))
                            eg_target.store(want, std::memory_order_relaxed);
                    }
                    eg_ahead_cv.notify_one();
                    const int32_t * tk = tokens.data() + i;
                    const bool busy_interleave = (use_helper || pf_acquired) && on_prefill_progress && other_busy();
                    const bool is_final_pf_group = !skip && (end - (i + (size_t) N) < min_left) && (i + (size_t) N >= img_end);
                    const int swa_lo_arg = skip ? 0 : swa_lo_tail;
                    if (pipeline) {
                        const double c0 = now_ms();
                        prefill_group_here(tk, N, buf, skip, use_helper, layer_cone, swa_lo_arg);
                        if (!busy_interleave && on_prefill_progress && other_busy()) pf_wait_all();
                        else next_->pf_worker_->wait();   // stage 1 finished the previous group and forwarded it downstream
                        if (!busy_interleave && posted && on_prefill_progress) {
                            on_prefill_progress(handed, n);
                            if (current_slot() != orig_slot) select(orig_slot);
                        }
                        const int b = buf;
                        pf_send_p2p();
                        // On the final prefill group (tail), release each upstream stage's elastic workspace &
                        // restore its lent experts IMMEDIATELY while downstream stages finish the tail (~350-700 ms
                        // of otherwise idle GPU time -> hides restore_lent completely!).
                        const bool rel_pipe = is_final_pf_group && pf_elastic_ && !helped;
                        next_->pf_worker_->post([next = next_.get(), tk, N, b, c0, skip, use_helper, layer_cone, rel_pipe, swa_lo_arg]() {
                            next->pf_post_stage(tk, N, b, c0, skip, use_helper, layer_cone, rel_pipe, swa_lo_arg);
                        });
                        if (rel_pipe && pf_on_) pf_release();
                        posted = true;
                        buf ^= 1;
                    } else {
                        struct EpGuard {
                            bool & flag;
                            EpGuard(bool & f, bool on) : flag(f) { flag = on; }
                            ~EpGuard() { flag = false; }
                        } ep_guard(pf_ep_active_, use_ep);
                        prefill_group(tk, N, skip, use_helper, layer_cone, swa_lo_arg);
                    }
                    i += N;
                    handed = i;
                    if (busy_interleave) {
                        if (++burst_cnt >= help_burst && (end - i >= min_left || (!skip && i < img_end))) {
                            if (posted) {
                                pf_wait_all();
                                posted = false;
                            }
                            if (helped) { help_sync(false, pos()); release(); }
                            pf_release_all();
                            on_prefill_progress(handed, n);
                            if (current_slot() != orig_slot) select(orig_slot);
                            pf_acquire_all();
                            if (skip && help) {
                                help = acquire_helpers();
                                if (help) help_sync(true, pos());
                            }
                            use_helper = help && skip;
                            burst_cnt = 0;
                        }
                    } else if (!pipeline && on_prefill_progress) {
                        on_prefill_progress(i, n);
                        if (current_slot() != orig_slot) select(orig_slot);
                    }
                }
            }
            if (posted) {
                pf_wait_all();
                posted = false;
                if (helped) { help_sync(false, pos()); release(); }
                pf_release_all();
                if (on_prefill_progress) {
                    on_prefill_progress(handed, n);
                    if (current_slot() != orig_slot) select(orig_slot);
                }
            }
        } catch (...) {
            settle();
            try { release(); } catch (...) {}
            try { pf_release_all(); } catch (...) {}
            throw;
        }
        release();
        pf_release_all();
        if (collect_counts && !pf_prompt_counts_.empty()) {
            if (eff_warmup > 0) {
                const double tw0 = now_ms();
                std::atomic<int> total_sw{0};
                std::vector<std::thread> th;
                for (DsEngine * st = this; st; st = st->next_.get()) {
                    th.emplace_back([this, st, &total_sw, eff_warmup]() {
                        DeviceScope ds(st->dev_);
                        total_sw.fetch_add(st->cache_.warmup_from_counts(pf_prompt_counts_, eff_warmup, st->st_, *store_, &stats_mu_),
                                           std::memory_order_relaxed);
                    });
                }
                for (auto & t : th) t.join();
                if (total_sw.load() > 0 && opt_.verbose)
                    fprintf(stderr, "bnk: prompt-seeded expert cache warmup: %d direct-DMA swaps across %d GPUs in %.0f ms\n",
                            total_sw.load(), stages(), now_ms() - tw0);
            }
            pf_prompt_counts_.clear();
        }
        last_T = 1;
    }
    for (; i < n; i += kMaxWindow) {
        forward(tokens.data() + i, (int) std::min<size_t>(kMaxWindow, n - i), true);
        if (on_prefill_progress) on_prefill_progress(std::min(n, i + kMaxWindow), n);
    }
    // the DSpark drafter's rings take the prompt's last window of positions (its drafts attend to them)
    DsEngine * last = this;
    while (last->next_) last = last->next_.get();
    if (last->spark_) last->spark_->feed_range(std::max(0, pos() - model_.ds.window), pos());
}

// ------------------------------------------------------------------------------------------------ encoder SWA replay
// Rebuilds all layers' 128-token sliding-window rings at an arbitrary even prefix position `target_pos` without
// modifying already-computed compressed KV / index key rows [0, target_pos / ratio). Uses bounded SWA clamping
// (p_lo = target_pos - window) so zeroed slots before the replay window cannot dilute softmax!
void DsEngine::encoder_replay_here(int target_pos, int buf) {
    DeviceScope dsc(dev_);
    join_commit_here();
    cache_.wait_exchanges(st_);
    const DsConfig & c = model_.ds;
    const int E = c.n_embd, HC = c.hc_dim(), W = c.window;
    const int pos0 = target_pos - W;
    auto & p = pf_;
    // Reset rings, open groups (clean at even pos0 and even target_pos), and BNKV cache tags.
    each_state([&](float * d, size_t n) { CUDA_CHECK(cudaMemsetAsync(d, 0, n * 4, st_)); });
    for (int il = l0_; il < l1_; ++il)
        if (cur_->ring[il].p) CUDA_CHECK(cudaMemsetAsync(cur_->ring[il].p, 0, cur_->ring[il].n * sizeof(half), st_));
    if (kv_bnkv()) {
        for (int il : kv_local_srcs_)
            if (cur_->ckc_cache_tag[il].p)
                ds_bnkv_cache_reset(DsBnkvCache{cur_->ckc_cache[il].p, cur_->ckc_cache_tag[il].p,
                                                cur_->ckc_cache_stamp[il].p, bnkv_miss_tok_.p, bnkv_miss_cnt_.p,
                                                bnkv_miss_bits_.p, bnkv_step_ctr_.p}, st_);
    }
    cur_->history.resize(target_pos);
    cur_->pending_T = 0;
    for (auto & k : cur_->ckpts)
        if (k.pos > target_pos) k.pos = -1;
    p.vl_on = false;
    p.bnkv_staged_ks = -1;
    p.bnkv_staged_rows = 0;
    p.bnkv_staged_seq = nullptr;
    pf_lend_ = l1_;
    const int32_t * tokens = cur_->history.data() + pos0;
    const int N = W;
    p.h_par[0] = WinParams{pos0, N, ++seq_, 0};
    std::vector<int32_t> ps((size_t) p.n_sub, 0);
    for (int j = 0; j < p.n_sub; ++j) ps[j] = pos0 + j * p.score_rows;
    CUDA_CHECK(cudaMemcpyAsync(p.d_par, p.h_par, sizeof(WinParams), cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(p.pos.p, ps.data(), ps.size() * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    p.eg_active_buf = 0;
    if (p.eg_rows) {
        for (size_t e = 0; e < c.engram_layers.size(); ++e)
            if (c.engram_layers[e] >= l0_ && c.engram_layers[e] < l1_)
                pf_engram_gather_into(cur_->history, pos0, (int) e, 0, N, p.eg_rows_slot[0]);
    }
    pre_ = p.pre_a;
    pre_next_ = p.pre_b;
    if (first()) {
        CUDA_CHECK(cudaMemcpyAsync(p.tok.p, tokens, (size_t) N * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        dequant_gather(model_.tok_embd, p.tok, N, p.mixed, st_);
        hc_init(p.mixed, p.res.p, N, c.hc, E, st_);
        ds_onehot(pre_, N, c.hc, st_);
    } else if (pf_p2p_) {
        static const bool compact_idx = env_int("BNK_DS_INDEX_COMPACT", 1) != 0;
        if (need_cand_in_ && n_blocks_max_ > 0) {
            if (compact_idx && c.cand_blocks > 0 && pf_cand_ids_in_[buf] && p.cand_ids.p) {
                CUDA_CHECK(cudaMemcpyAsync(p.cand_ids.p, pf_cand_ids_in_[buf],
                                           (size_t) N * c.cand_blocks * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
                CUDA_CHECK(cudaMemcpyAsync(p.cand_cnt.p, pf_cand_ids_in_[buf] + (size_t) pf_group_ * c.cand_blocks,
                                           (size_t) N * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(p.cand.p, pf_cand_in_[buf],
                                           (size_t) N * ds_candidate_words(n_blocks_max_) * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, st_));
            }
        }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(p.res.p, pf_xfer_in_[buf], (size_t) N * HC * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(pre_, pf_xfer_in_[buf] + (size_t) pf_group_ * HC, (size_t) N * c.hc * 4, cudaMemcpyHostToDevice, st_));
        static const bool compact_idx = env_int("BNK_DS_INDEX_COMPACT", 1) != 0;
        if (need_cand_in_ && n_blocks_max_ > 0) {
            if (compact_idx && c.cand_blocks > 0 && pf_cand_ids_in_[buf] && p.cand_ids.p) {
                CUDA_CHECK(cudaMemcpyAsync(p.cand_ids.p, pf_cand_ids_in_[buf],
                                           (size_t) N * c.cand_blocks * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
                CUDA_CHECK(cudaMemcpyAsync(p.cand_cnt.p, pf_cand_ids_in_[buf] + (size_t) pf_group_ * c.cand_blocks,
                                           (size_t) N * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(p.cand.p, pf_cand_in_[buf],
                                           (size_t) N * ds_candidate_words(n_blocks_max_) * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, st_));
            }
        }
    }
    p.pre_layer = -1;
    static const bool pf_mhc_gemm = env_int("BNK_DS_PF_MHC_GEMM", 1) != 0;
    for (int il = l0_; il < l1_; ++il) {
        const DsLayer & L = model_.layers[il];
        if (c.engram_index(il) >= 0) pf_engram(il, 0, N);
        if (!tgt_index_.empty() && tgt_index_[il] >= 0)
            ds_hc_mean_ring(p.res.p, tgt_.p + (size_t) tgt_index_[il] * E, (int64_t) spark_->n_targets() * E, N, c.hc, E,
                            &p.d_par[0].pos0, kDsRing, st_);
        if (pf_mhc_gemm) {
            ds_hc_pre_norm_f16(p.res.p, pre_, F(L.attn_norm), p.xnc, nullptr, p.hc_rss, N, c.hc, E, c.eps, st_);
            ds_hc_mixes_gemm(gemm_, p.res.p, F(L.hc_attn_fn), F(L.hc_attn_scale), F(L.hc_attn_base), p.attn_pre, p.postc,
                             p.combc, N, c.hc, E, c.eps, c.hc_eps, c.sinkhorn, p.hc_dots, p.hc_rss, st_);
        } else {
            ds_hc_mixes(p.res.p, F(L.hc_attn_fn), F(L.hc_attn_scale), F(L.hc_attn_base), p.attn_pre, p.postc, p.combc, N, c.hc, E, c.eps,
                        c.hc_eps, c.sinkhorn, st_);
            ds_hc_pre(p.res.p, pre_, p.mixed, N, c.hc, E, st_);
            rmsnorm_rows(p.mixed, F(L.attn_norm), p.xnc, N, E, E, E, c.eps, st_);
        }
        pf_attn(il, 0, N, pos0, 0, pos0, /*skip_compress=*/true);
        if (pf_mhc_gemm) {
            ds_hc_post_pre_norm_f16(p.out, p.res.p, p.postc, p.combc, p.attn_pre, F(L.ffn_norm), p.xn.p, nullptr, p.hc_rss,
                                    N, c.hc, E, c.eps, st_);
            ds_hc_mixes_gemm(gemm_, p.res.p, F(L.hc_ffn_fn), F(L.hc_ffn_scale), F(L.hc_ffn_base), pre_next_, p.post.p,
                             p.comb.p, N, c.hc, E, c.eps, c.hc_eps, c.sinkhorn, p.hc_dots, p.hc_rss, st_);
        } else {
            ds_hc_post(p.out, p.res.p, p.postc, p.combc, N, c.hc, E, st_);
            ds_hc_mixes(p.res.p, F(L.hc_ffn_fn), F(L.hc_ffn_scale), F(L.hc_ffn_base), pre_next_, p.post.p, p.comb.p, N, c.hc, E, c.eps,
                        c.hc_eps, c.sinkhorn, st_);
            ds_hc_pre(p.res.p, p.attn_pre, p.mixed, N, c.hc, E, st_);
            rmsnorm_rows(p.mixed, F(L.ffn_norm), p.xn.p, N, E, E, E, c.eps, st_);
        }
        pf_shared(il, 0, N);
        pf_moe(il, N, 0);
        ds_hc_post(p.moe, p.res.p, p.post.p, p.comb.p, N, c.hc, E, st_);
        std::swap(pre_, pre_next_);
    }
    pf_p2p_pending_ = false;
    if (!last_) {
        static const bool compact_idx = env_int("BNK_DS_INDEX_COMPACT", 1) != 0;
        if (next_ && next_->pf_p2p_) {
            if (send_cand_out_ && n_blocks_max_ > 0) {
                if (compact_idx && c.cand_blocks > 0 && pf_cand_ids_out_[buf] && p.cand_ids.p) {
                    CUDA_CHECK(cudaMemcpyAsync(pf_cand_ids_out_[buf], p.cand_ids.p,
                                               (size_t) N * c.cand_blocks * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
                    CUDA_CHECK(cudaMemcpyAsync(pf_cand_ids_out_[buf] + (size_t) pf_group_ * c.cand_blocks, p.cand_cnt.p,
                                               (size_t) N * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(pf_cand_out_[buf], p.cand.p,
                                               (size_t) N * ds_candidate_words(n_blocks_max_) * sizeof(uint32_t),
                                               cudaMemcpyDeviceToHost, st_));
                }
            }
            pf_p2p_pending_ = true;
            pf_p2p_N_ = N;
            pf_p2p_pre_ = pre_;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(pf_xfer_out_[buf], p.res.p, (size_t) N * HC * 4, cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaMemcpyAsync(pf_xfer_out_[buf] + (size_t) pf_group_ * HC, pre_, (size_t) N * c.hc * 4, cudaMemcpyDeviceToHost, st_));
            if (send_cand_out_ && n_blocks_max_ > 0) {
                if (compact_idx && c.cand_blocks > 0 && pf_cand_ids_out_[buf] && p.cand_ids.p) {
                    CUDA_CHECK(cudaMemcpyAsync(pf_cand_ids_out_[buf], p.cand_ids.p,
                                               (size_t) N * c.cand_blocks * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
                    CUDA_CHECK(cudaMemcpyAsync(pf_cand_ids_out_[buf] + (size_t) pf_group_ * c.cand_blocks, p.cand_cnt.p,
                                               (size_t) N * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(pf_cand_out_[buf], p.cand.p,
                                               (size_t) N * ds_candidate_words(n_blocks_max_) * sizeof(uint32_t),
                                               cudaMemcpyDeviceToHost, st_));
                }
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    if (last_ && spark_) {
        spark_->restart(target_pos);
        spark_->feed_range(pos0, target_pos);
    }
}

int DsEngine::rollback_replay(int target_pos) {
    const int W = model_.ds.window;
    if (pf_max_ <= 0 || target_pos < W || (target_pos & 1) != 0 || target_pos > pos()) return -1;
    const double t0 = now_ms();
    std::vector<DsEngine *> sts;
    for (DsEngine * s = this; s; s = s->next_.get()) sts.push_back(s);
    bool acquired = false;
    if (pf_elastic_) {
        for (DsEngine * s : sts) s->pf_acquire(1, 64ull << 20, W);
        acquired = true;
    }
    try {
        for (DsEngine * s : sts) {
            s->encoder_replay_here(target_pos, 0);
            s->pf_send_p2p();
        }
    } catch (...) {
        if (acquired) for (DsEngine * s : sts) try { s->pf_release(); } catch (...) {}
        throw;
    }
    if (acquired) for (DsEngine * s : sts) s->pf_release();
    if (opt_.verbose)
        fprintf(stderr, "bnk: encoder SWA bounded replay to pos %d (%d tokens) in %.0f ms\n", target_pos, W, now_ms() - t0);
    return target_pos;
}

}  // namespace bnk
