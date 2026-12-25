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
void DsEngine::prefill_alloc(int N, int G) {
    const DsConfig & c = model_.ds;
    const int E = c.n_embd, HC = c.hc_dim(), H = c.n_head, D = c.head_dim, QL = c.q_lora, OG = c.o_groups, OL = c.o_lora;
    const int IH = c.idx_heads, ID = c.idx_dim, Fx = c.n_ff, k = c.n_used, NE = c.n_expert;
    const int NG = N * G, P = NG * k;
    auto & p = pf_;
    p.n_chunks_max = G;
    // group-sized
    p.res.alloc((size_t) NG * HC); p.xn.alloc((size_t) NG * E);
    p.pre_a.alloc((size_t) NG * c.hc); p.pre_b.alloc((size_t) NG * c.hc); p.post.alloc((size_t) NG * c.hc);
    p.comb.alloc((size_t) NG * c.hc * c.hc);
    p.shared.alloc((size_t) NG * E); p.moe.alloc((size_t) NG * E); p.cpu.alloc((size_t) NG * E);
    p.vl.alloc((size_t) NG);
    p.rlog.alloc((size_t) NG * NE); p.w.alloc(P); p.w2.alloc(P); p.ids.alloc(P); p.ids2.alloc(P); p.perm.alloc(P + 4); p.inv.alloc(P + 4);
    p.xg.alloc((size_t) NG * E); p.hh.alloc((size_t) P * Fx); p.dd.alloc((size_t) (P + 1) * E);
    // chunk-sized
    p.mixed.alloc((size_t) N * E); p.xnc.alloc((size_t) N * E); p.out.alloc((size_t) N * E);
    p.attn_pre.alloc((size_t) N * c.hc); p.postc.alloc((size_t) N * c.hc); p.combc.alloc((size_t) N * c.hc * c.hc);
    p.qr.alloc((size_t) N * QL); p.qrn.alloc((size_t) N * QL); p.q.alloc((size_t) N * H * D); p.kvr.alloc((size_t) N * D);
    p.attn_o.alloc((size_t) N * H * D); p.oa.alloc((size_t) N * OG * OL); p.ckv.alloc((size_t) N * D); p.sc.alloc((size_t) N * D);
    p.kwin.alloc((size_t) (N + c.window) * D);
    if (kv_bnkv()) {
        p.bnkv_stage_rows = std::min(opt_.max_ctx, 65536);
        p.bnkv_stage_ckc.alloc((size_t) p.bnkv_stage_rows * D);
        p.bnkv_staged_ks = -1;
        p.bnkv_staged_rows = 0;
        p.bnkv_staged_seq = nullptr;
    }
    p.iq.alloc((size_t) N * IH * ID); p.iw.alloc((size_t) N * IH);
    // the indexer's scores for a piece of the chunk at a time: at most ~128 MiB
    p.score_rows = std::max(1, std::min(N, (int) ((128u << 20) / (lds_ * 4))));
    p.n_sub = (N + p.score_rows - 1) / p.score_rows;
    p.scores.alloc((size_t) p.score_rows * lds_);
    // the picks and candidate blocks: a row of every chunk of the group. The layers that reuse their index source's
    // picks (topk_src: 3-7, 9-13, 15-19, 21-23 ...) and candidates (layers after cand_src) run after all of the
    // source layer's chunks, so a chunk-sized buffer gave every chunk the group's last chunk's picks: earlier rows
    // attended to compressed rows chosen for later ones (and written past their position). Candidates only where a
    // stage owns the candidate source or a layer after it (one bit per block: ~32 MiB at 8,192 rows and 262K)
    bool cand_here = false;
    for (int il = l0_; il < l1_; ++il) cand_here |= c.cand_src >= 0 && il >= c.cand_src;
    if (n_blocks_max_) {
        p.cand_scratch.alloc((size_t) p.score_rows * n_blocks_max_);
        if (cand_here) p.cand.alloc((size_t) NG * ds_candidate_words(n_blocks_max_));
    }
    p.idx.alloc((size_t) NG * c.idx_topk);
    p.pos.alloc((size_t) G * p.n_sub + 1);
    p.tok.alloc(N);
    p.sg.alloc((size_t) N * 2 * Fx); p.sh.alloc((size_t) N * Fx);
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_par, (size_t) G * sizeof(WinParams), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc((void **) &p.d_par, (size_t) G * sizeof(WinParams)));
    int n_eg = 0;
    for (int il : c.engram_layers) n_eg += pf_owns(il);
    if (n_eg) {
        const int64_t cols = (int64_t) c.eg_cols() * c.eg_dim;
        p.eg_emb.alloc((size_t) N * cols);
        p.eg_kv.alloc((size_t) N * (c.hc + 1) * E);
        p.eg_rows_per_layer = (size_t) NG * c.eg_cols() * model_.engram_tab[0]->row_bytes();
        CUDA_CHECK(cudaHostAlloc((void **) &p.eg_rows, p.eg_rows_per_layer * c.engram_layers.size(), cudaHostAllocMapped));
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
    // the CPU's rows go out compact: a copy of every row (168 MB at 8,192 tokens) took 52 ms on the compute stream
    // per layer beside the expert stream, and everything behind it waited. A quarter of the group's rows is room enough
    // (the CPU takes a few hundred tokens' experts a layer); more falls back to the whole copy.
    p.xc_rows = std::max(1, NG / 4);
    p.xc.alloc((size_t) p.xc_rows * E);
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
    for (int i = 0; i < kPfWaves; ++i) {
        CUDA_CHECK(cudaEventCreate(&p.wt0[i]));
        CUDA_CHECK(cudaEventCreate(&p.wt1[i]));
    }
    // GEMM workspace: the largest matrix dequantized at once, and a chunk x the widest input
    size_t maxw = 0;
    for (int il = help_elastic_ ? l0_ : pf_l0(); il < l1_; ++il) {   // (an elastic helper's larger weights go by row ranges)
        const DsLayer & L = model_.layers[il];
        for (const QMat * m : {&L.q_a, &L.q_b, &L.kv, &L.o_b, &L.sh_gu, &L.sh_gate, &L.sh_up, &L.sh_down, &L.eg_wkv, &L.comp_kv,
                               &L.comp_gate, &L.idx_q_b, &L.idx_proj})
            if (m->valid() || m->rows > 0) maxw = std::max(maxw, (size_t) m->rows * m->cols);   // (an elastic helper's are parked: no data, the shape stays)
        maxw = std::max(maxw, (size_t) OL * (H * D / OG));
    }
    const int64_t maxk = std::max<int64_t>({(int64_t) E, (int64_t) QL, (int64_t) H * D / OG, (int64_t) OG * OL, (int64_t) Fx,
                                            (int64_t) c.eg_cols() * c.eg_dim});
    gemm_.init(st_, maxw, (size_t) N * maxk);
    pf_pcie_us_mb_ = env_double("BNK_PCIE_US_PER_MB", opt_.pcie_us_per_mb);
}

// the group's Engram table rows of one Engram layer for tokens [t0, t1) of the group (host; the rows are read from
// the memory-mapped table on several threads so that the page faults overlap). Runs on a thread of its own from the
// group's start, a chunk at a time and the earlier layer first: a cold table costs ~0.2 s per 2,048 tokens a layer,
// and layer 1's chunks are waited for one at a time behind only layer 0's work.
void DsEngine::pf_engram_gather(int N, int e, int t0, int t1) {
    const DsConfig & c = model_.ds;
    auto & p = pf_;
    if (!p.eg_rows) return;
    const double tg = now_ms();
    const int cols = c.eg_cols(), pos0 = pos() - N;
    const TensorRef & tab = *model_.engram_tab[e];
    const size_t rb = tab.row_bytes();
    uint8_t * dst = p.eg_rows + e * p.eg_rows_per_layer;
    auto part = [&](int a, int b) {
        uint64_t rows[64];
        for (int t = a; t < b; ++t) {
            engram_hash(e, cur_->history, pos0 + t, rows);
            for (int col = 0; col < cols; ++col) memcpy(dst + ((size_t) t * cols + col) * rb, tab.data + rows[col] * rb, rb);
        }
    };
    static const int max_th = env_int("BNK_DS_EG_THREADS", 32);
    const int n = t1 - t0, nth = std::max(1, std::min(max_th, n / 32));
    if (nth == 1) part(t0, t1);
    else {
        std::vector<std::thread> th;
        for (int i = 0; i < nth; ++i) th.emplace_back(part, t0 + (int) ((int64_t) n * i / nth), t0 + (int) ((int64_t) n * (i + 1) / nth));
        for (auto & t : th) t.join();
    }
    std::lock_guard<std::mutex> lk(head_->stats_mu_);
    head_->times.ple_ms += now_ms() - tg;
    pf_eg_ms_ += now_ms() - tg;   // (overlapped with the GPU work of the layers before)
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
    QMat rm{p.eg_rows + e * p.eg_rows_per_layer + o * c.eg_cols() * tab.row_bytes(), (int) tab.type, rows, tab.ne[0], tab.row_bytes()};
    dequant_rows(rm, 0, rows, p.eg_emb, st_);
    gemm_.run(L.eg_wkv, p.eg_emb, D, N, p.eg_kv, (int64_t) (c.hc + 1) * E);
    ds_engram_gate(p.res.p + o * c.hc_dim(), p.eg_kv, (int64_t) (c.hc + 1) * E, p.eg_kv.p + (size_t) c.hc * E, (int64_t) (c.hc + 1) * E,
                   F(L.eg_gate), N, c.hc, E, c.eps, st_, p.vl_on ? p.vl.p + o : nullptr);
}

// attention of chunk c_ (N rows at position pos0) from p.xnc into p.out
void DsEngine::pf_attn(int il, int c_, int N, int pos0, int chunk_trim) {
    const DsConfig & c = model_.ds;
    const DsLayer & L = model_.layers[il];
    const int E = c.n_embd, H = c.n_head, D = c.head_dim, QL = c.q_lora, R = c.n_rot, IH = c.idx_heads, ID = c.idx_dim;
    const int ratio = c.ratio[il];
    const bool src = c.is_kv_src(il), isrc = c.is_idx_src(il);
    auto & p = pf_;
    const int origin = std::max(0, pos0 - c.window);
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
            for (int r0 = 0, j = 0; r0 < N; r0 += p.score_rows, ++j) {
                const int n = std::min(p.score_rows, N - r0);
                // Prefill is eager, so only launch keys visible to this tile's last row.
                const int n_max = (pos0 + r0 + n) / ratio;
                const int * pj = p.pos.p + c_ * p.n_sub + j;
                const size_t row = (size_t) c_ * pf_max_ + chunk_trim + r0;   // the chunk's rows in the group-sized buffers
                const uint32_t * cand = c.cand_src >= 0 && il > c.cand_src ? p.cand.p + row * ds_candidate_words(n_blocks_max_) : nullptr;
                static const bool sparse_scores = env_int("BNK_DS_INDEX_MASK_SCORES", 0) != 0;
                const bool can_prune = (int64_t) n_max > (int64_t) c.cand_blocks * c.cand_bs;
                static const bool tc_scores = env_int("BNK_DS_INDEX_TC", 0) != 0;
                // The output projection has not started, so its buffer can hold head dots.
                // The preceding projections have also finished using the GEMM input scratch.
                const bool tc_shape = tc_scores && !cand && n >= 16 && n_max >= 2048 && (int64_t) IH * ID <= E;
                const int tc_tile = tc_shape ? (int) std::min<size_t>(kDsIndexTcKeyTile, p.out.n / ((size_t) n * IH)) / 128 * 128 : 0;
                if (tc_tile)
                    ds_index_scores_tc(gemm_, p.iq.p + (size_t) r0 * IH * ID, cur_->ikc[ks], p.iw.p + (size_t) r0 * IH,
                                       p.scores, n, IH, ID, ratio, pos0 + r0, n_max, lds_, tc_tile, gemm_.xbuf(), p.out, st_);
                else
                    ds_index_scores(p.iq.p + (size_t) r0 * IH * ID, cur_->ikc[ks], p.iw.p + (size_t) r0 * IH, p.scores, n, IH, ID, ratio, n_max,
                                    lds_, pj, st_, sparse_scores && can_prune ? cand : nullptr, c.cand_bs);
                if (il == c.cand_src)
                    ds_cand_blocks(p.scores, lds_, n, ratio, c.cand_bs, c.cand_blocks, (n_max + c.cand_bs - 1) / c.cand_bs, pj,
                                   p.cand_scratch, p.cand.p + row * ds_candidate_words(n_blocks_max_), st_);
                ds_topk_select(p.scores, lds_, n, ratio, c.idx_topk, pj, cand, c.cand_bs, p.idx.p + row * c.idx_topk, st_);
            }
        }
        if (kv_bnkv()) {
            const int n_rows = (pos0 + N) / ratio;
            if (n_rows <= p.bnkv_stage_rows) {
                const bool same = (p.bnkv_staged_ks == ks && p.bnkv_staged_seq == cur_);
                int from_row = 0;
                if (same) {
                    from_row = (il == ks) ? std::min(p.bnkv_staged_rows, pos0 / ratio) : p.bnkv_staged_rows;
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
                             p.attn_o, N, H, D, c.window, R, d_pos0, rope_of(il), scale, st_, origin);
            } else {
                ds_attention_bnkv(p.q, p.kwin, cur_->ckc_q4[ks].p, cur_->ckc_sc[ks].p, cur_->ckc_host_dev[ks],
                                  p.idx.p + ((size_t) c_ * pf_max_ + chunk_trim) * c.idx_topk, c.idx_topk, F(L.sinks),
                                  p.attn_o, N, H, D, c.window, R, d_pos0, rope_of(il), scale, st_, origin,
                                  DsBnkvCache{}, nullptr, 0, cur_->ckc_qh[ks].p, ds_bnkv_zh_mode(kv_mode()));
            }
        } else {
            ds_attention(p.q, p.kwin, cur_->ckc[ks].p,
                         p.idx.p + ((size_t) c_ * pf_max_ + chunk_trim) * c.idx_topk, c.idx_topk, F(L.sinks), p.attn_o,
                         N, H, D, c.window, R, d_pos0, rope_of(il), scale, st_, origin);
        }
    } else {
        ds_attention(p.q, p.kwin, nullptr, nullptr, 0, F(L.sinks), p.attn_o, N, H, D, c.window, R, d_pos0, rope_of(il), scale, st_,
                     origin);
    }
    // the ring takes the chunk's last positions for the chunks and decode windows that follow
    ds_ring_fill(p.kwin, origin, cur_->ring[il], std::max(pos0, pos0 + N - kDsRing), pos0 + N, D, st_);
    const int OG = c.o_groups, GW = H * D / OG, OL = c.o_lora;
    for (int g = 0; g < OG; ++g)
        gemm_.run(qmat_rows(L.o_a, (int64_t) g * OL, OL), p.attn_o.p + (size_t) g * GW, (int64_t) H * D, N,
                  p.oa.p + (size_t) g * OL, (int64_t) OG * OL);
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
void DsEngine::pf_prefetch(int il, const std::vector<int> & r, int nbuf) {
    auto & p = pf_;
    p.pre_layer = -1;
    p.pre_list.clear();
    p.pre_bufs.clear();
    p.pre_pos.clear();
    if (!pf_owns(il) || r.empty() || nbuf <= 0) return;
    const size_t blob = store_->blob_bytes(il);
    const size_t cap = blob ? p.stage_bytes / blob : 0;
    // the ranked list was made at load: an expert the adaptive exchange has since made resident has no host copy
    std::vector<int> rr;
    for (int e : r) if (store_->blob(il, e)) rr.push_back(e);
    const std::vector<int> & r2 = rr.size() == r.size() ? r : rr;
    size_t at = 0;
    for (int w = 0; w < nbuf && at < r2.size(); ++w) {
        const size_t n = std::min(cap, r2.size() - at);
        if (!n) break;
        const int b = p.toggle;
        p.toggle ^= 1;
        CUDA_CHECK(cudaStreamWaitEvent(p.copy, p.used[b], 0));
        for (size_t i = 0; i < n; ++i)
            CUDA_CHECK(cudaMemcpyAsync(p.stage[b] + i * blob, store_->blob(il, r2[at + i]), blob, cudaMemcpyHostToDevice, p.copy));
        CUDA_CHECK(cudaEventRecord(p.copied[b], p.copy));
        for (size_t i = 0; i < n; ++i) {
            p.pre_list.push_back(r2[at + i]);
            p.pre_bufs.push_back((char) b);
            p.pre_pos.push_back((int) i);
        }
        at += n;
        const double mib = n * blob / 1048576.0;
        g_prof.copy_mb += mib;
        if (g_pf_prof) g_prof.prefetch_mb += mib;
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

void DsEngine::pf_moe(int il, int N, int row0) {
    const DsConfig & c = model_.ds;
    const DsLayer & L = model_.layers[il];
    const int E = c.n_embd, k = c.n_used, Fx = c.n_ff, NE = c.n_expert, P = N * k;
    auto & p = pf_;
    const float * xn = p.xn.p + (size_t) row0 * E;
    const uint8_t * vl_rows = p.vl.p + row0;
    double tp = now_ms();
    // routing in fp32 (near ties pick the experts)
    {
        const float one = 1.f, zero = 0.f;
        const cublasStatus_t st = cublasSgemm(gemm_.handle(), CUBLAS_OP_T, CUBLAS_OP_N, NE, N, E, &one, F(L.router), E, xn, E, &zero,
                                              p.rlog, NE);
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
        const cublasStatus_t st = cublasSgemm(gemm_.handle(), CUBLAS_OP_T, CUBLAS_OP_N, NE, N, E, &one, F(L2.router), E, xn, E,
                                              &zero, p.rlog, NE);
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
    for (int i = 0; i < P; ++i) cnt[p.h_ids[i]]++;
    for (int e = 0; e < NE; ++e) off[e + 1] = off[e] + cnt[e];
    {
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        head_->times.routed += P;
        head_->layer_routed[il] += P;
    }
    // where each used non-resident expert runs: the prefetched wave (free), PCIe waves (most-used first, while that
    // beats the CPU), or the CPU
    const size_t blob = store_->blob_bytes(il);
    const size_t cap = blob ? p.stage_bytes / blob : 0;
    std::vector<char> on_cpu(NE, 0), pre(NE, 0);
    std::fill(p.stage_idx.begin(), p.stage_idx.end(), -1);
    if (p.pre_layer == il)
        for (size_t i = 0; i < p.pre_list.size(); ++i) {
            const int e = p.pre_list[i];
            pre[e] = 1;
            p.stage_idx[e] = p.pre_pos[i];
            p.stage_buf[e] = p.pre_bufs[i];
            if (g_pf_prof && cnt[e] && cache_.slot_of(il, e) < 0) g_prof.prefetch_used_mb += blob / 1048576.0;
        }
    std::vector<int> nr;   // candidates for PCIe / CPU, most-used first
    for (int e = 0; e < NE; ++e)
        if (cnt[e] && cache_.slot_of(il, e) < 0 && !pre[e]) nr.push_back(e);
    // a prompt-only layer (the helper, il < l0_): the experts resident on the first stage have no host copy; they come
    // over from its VRAM by peer copy (R layout), first and never to the CPU
    const bool borrowed = il < l0_;
    auto peer = [&](int e) { return borrowed && !store_->blob(il, e); };
    std::sort(nr.begin(), nr.end(), [&](int a, int b) { return peer(a) != peer(b) ? peer(a) : cnt[a] > cnt[b]; });
    size_t n_peer = 0;
    while (n_peer < nr.size() && peer(nr[n_peer])) ++n_peer;
    const MoeLayerDesc dpeer = borrowed ? head_->cache_.desc(il) : MoeLayerDesc{};
    const size_t cap_peer = borrowed && dpeer.blob ? p.stage_bytes / dpeer.blob : 0;
    if (n_peer && !cap_peer) throw std::runtime_error("prefill: no staging room for the first stage's experts");
    double cpu_scale;
    {
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        cpu_scale = head_->pf_cpu_scale_;
    }
    static const double cpu_us = env_double("BNK_CPU_US_PER_EXPERT_TOKEN", opt_.cpu_us_per_expert_token);
    const double t_pcie = pf_pcie_us_mb_ * blob / 1e6 / 1000.0;              // ms per expert over PCIe
    const double t_tok = cpu_scale * cpu_us * blob / 2.2e6 / 1000.0;          // ms per (expert, token) on the CPU (the
                                                                              // constant was measured on 2.2 MB experts)
    auto t_cpu = [&](int e) { return t_tok * (cnt[e] + 1); };                 // one decode of the rows plus a dot per token
    double cpu_total = 0;
    for (size_t i = n_peer; i < nr.size(); ++i) cpu_total += t_cpu(nr[i]);
    size_t n_pcie = n_peer;
    // the link starts behind what it still has queued (the prefetched waves): the CPU and it finish together
    static const bool balance = env_int("BNK_DS_PF_BALANCE", 1) != 0;
    double pcie_total = (balance ? std::max(0.0, p.link_free - tp) : 0) + n_peer * t_pcie;
    const size_t peer_waves = cap_peer ? (n_peer + cap_peer - 1) / cap_peer : 0;
    if (peer_waves >= (size_t) kPfWaves - 1) throw std::runtime_error("prefill: too many peer waves");
    const size_t max_pcie = std::min(nr.size(), n_peer + cap * (size_t) (kPfWaves - 1 - peer_waves));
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
        const size_t wcap = i < n_peer ? cap_peer : cap, wend = i < n_peer ? n_peer : n_pcie;   // peer waves first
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
        ds.gate_type = Lw.gate_type;   // (a prompt-only layer's own descriptor holds no types: this cache has no slots there)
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
    TcItem * h_it = (TcItem *) p.h_items;
    TcBlock * h_bl = (TcBlock *) (h_it + NE);
    int n_it = 0, n_bl = 0;
    struct Set { int bl0, nbl; int buf; };   // buf: -1 resident, else the staging buffer to wait for
    std::vector<Set> sets;
    auto add_set = [&](auto && take, int buf) {
        Set s{n_bl, 0, buf};
        for (int e = 0; e < NE; ++e) {
            if (!cnt[e] || on_cpu[e] || !take(e)) continue;
            const int sl = cache_.slot_of(il, e);
            const size_t stride = peer(e) ? dpeer.blob : blob;
            const uint8_t * src = sl >= 0 ? d.base + (size_t) sl * d.blob : p.stage[(int) p.stage_buf[e]] + (size_t) p.stage_idx[e] * stride;
            h_it[n_it] = TcItem{src, off[e], cnt[e], e};
            for (int t0 = 0; t0 < cnt[e]; t0 += kTcTile) h_bl[n_bl++] = TcBlock{n_it, t0};
            ++n_it;
            if (sl >= 0) g_prof.resident++; else g_prof.staged++;
        }
        s.nbl = n_bl - s.bl0;
        sets.push_back(s);
    };
    add_set([&](int e) { return cache_.slot_of(il, e) >= 0; }, -1);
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
    // resident experts: no wait; the prefetched wave: its copies are in flight since the layer before
    const size_t n_fixed = sets.size() - waves.size();
    for (size_t si = 0; si < n_fixed; ++si) {
        const Set & s = sets[si];
        if (!s.nbl) continue;
        if (s.buf >= 0) CUDA_CHECK(cudaStreamWaitEvent(st_, p.copied[s.buf], 0));
        moe_tc_gu(d_it, d_bl + s.bl0, s.nbl, s.buf < 0 ? d : ds, p.xg, E, p.perm, p.hh, E, Fx, st_);
        moe_tc_down(d_it, d_bl + s.bl0, s.nbl, s.buf < 0 ? d : ds, p.hh, p.dd, E, Fx, st_);
        if (s.buf >= 0) CUDA_CHECK(cudaEventRecord(p.used[s.buf], st_));
    }
    // the PCIe waves: each one's copies after its buffer's last reader, its compute after its copies
    for (size_t w = 0; w < waves.size(); ++w) {
        const int b = wave_buf[w];
        const bool pw = waves[w].first < n_peer;   // a peer wave: the first stage's resident experts, from its VRAM
        CUDA_CHECK(cudaStreamWaitEvent(p.copy, p.used[b], 0));
        if (p.n_timed < kPfWaves && !pw) CUDA_CHECK(cudaEventRecord(p.wt0[p.n_timed], p.copy));
        for (size_t j = waves[w].first; j < waves[w].second; ++j) {
            const int e = nr[j];
            if (pw) {
                const int sl = head_->cache_.slot_of(il, e);
                if (sl < 0) throw std::runtime_error("prefill: an expert with neither a host copy nor a slot on the first stage");
                CUDA_CHECK(cudaMemcpyPeerAsync(p.stage[b] + (size_t) p.stage_idx[e] * dpeer.blob, dev_, dpeer.base + (size_t) sl * dpeer.blob,
                                               head_->dev_, dpeer.blob, p.copy));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(p.stage[b] + (size_t) p.stage_idx[e] * blob, store_->blob(il, e), blob, cudaMemcpyHostToDevice, p.copy));
            }
        }
        if (p.n_timed < kPfWaves && !pw) {
            CUDA_CHECK(cudaEventRecord(p.wt1[p.n_timed], p.copy));
            p.timed_mb += (waves[w].second - waves[w].first) * blob / 1048576.0;
            ++p.n_timed;
        }
        const double mib = (waves[w].second - waves[w].first) * (pw ? dpeer.blob : blob) / 1048576.0;
        if (pw) g_prof.peer_mb += mib;
        else g_prof.copy_mb += mib;
        if (!pw) p.link_free = std::max(now_ms(), p.link_free) + (waves[w].second - waves[w].first) * t_pcie;
        CUDA_CHECK(cudaEventRecord(p.copied[b], p.copy));
        const Set & s = sets[n_fixed + w];
        CUDA_CHECK(cudaStreamWaitEvent(st_, p.copied[b], 0));
        if (s.nbl) {
            moe_tc_gu(d_it, d_bl + s.bl0, s.nbl, pw ? dpeer : ds, p.xg, E, p.perm, p.hh, E, Fx, st_);
            moe_tc_down(d_it, d_bl + s.bl0, s.nbl, pw ? dpeer : ds, p.hh, p.dd, E, Fx, st_);
        }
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
            if (cnt2[e] >= min_cnt && cache_.slot_of(il + 1, e) < 0) order.push_back(e);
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

void DsEngine::pf_post_stage(const int32_t * tokens, int N, int buf, double c0, bool skip, bool use_helper, bool layer_cone) {
    prefill_group_here(tokens, N, buf, skip, use_helper, layer_cone);
    if (next_) {
        next_->pf_worker_->wait();
        next_->pf_worker_->post([next = next_.get(), tokens, N, buf, c0, skip, use_helper, layer_cone]() {
            next->pf_post_stage(tokens, N, buf, c0, skip, use_helper, layer_cone);
        });
    } else {
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        head_->times.total_ms += now_ms() - c0;
    }
}

void DsEngine::pf_wait_all() {
    for (DsEngine * s = next_.get(); s; s = s->next_.get())
        if (s->pf_worker_) s->pf_worker_->wait();
}

// ------------------------------------------------------------------------------------------------ a group
void DsEngine::prefill_group(const int32_t * tokens, int N, bool skip, bool use_helper, bool layer_cone) {
    const double t0 = now_ms();
    for (DsEngine * s = this; s; s = s->next_.get())
        s->prefill_group_here(tokens, N, 0, skip, use_helper, layer_cone);
    last_T = 1;
    std::lock_guard<std::mutex> lk(stats_mu_);
    times.total_ms += now_ms() - t0;
}

void DsEngine::prefill_group_here(const int32_t * tokens, int N, int buf, bool skip, bool use_helper, bool layer_cone) {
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
    if (yl >= 0 && l0_ > yl) {
        for (int l2 = l0_; l2 < l1_; ++l2) CUDA_CHECK(cudaMemsetAsync(cur_->ring[l2].p, 0, cur_->ring[l2].n * sizeof(half), st_));
        pf_push_kv(pos0, N, l0_);
        CUDA_CHECK(cudaStreamSynchronize(st_));
        cur_->pending_T = 0;
        return;
    }
    // with the prompt helper a skipped group stops at hand_ on the first stage and starts there on the helper
    const int lstart = use_helper ? pf_l0() : l0_;
    const int hand = use_helper && head_->hand_ >= 0 && head_->hand_ > l0_ && head_->hand_ < l1_ ? head_->hand_ : -1;
    const int lend = hand >= 0 ? hand : yl >= 0 ? std::min(l1_, yl + 1) : l1_;
    const int cone_start = layer_cone && l1_ > skip_layer() ? skip_layer() : -1;
    if (cone_start >= 0 && env_int("BNK_DS_PF_CONE_TRACE", 0))
        fprintf(stderr, "bnk: DeepSeek prefill cone GPU %d: layer %d keeps %d rows, layer %d keeps %d rows\n",
                dev_, cone_start, N, lend - 1, N - (lend - 1 - cone_start) * (c.window - 1));
    pf_lend_ = hand >= 0 ? hand : yl >= 0 ? std::min(l1_, yl) : l1_;   // (pf_moe's guessed prefetch: none past this stage or into the skip layer)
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
    // layer first, a chunk at a time (each chunk of a layer waits only for its own rows)
    const int n_eg = (int) c.engram_layers.size();
    std::vector<int> eg_ready((size_t) n_eg * nc, 0);
    std::mutex eg_mu;
    std::condition_variable eg_cv;
    std::thread eg_th;
    if (p.eg_rows) {
        std::vector<int> order;
        for (int e = 0; e < n_eg; ++e) if (c.engram_layers[e] >= lstart && c.engram_layers[e] < lend) order.push_back(e);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return c.engram_layers[a] < c.engram_layers[b]; });
        if (!order.empty())
            eg_th = std::thread([&, order, N, nc]() {
                for (int e : order)
                    for (int i = 0; i < nc; ++i) {
                        pf_engram_gather(N, e, coff[i], coff[i] + csz[i]);
                        { std::lock_guard<std::mutex> lk(eg_mu); eg_ready[(size_t) e * nc + i] = 1; }
                        eg_cv.notify_all();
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
    } else {
        CUDA_CHECK(cudaMemcpyAsync(p.res.p, pf_xfer_in_[buf], (size_t) N * HC * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(pre_, pf_xfer_in_[buf] + (size_t) pf_group_ * HC, (size_t) N * c.hc * 4, cudaMemcpyHostToDevice, st_));
        if (need_cand_in_ && yl < 0 && n_blocks_max_ > 0)
            CUDA_CHECK(cudaMemcpyAsync(p.cand.p, pf_cand_in_[buf],
                                       (size_t) N * ds_candidate_words(n_blocks_max_) * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, st_));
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
    if (!pf_rank_.empty() && N >= rank_min && lstart != yl) pf_prefetch(lstart, pf_rank_[lstart], rank_bufs);
    for (int il = lstart; il < lend; ++il) {
        const DsLayer & L = model_.layers[il];
        if (il == yl) {   // the skipped rows' compressed KV and index keys; the window rings of the layers from here
                          // on hold no positions of them (zeroed: only rows within the cone read those slots)
            for (int l2 = yl; l2 < l1_; ++l2) CUDA_CHECK(cudaMemsetAsync(cur_->ring[l2].p, 0, cur_->ring[l2].n * sizeof(half), st_));
            for (int i = 0; i < nc; ++i) {
                const int n = csz[i];
                float * res_c = p.res.p + (size_t) coff[i] * HC, * pre_c = pre_ + (size_t) coff[i] * c.hc;
                ds_hc_mixes(res_c, F(L.hc_attn_fn), F(L.hc_attn_scale), F(L.hc_attn_base), p.attn_pre, p.postc, p.combc, n, c.hc, E,
                            c.eps, c.hc_eps, c.sinkhorn, st_);
                ds_hc_pre(res_c, pre_c, p.mixed, n, c.hc, E, st_);
                rmsnorm_rows(p.mixed, F(L.attn_norm), p.xnc, n, E, E, E, c.eps, st_);
                pf_kv_only(il, i, n);
            }
            g_prof.attn += prof_lap(st_, tl);
            break;
        }
        // The shared decoder latents were produced at cone_start. Each later layer needs only
        // its suffix plus the local-window reach of the layer after it.
        const int row0 = cone_start >= 0 && il > cone_start ? (il - cone_start) * (c.window - 1) : 0;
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
            ds_hc_mixes(res_c, F(L.hc_attn_fn), F(L.hc_attn_scale), F(L.hc_attn_base), p.attn_pre, p.postc, p.combc, n, c.hc, E, c.eps,
                        c.hc_eps, c.sinkhorn, st_);
            ds_hc_pre(res_c, pre_c, p.mixed, n, c.hc, E, st_);
            rmsnorm_rows(p.mixed, F(L.attn_norm), p.xnc, n, E, E, E, c.eps, st_);
            pf_attn(il, i, n, pos0 + start, trim);
            ds_hc_post(p.out, res_c, p.postc, p.combc, n, c.hc, E, st_);
            ds_hc_mixes(res_c, F(L.hc_ffn_fn), F(L.hc_ffn_scale), F(L.hc_ffn_base), pre_next_ + (size_t) start * c.hc,
                        p.post.p + (size_t) start * c.hc, p.comb.p + (size_t) start * c.hc * c.hc, n, c.hc, E, c.eps, c.hc_eps,
                        c.sinkhorn, st_);
            ds_hc_pre(res_c, p.attn_pre, p.mixed, n, c.hc, E, st_);
            rmsnorm_rows(p.mixed, F(L.ffn_norm), p.xn.p + (size_t) start * E, n, E, E, E, c.eps, st_);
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
    pf_push_kv(pos0, N, lend);
    if (yl >= 0 && owns(yl)) {   // a skipped group ends at the skip layer: no logits, downstream stages skip layers
    } else if (last_) pf_head(N);
    else {
        CUDA_CHECK(cudaMemcpyAsync(pf_xfer_out_[buf], p.res.p, (size_t) N * HC * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(pf_xfer_out_[buf] + (size_t) pf_group_ * HC, pre_, (size_t) N * c.hc * 4, cudaMemcpyDeviceToHost, st_));
        if (send_cand_out_ && yl < 0 && n_blocks_max_ > 0)
            CUDA_CHECK(cudaMemcpyAsync(pf_cand_out_[buf], p.cand.p,
                                       (size_t) N * ds_candidate_words(n_blocks_max_) * sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, st_));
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
// The helper's mirror of layers [pl0, l0) and the first stage's own state of them, for positions [0, n): each
// layer's window ring, the kv sources' compressed KV and index keys (n / ratio rows) and open groups. Before a long
// prompt's skipped groups the mirror takes the conversation so far; after them the first stage takes back what the
// helper wrote (the tail and decode run there). Pushed by the source GPU's stream (peer writes are the fast way).
void DsEngine::help_sync(bool to_helper, int n) {
    DsEngine * h = helper();
    if (!h || h == this) return;
    const DsConfig & c = model_.ds;
    const int D = c.head_dim, ID = c.idx_dim;
    DsEngine * src = to_helper ? this : h, * dst = to_helper ? h : this;
    if (to_helper) h->ensure_ctx_here(n + kMaxWindow);
    DeviceScope dsc(src->dev_);
    cudaStream_t st = src->st_;
    auto copy = [&](void * d, const void * s, size_t bytes) {
        if (bytes) CUDA_CHECK(cudaMemcpyPeerAsync(d, dst->dev_, s, src->dev_, bytes, st));
    };
    size_t total = 0;
    for (int il = h->pl0_; il < h->l0_; ++il) {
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
    const double t0 = now_ms();
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (kv_bnkv() && !to_helper) {
        DeviceScope dsd(dst->dev_);
        for (int il = h->pl0_; il < h->l0_; ++il)
            if (c.is_kv_src(il) && dst->cur_->ckc_cache_tag[il].p)
                ds_bnkv_cache_reset(DsBnkvCache{dst->cur_->ckc_cache[il].p, dst->cur_->ckc_cache_tag[il].p,
                                                dst->cur_->ckc_cache_stamp[il].p, dst->bnkv_miss_tok_.p,
                                                dst->bnkv_miss_cnt_.p, dst->bnkv_miss_bits_.p, dst->bnkv_step_ctr_.p},
                                    dst->st_);
        CUDA_CHECK(cudaStreamSynchronize(dst->st_));
    }
    if (g_pf_prof)
        fprintf(stderr, "bnk: prompt helper: layers %d-%d's state for %d positions %s (%.1f MiB) in %.1f ms\n", h->pl0_, h->l0_ - 1, n,
                to_helper ? "to the helper" : "back to the first stage", total / 1048576.0, now_ms() - t0);
}

// ------------------------------------------------------------------------------------------------ the prompt
void DsEngine::prefill(const std::vector<int32_t> & tokens) {
    const size_t n = tokens.size();
    if (n == 0) return;
    if (on_prefill_progress) on_prefill_progress(0, n);
    if (pf_max_ <= 0 && std::any_of(tokens.begin(), tokens.end(), is_image_id))
        throw std::runtime_error("images need the prompt path (--prefill-chunk)");
    size_t i = 0;
    if (pf_max_ > 0) {
        // Ensure every stage's elastic KV buffers cover the entire prompt up front so concurrent peer-mirroring
        // across pipelined stages never races with map_ctx.
        ensure_ctx(pos() + (int) n + kMaxWindow);
        // several stages: each non-head stage runs its own worker so all N PCIe links stream experts concurrently
        static const bool pipe = !getenv("BNK_PIPE_PROMPT") || atoi(getenv("BNK_PIPE_PROMPT")) != 0;
        const bool pipeline = next_ && pipe;
        if (pipeline) {
            for (DsEngine * s = next_.get(); s; s = s->next_.get())
                if (!s->pf_worker_) s->pf_worker_ = std::make_unique<Worker>();
        }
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
        static const bool cone = env_int("BNK_DS_PF_LAYER_CONE", 0) != 0;
        // Shrink only a single, full exact-retention tail. Earlier groups still build every shared latent.
        const bool use_cone = cone && cut && env_int("BNK_DS_SKIP_KEEP", -1) == 0 && keep <= (size_t) pf_group_;
        // groups of even size (a read of a group and a bit would leave a tiny last group to overlap with)
        auto group_of = [&](size_t len) {
            size_t group = pf_group_;
            if (pipeline && len > (size_t) pf_group_) {
                const size_t parts = (len + pf_group_ - 1) / pf_group_;
                group = (len + parts - 1) / parts;
                group = std::min<size_t>(pf_group_, (group + 63) / 64 * 64);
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
        // the prompt helper: its mirror takes the conversation so far before the skipped groups (BNK_DS_PF_HELP)
        static const int help_min = std::max(0, env_int("BNK_DS_PF_HELP_MIN", 0));
        bool help = cut && n >= (size_t) help_min && hand_ >= 0 && helper();
        if (help) help = helper()->help_acquire(pos() + (int) n + kMaxWindow);   // (an elastic helper borrows VRAM now)
        bool helped = help;   // the helper's VRAM to give back
        auto release = [&]() {
            if (!helped) return;
            helped = false;
            helper()->help_release();
        };
        try {
            if (help) help_sync(true, pos());
            // the skipped rows [0, cut) first, then the rest while at least prefill_min of it is left
            for (const bool skip : {true, false}) {
                if (skip && !cut) continue;
                const bool use_helper = help && skip;
                const bool layer_cone = use_cone && !skip;
                if (!skip && help) {   // the skipped groups are through the helper: the first stage takes their state back
                    if (posted) {
                        pf_wait_all();
                        posted = false;
                        if (on_prefill_progress) on_prefill_progress(handed, n);
                    }
                    help_sync(false, pos());
                    release();
                }
                const size_t end = skip ? cut : n, min_left = skip ? 1 : (size_t) std::max(1, opt_.prefill_min);
                const size_t group = group_of(end - i);
                while (end - i >= min_left || (!skip && i < img_end)) {
                    const int N = (int) std::min(group, end - i);
                    const int32_t * tk = tokens.data() + i;
                    if (pipeline) {
                        const double c0 = now_ms();
                        prefill_group_here(tk, N, buf, skip, use_helper, layer_cone);
                        if (on_prefill_progress && other_busy()) pf_wait_all();
                        else next_->pf_worker_->wait();   // stage 1 finished the previous group and forwarded it downstream
                        if (posted && on_prefill_progress) on_prefill_progress(handed, n);
                        const int b = buf;
                        next_->pf_worker_->post([next = next_.get(), tk, N, b, c0, skip, use_helper, layer_cone]() {
                            next->pf_post_stage(tk, N, b, c0, skip, use_helper, layer_cone);
                        });
                        posted = true;
                        buf ^= 1;
                    } else {
                        prefill_group(tk, N, skip, use_helper, layer_cone);
                    }
                    i += N;
                    handed = i;
                    if (!pipeline && on_prefill_progress) on_prefill_progress(i, n);
                }
            }
            if (posted) {
                pf_wait_all();
                posted = false;
                if (on_prefill_progress) on_prefill_progress(handed, n);
            }
        } catch (...) {
            settle();
            try { release(); } catch (...) {}
            throw;
        }
        release();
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

}  // namespace bnk
