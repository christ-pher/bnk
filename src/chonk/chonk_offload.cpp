#include "chonk/chonk_offload.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#include <sys/mman.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "ggml.h"
#include "kernels/rfmt_impl.h"

namespace bnk {

namespace {

inline float e8m0h_host(uint8_t x) {
    const uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t) (x - 1u) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float relu2c_host(float x, float c) {
    if (x <= 0.f) return 0.f;
    const float v = c * std::tanh(x / c);
    return v * v;
}

inline void quantize_block32(const float * x, int8_t * q, float * d) {
    float amax = 0.f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float dd = amax / 127.f;
    const float id = dd > 0.f ? 1.f / dd : 0.f;
    for (int j = 0; j < 32; ++j) {
        int v = (int) std::lrintf(x[j] * id);
        if (v > 127) v = 127;
        else if (v < -127) v = -127;
        q[j] = (int8_t) v;
    }
    *d = dd;
}

#ifdef __AVX2__
inline float hsum8_avx2(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int NT>
inline void dot_mxfp4_r_rows(const uint8_t * row, const RLayout & L,
                             const int8_t * const * xq, const float * const * xd, float * out) {
    const uint8_t * A = row + L.off_a;
    const uint8_t * B = row + L.off_b;
    const int nsb = L.nsb;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i lut = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[NT];
    for (int i = 0; i < NT; ++i) acc[i] = _mm256_setzero_ps();
    for (int sb = 0; sb < nsb; ++sb) {
        const __m128i q16 = _mm_loadu_si128((const __m128i *) (A + 16 * sb));
        const __m128i lo = _mm_and_si128(q16, m0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(q16, 4), m0f);
        const __m256i nibs = _mm256_set_m128i(hi, lo);
        const __m256i w32 = _mm256_shuffle_epi8(lut, nibs);
        const __m256i aw = _mm256_abs_epi8(w32);
        const float dw = e8m0h_host(B[sb]);
        for (int i = 0; i < NT; ++i) {
            const __m256i x32 = _mm256_loadu_si256((const __m256i *) (xq[i] + 32 * sb));
            const __m256i sx = _mm256_sign_epi8(x32, w32);
            const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
            const __m256i p32 = _mm256_madd_epi16(p16, ones16);
            acc[i] = _mm256_fmadd_ps(_mm256_set1_ps(dw * xd[i][sb]), _mm256_cvtepi32_ps(p32), acc[i]);
        }
    }
    for (int i = 0; i < NT; ++i) out[i] = hsum8_avx2(acc[i]);
}
#else
static constexpr int8_t kMxfp4Lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
template <int NT>
inline void dot_mxfp4_r_rows(const uint8_t * row, const RLayout & L,
                             const int8_t * const * xq, const float * const * xd, float * out) {
    const uint8_t * A = row + L.off_a;
    const uint8_t * B = row + L.off_b;
    const int nsb = L.nsb;
    float acc[NT];
    for (int i = 0; i < NT; ++i) acc[i] = 0.f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t * q = A + 16 * sb;
        const float dw = e8m0h_host(B[sb]);
        for (int i = 0; i < NT; ++i) {
            const int8_t * x = xq[i] + 32 * sb;
            int s = 0;
            for (int j = 0; j < 16; ++j) {
                s += (int) kMxfp4Lut[q[j] & 0xF] * (int) x[j];
                s += (int) kMxfp4Lut[q[j] >> 4] * (int) x[j + 16];
            }
            acc[i] += dw * (float) s * xd[i][sb];
        }
    }
    for (int i = 0; i < NT; ++i) out[i] = acc[i];
}
#endif

}  // namespace

// ------------------------------------------------------------------------------------------------ ChonkHostStore
ChonkHostStore::~ChonkHostStore() {
    if (base_) {
        if (pinned_) cudaHostUnregister(base_);
        munmap(base_, total_bytes_);
    }
}

void ChonkHostStore::build(const GgufModel & g, const ChonkConfig & cfg, int threads, bool verbose) {
    n_exp_ = cfg.n_exp;
    up_L_ = r_layout(F_MXFP4, cfg.L);
    dn_L_ = r_layout(F_MXFP4, cfg.F_exp);
    up_bytes_ = (size_t) cfg.F_exp * up_L_.row_bytes;
    dn_bytes_ = (size_t) cfg.L * dn_L_.row_bytes;
    blob_bytes_ = (up_bytes_ + dn_bytes_ + 63) & ~(size_t) 63;

    block_to_moe_.assign(cfg.n_block, -1);
    std::vector<int> moe_blocks;
    for (int b = 0; b < cfg.n_block; ++b) {
        if (cfg.ffn[b] == 'E') {
            block_to_moe_[b] = (int) moe_blocks.size();
            moe_blocks.push_back(b);
        }
    }
    n_moe_ = (int) moe_blocks.size();
    if (n_moe_ == 0) return;

    total_bytes_ = (size_t) n_moe_ * (size_t) n_exp_ * blob_bytes_;
    const double t0 = now_ms();
    void * p = mmap(nullptr, total_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED)
        throw std::runtime_error("nemochonk offload: cannot allocate " +
                                 std::to_string(total_bytes_ / (1ULL << 30)) + " GiB host RAM for routed experts");
    madvise(p, total_bytes_, MADV_HUGEPAGE);
    base_ = (uint8_t *) p;

    // Gather source tensor references up front (zero contention in worker threads)
    struct LayerSrc {
        const uint8_t * up_data = nullptr;
        const uint8_t * dn_data = nullptr;
        size_t up_src_rb = 0, dn_src_rb = 0;
        size_t up_exp_src = 0, dn_exp_src = 0;
    };
    std::vector<LayerSrc> srcs(n_moe_);
    for (int m = 0; m < n_moe_; ++m) {
        const int b = moe_blocks[m];
        const TensorRef & tu = g.get("blk." + std::to_string(b) + ".ffn_up_exps");
        const TensorRef & td = g.get("blk." + std::to_string(b) + ".ffn_down_exps");
        if (tu.type != GGML_TYPE_MXFP4 || td.type != GGML_TYPE_MXFP4)
            throw std::runtime_error("nemochonk offload: routed experts must be MXFP4");
        if (tu.nrows() != (int64_t) cfg.n_exp * cfg.F_exp || tu.ne[0] != cfg.L ||
            td.nrows() != (int64_t) cfg.n_exp * cfg.L || td.ne[0] != cfg.F_exp)
            throw std::runtime_error("nemochonk offload: unexpected expert tensor shape");
        srcs[m] = {tu.data, td.data, tu.row_bytes(), td.row_bytes(),
                   (size_t) cfg.F_exp * tu.row_bytes(), (size_t) cfg.L * td.row_bytes()};
    }

    const int nt = std::max(1, std::min(threads > 0 ? threads : 16, 32));
    const int total_jobs = n_moe_ * n_exp_;
    std::atomic<int> next{0};
    auto worker = [&]() {
        for (int job; (job = next.fetch_add(1)) < total_jobs;) {
            const int m = job / n_exp_;
            const int e = job % n_exp_;
            const LayerSrc & S = srcs[m];
            uint8_t * dst = base_ + (size_t) job * blob_bytes_;
            const uint8_t * su = S.up_data + (size_t) e * S.up_exp_src;
            for (int r = 0; r < cfg.F_exp; ++r)
                rfmt_repack_row(up_L_, su + (size_t) r * S.up_src_rb, dst + (size_t) r * up_L_.row_bytes);
            const uint8_t * sd = S.dn_data + (size_t) e * S.dn_exp_src;
            uint8_t * dst_dn = dst + up_bytes_;
            for (int r = 0; r < cfg.L; ++r)
                rfmt_repack_row(dn_L_, sd + (size_t) r * S.dn_src_rb, dst_dn + (size_t) r * dn_L_.row_bytes);
        }
    };
    std::vector<std::thread> workers;
    for (int i = 0; i < nt; ++i) workers.emplace_back(worker);
    for (auto & th : workers) th.join();
    const double t1 = now_ms();

    // Register as page-locked for full-speed PCIe DMA (gracefully falls back to unpinned if OS limit prevents it)
    const bool pin_want = env_int("BNK_CHONK_PIN_HOST", 1) != 0;
    if (pin_want) {
        pinned_ = cudaHostRegister(base_, total_bytes_, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess;
        if (!pinned_) cudaGetLastError();
    }
    if (verbose) {
        fprintf(stderr, "bnk: nemochonk offload: host store %d experts across %d MoE layers, %.2f GiB in RAM (repacked in %.1f s, %s)\n",
                total_jobs, n_moe_, total_bytes_ / double(1 << 30), (t1 - t0) / 1000.0,
                pinned_ ? "page-locked for DMA" : "unpinned");
    }
}

// ------------------------------------------------------------------------------------------------ ChonkCpuPool
void ChonkCpuPool::init(int n_threads, int max_T, int max_k, int L, int F) {
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    int nt = n_threads > 0 ? n_threads : env_int("BNK_CPU_THREADS", std::min(24, std::max(1, hw / 2)));
    nt = std::max(1, std::min(nt, hw));
    n_threads_ = nt;
    max_T_ = max_T;
    max_P_ = max_T * max_k;
    L_ = L;
    F_ = F;
    pool_ = std::make_unique<SpinPool>(nt - 1);
    xq_.resize((size_t) max_T * L);
    xd_.resize((size_t) max_T * (L / 32));
    hq_.resize((size_t) max_P_ * F);
    hd_.resize((size_t) max_P_ * (F / 32));
    y_.resize((size_t) max_P_ * L);
    tok_used_.resize(max_T);
}

void ChonkCpuPool::compute(const ChonkHostStore & store, int block_idx, const std::vector<ChonkMissTask> & tasks,
                           const float * lat_x, float * out, int T, int L, int F, float clamp) {
    std::memset(out, 0, (size_t) T * L * sizeof(float));
    if (tasks.empty()) return;

    // Quantize each token's latent vector once (only for tokens that have at least one miss)
    std::fill(tok_used_.begin(), tok_used_.begin() + T, 0);
    for (const auto & tk : tasks) tok_used_[tk.t] = 1;
    const int nsb_L = L >> 5;
    for (int t = 0; t < T; ++t) {
        if (!tok_used_[t]) continue;
        const float * xr = lat_x + (size_t) t * L;
        int8_t * qr = xq_.data() + (size_t) t * L;
        float * dr = xd_.data() + (size_t) t * nsb_L;
        for (int sb = 0; sb < nsb_L; ++sb) quantize_block32(xr + sb * 32, qr + sb * 32, dr + sb);
    }

    // Group tasks by expert ID so multi-token verify windows share weight decode across tokens
    std::vector<int> order(tasks.size());
    for (size_t i = 0; i < tasks.size(); ++i) order[i] = (int) i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return tasks[a].e != tasks[b].e ? tasks[a].e < tasks[b].e : tasks[a].t < tasks[b].t;
    });

    struct Group {
        int e = 0;
        int p0 = 0;
        int n = 0;
        const uint8_t * blob = nullptr;
    };
    std::vector<Group> groups;
    groups.reserve(tasks.size());
    std::vector<int> g_tok(tasks.size());
    std::vector<float> g_w(tasks.size());
    for (size_t i = 0; i < order.size();) {
        const int e = tasks[order[i]].e;
        const int p0 = (int) i;
        while (i < order.size() && tasks[order[i]].e == e) {
            g_tok[i] = tasks[order[i]].t;
            g_w[i] = tasks[order[i]].w;
            ++i;
        }
        groups.push_back(Group{e, p0, (int) i - p0, store.blob(block_idx, e)});
    }

    const RLayout & up_L = store.up_layout();
    const RLayout & dn_L = store.dn_layout();
    const size_t up_bytes = store.up_bytes();
    const int n_groups = (int) groups.size();
    const int nsb_F = F >> 5;
    const int total_up_blks = n_groups * nsb_F;   // each work unit = 32 consecutive up rows -> 1 quant block!

    // Pass 1: Up projection + relu2c + int8 quantization into (hq_, hd_)
    pool_->run([&](int part, int nparts) {
        const int w0 = (int) ((int64_t) total_up_blks * part / nparts);
        const int w1 = (int) ((int64_t) total_up_blks * (part + 1) / nparts);
        float tmp[4][32];
        for (int w = w0; w < w1; ++w) {
            const int gi = w / nsb_F;
            const int b_out = w % nsb_F;
            const int r0 = b_out * 32;
            const Group & G = groups[gi];
            const uint8_t * up_w = G.blob + (size_t) r0 * up_L.row_bytes;
            for (int off = 0; off < G.n; off += 4) {
                const int m = std::min(4, G.n - off);
                const int8_t * xqp[4];
                const float * xdp[4];
                for (int i = 0; i < m; ++i) {
                    const int t = g_tok[G.p0 + off + i];
                    xqp[i] = xq_.data() + (size_t) t * L;
                    xdp[i] = xd_.data() + (size_t) t * nsb_L;
                }
                for (int rr = 0; rr < 32; ++rr) {
                    const uint8_t * row = up_w + (size_t) rr * up_L.row_bytes;
                    float v[4];
                    if (m == 1) dot_mxfp4_r_rows<1>(row, up_L, xqp, xdp, v);
                    else if (m == 2) dot_mxfp4_r_rows<2>(row, up_L, xqp, xdp, v);
                    else if (m == 3) dot_mxfp4_r_rows<3>(row, up_L, xqp, xdp, v);
                    else dot_mxfp4_r_rows<4>(row, up_L, xqp, xdp, v);
                    for (int i = 0; i < m; ++i) tmp[i][rr] = relu2c_host(v[i], clamp);
                }
                for (int i = 0; i < m; ++i) {
                    const int slot = G.p0 + off + i;
                    quantize_block32(tmp[i], hq_.data() + (size_t) slot * F + r0,
                                     hd_.data() + (size_t) slot * nsb_F + b_out);
                }
            }
        }
    });

    // Pass 2: Down projection into y_[slot][0..L-1]
    const int dn_blk_rows = 16;
    const int dn_blks_per_g = (L + dn_blk_rows - 1) / dn_blk_rows;
    const int total_dn_blks = n_groups * dn_blks_per_g;
    pool_->run([&](int part, int nparts) {
        const int w0 = (int) ((int64_t) total_dn_blks * part / nparts);
        const int w1 = (int) ((int64_t) total_dn_blks * (part + 1) / nparts);
        for (int w = w0; w < w1; ++w) {
            const int gi = w / dn_blks_per_g;
            const int r0 = (w % dn_blks_per_g) * dn_blk_rows;
            const int r1 = std::min(L, r0 + dn_blk_rows);
            const Group & G = groups[gi];
            const uint8_t * dn_w = G.blob + up_bytes;
            for (int off = 0; off < G.n; off += 4) {
                const int m = std::min(4, G.n - off);
                const int8_t * hqp[4];
                const float * hdp[4];
                for (int i = 0; i < m; ++i) {
                    const int slot = G.p0 + off + i;
                    hqp[i] = hq_.data() + (size_t) slot * F;
                    hdp[i] = hd_.data() + (size_t) slot * nsb_F;
                }
                for (int r = r0; r < r1; ++r) {
                    const uint8_t * row = dn_w + (size_t) r * dn_L.row_bytes;
                    float v[4];
                    if (m == 1) dot_mxfp4_r_rows<1>(row, dn_L, hqp, hdp, v);
                    else if (m == 2) dot_mxfp4_r_rows<2>(row, dn_L, hqp, hdp, v);
                    else if (m == 3) dot_mxfp4_r_rows<3>(row, dn_L, hqp, hdp, v);
                    else dot_mxfp4_r_rows<4>(row, dn_L, hqp, hdp, v);
                    for (int i = 0; i < m; ++i) y_[(size_t) (G.p0 + off + i) * L + r] = v[i];
                }
            }
        }
    });

    // Weighted sum across missed experts into out[t][0..L-1]
    for (size_t p = 0; p < tasks.size(); ++p) {
        const float wt = g_w[p];
        float * dst = out + (size_t) g_tok[p] * L;
        const float * src = y_.data() + p * L;
        for (int r = 0; r < L; ++r) dst[r] += wt * src[r];
    }
}

// ------------------------------------------------------------------------------------------------ ChonkStageCache
ChonkStageCache::~ChonkStageCache() {
    if (!active_) return;
    DeviceScope ds(dev_);
    if (swap_st_) cudaStreamSynchronize(swap_st_);
    if (pf_copy_st_) cudaStreamSynchronize(pf_copy_st_);
    if (swap_ev_) cudaEventDestroy(swap_ev_);
    if (swap_st_) cudaStreamDestroy(swap_st_);
    if (ev_route_) cudaEventDestroy(ev_route_);
    if (pf_copy_st_) cudaStreamDestroy(pf_copy_st_);
    for (int i = 0; i < 2; ++i) {
        if (pf_ready_[i]) cudaEventDestroy(pf_ready_[i]);
        if (pf_done_[i]) cudaEventDestroy(pf_done_[i]);
    }
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_w_) cudaFreeHost(h_w_);
    if (h_lat_) cudaFreeHost(h_lat_);
    if (h_cpu_out_) cudaFreeHost(h_cpu_out_);
}

void ChonkStageCache::init(int dev, const ChonkHostStore & store, const ChonkConfig & cfg, int b0, int b1,
                           size_t budget_bytes, const Ranking & rank, int pf_stage_exps, cudaStream_t st, bool verbose) {
    DeviceScope ds(dev);
    active_ = true;
    dev_ = dev;
    b0_ = b0;
    b1_ = b1;
    nb_ = b1 - b0;
    n_exp_ = cfg.n_exp;
    blob_bytes_ = store.blob_bytes();
    pf_stage_exps_ = std::max(1, pf_stage_exps);

    CUDA_CHECK(cudaStreamCreateWithFlags(&swap_st_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&swap_ev_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_route_, cudaEventDisableTiming));
    CUDA_CHECK(cudaStreamCreateWithFlags(&pf_copy_st_, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&pf_ready_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&pf_done_[i], cudaEventDisableTiming));
        pf_stage_[i].alloc((size_t) pf_stage_exps_ * blob_bytes_);
    }

    // Decode overlap host/device buffers (max kChonkWin=16 rows, k <= 32)
    constexpr int kMaxWin = 16;
    const size_t max_p = (size_t) kMaxWin * std::max(cfg.n_used, 32);
    CUDA_CHECK(cudaMallocHost(&h_ids_, max_p * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_w_, max_p * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_lat_, (size_t) kMaxWin * cfg.L * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_cpu_out_, (size_t) kMaxWin * cfg.L * sizeof(float)));
    d_cpu_out_.alloc((size_t) kMaxWin * cfg.L);

    slots_.assign(nb_, 0);
    vram_buf_.resize(nb_);
    d_slot_of_.resize(nb_);
    h_slot_of_.resize(nb_);
    slot_exp_.resize(nb_);
    counts_.resize(nb_);
    heat_.resize(nb_);

    std::vector<int> moe_lbs;
    for (int lb = 0; lb < nb_; ++lb) {
        if (cfg.ffn[b0 + lb] != 'E') continue;
        moe_lbs.push_back(lb);
        h_slot_of_[lb].assign(n_exp_, -1);
        counts_[lb].assign(n_exp_, 0);
        heat_[lb].assign(n_exp_, 0.f);
        d_slot_of_[lb].alloc(n_exp_);
    }

    const int n_moe = (int) moe_lbs.size();
    const int max_total_slots = n_moe * n_exp_;
    const int total_slots = blob_bytes_ > 0 ? (int) std::min<size_t>((size_t) max_total_slots, budget_bytes / blob_bytes_) : 0;

    // Choose initial resident experts per MoE block from `rank` (if available) or evenly across layers
    std::vector<std::vector<int>> init_exps(nb_);
    if (total_slots > 0 && n_moe > 0) {
        std::vector<uint8_t> picked((size_t) nb_ * n_exp_, 0);
        int used = 0;
        for (const auto & [b, e] : rank) {
            if (used >= total_slots) break;
            if (b < b0 || b >= b1 || e < 0 || e >= n_exp_) continue;
            const int lb = b - b0;
            if (cfg.ffn[b] != 'E') continue;
            if (picked[(size_t) lb * n_exp_ + e]) continue;
            picked[(size_t) lb * n_exp_ + e] = 1;
            init_exps[lb].push_back(e);
            ++used;
        }
        // Fill remaining capacity round-robin across this stage's MoE layers
        if (used < total_slots) {
            for (int e = 0; e < n_exp_ && used < total_slots; ++e) {
                for (int lb : moe_lbs) {
                    if (used >= total_slots) break;
                    if (picked[(size_t) lb * n_exp_ + e]) continue;
                    picked[(size_t) lb * n_exp_ + e] = 1;
                    init_exps[lb].push_back(e);
                    ++used;
                }
            }
        }
    }

    total_resident_ = 0;
    total_vram_bytes_ = 0;
    const double t0 = now_ms();
    for (int lb : moe_lbs) {
        const int ns = (int) init_exps[lb].size();
        slots_[lb] = ns;
        slot_exp_[lb].assign(ns, -1);
        if (ns > 0) {
            const size_t lb_bytes = (size_t) ns * blob_bytes_;
            vram_buf_[lb].alloc(lb_bytes);
            total_vram_bytes_ += lb_bytes;
            total_resident_ += ns;
            for (int s = 0; s < ns; ++s) {
                const int e = init_exps[lb][s];
                h_slot_of_[lb][e] = s;
                slot_exp_[lb][s] = e;
                heat_[lb][e] = 1.f;
                CUDA_CHECK(cudaMemcpyAsync(vram_buf_[lb].p + (size_t) s * blob_bytes_,
                                           store.blob(b0 + lb, e), blob_bytes_, cudaMemcpyHostToDevice, st));
            }
        }
        upload_slot_table(lb, st);
    }
    CUDA_CHECK(cudaStreamSynchronize(st));

    if (verbose) {
        fprintf(stderr, "bnk: nemochonk offload: GPU %d: %d/%d routed experts resident in VRAM (%.2f GiB, %.0f%%) + %.0f MiB prefill staging (filled in %.1f s)\n",
                dev_, total_resident_, max_total_slots, total_vram_bytes_ / double(1 << 30),
                max_total_slots ? 100.0 * total_resident_ / max_total_slots : 0.0,
                (2.0 * pf_stage_exps_ * blob_bytes_) / double(1 << 20), (now_ms() - t0) / 1000.0);
    }
}

void ChonkStageCache::upload_slot_table(int lb, cudaStream_t st) {
    CUDA_CHECK(cudaMemcpyAsync(d_slot_of_[lb].p, h_slot_of_[lb].data(), (size_t) n_exp_ * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st));
}

void ChonkStageCache::record_routing(int lb, const int32_t * ids, int P) {
    if (!active_ || lb < 0 || lb >= nb_ || counts_[lb].empty()) return;
    auto & h = heat_[lb];
    auto & c = counts_[lb];
    for (int e = 0; e < n_exp_; ++e) h[e] *= 0.998f;
    for (int i = 0; i < P; ++i) {
        const int e = ids[i];
        if ((unsigned) e < (unsigned) n_exp_) {
            c[e] += 1;
            h[e] += 1.f;
        }
    }
}

void ChonkStageCache::finish_swaps(cudaStream_t st) {
    if (!active_ || in_flight_.empty()) return;
    DeviceScope ds(dev_);
    const cudaError_t q = cudaEventQuery(swap_ev_);
    if (q == cudaErrorNotReady) return;
    if (q != cudaSuccess) CUDA_CHECK(q);
    dirty_lb_.clear();
    for (const auto & sw : in_flight_) {
        h_slot_of_[sw.lb][sw.new_e] = sw.slot;
        slot_exp_[sw.lb][sw.slot] = sw.new_e;
        dirty_lb_.push_back(sw.lb);
        ++swaps_;
    }
    in_flight_.clear();
    std::sort(dirty_lb_.begin(), dirty_lb_.end());
    dirty_lb_.erase(std::unique(dirty_lb_.begin(), dirty_lb_.end()), dirty_lb_.end());
    for (int lb : dirty_lb_) upload_slot_table(lb, st);
}

void ChonkStageCache::wait_swaps(cudaStream_t st) {
    if (!active_ || in_flight_.empty()) return;
    DeviceScope ds(dev_);
    CUDA_CHECK(cudaEventSynchronize(swap_ev_));
    finish_swaps(st);
}

int ChonkStageCache::start_swaps(const ChonkHostStore & store, int max_swaps, cudaStream_t st) {
    if (!active_ || max_swaps <= 0 || !in_flight_.empty() || total_resident_ == 0) return 0;
    DeviceScope ds(dev_);

    struct Cand {
        int lb;
        int hot_e;
        int cold_slot;
        float gain;
    };
    std::vector<Cand> cands;
    for (int lb = 0; lb < nb_; ++lb) {
        const int ns = slots_[lb];
        if (ns <= 0 || ns >= n_exp_) continue;
        // Find hottest non-resident experts and coldest resident slots in this layer
        int hot_e = -1;
        float hot_v = 0.f;
        for (int e = 0; e < n_exp_; ++e) {
            if (h_slot_of_[lb][e] < 0 && heat_[lb][e] > hot_v) {
                hot_v = heat_[lb][e];
                hot_e = e;
            }
        }
        if (hot_e < 0 || hot_v < 1.5f) continue;
        int cold_s = -1;
        float cold_v = 1e30f;
        for (int s = 0; s < ns; ++s) {
            const int ce = slot_exp_[lb][s];
            if (ce >= 0 && heat_[lb][ce] < cold_v) {
                cold_v = heat_[lb][ce];
                cold_s = s;
            }
        }
        if (cold_s < 0) continue;
        if (hot_v > cold_v * 1.15f + 0.5f) {
            cands.push_back(Cand{lb, hot_e, cold_s, hot_v - cold_v});
        }
    }
    if (cands.empty()) return 0;
    std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) { return a.gain > b.gain; });
    const int n_do = std::min((int) cands.size(), max_swaps);
    dirty_lb_.clear();
    for (int i = 0; i < n_do; ++i) {
        const Cand & c = cands[i];
        const int cold_e = slot_exp_[c.lb][c.cold_slot];
        h_slot_of_[c.lb][cold_e] = -1;
        slot_exp_[c.lb][c.cold_slot] = -1;
        dirty_lb_.push_back(c.lb);
        CUDA_CHECK(cudaMemcpyAsync(vram_buf_[c.lb].p + (size_t) c.cold_slot * blob_bytes_,
                                   store.blob(b0_ + c.lb, c.hot_e), blob_bytes_,
                                   cudaMemcpyHostToDevice, swap_st_));
        in_flight_.push_back(InFlightSwap{c.lb, c.hot_e, c.cold_slot});
    }
    CUDA_CHECK(cudaEventRecord(swap_ev_, swap_st_));
    // Immediately publish the evictions (-1) on `st` so the next forward treats both cold_e and hot_e as misses
    // until swap_ev_ finishes. Zero race!
    for (int lb : dirty_lb_) upload_slot_table(lb, st);
    return n_do;
}

void ChonkStageCache::export_counts(std::vector<uint32_t> & counts_all, Ranking & resident_out) const {
    if (!active_) return;
    for (int lb = 0; lb < nb_; ++lb) {
        if (counts_[lb].empty()) continue;
        const int b = b0_ + lb;
        for (int e = 0; e < n_exp_; ++e) {
            counts_all[(size_t) b * n_exp_ + e] += counts_[lb][e];
            if (h_slot_of_[lb][e] >= 0) resident_out.push_back({b, e});
        }
    }
}

}  // namespace bnk
