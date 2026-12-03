// One-token IQ2_XXS x Q8_K dot variants on real rows of a deepseek41 GGUF (decode's CPU experts), against ggml's
// vec_dot: each variant must give the same bits for every row, then its speed single-threaded on rows in cache
// (the pool is compute-bound: warm and cold run at the same 31 GB/s).
//   bench_iq2xxs MODEL.gguf [layer=3] [experts=4]
#include <immintrin.h>
#include <sys/mman.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <thread>
#include <atomic>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "core/gguf_model.h"
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml.h"

using namespace bnk;

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static inline float hsum8(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// 4 x 7-bit sign indices (bits 0-27 of v) -> 4 bytes, each with its even-parity 8th bit (ggml's keven_signs)
static inline uint32_t ext_signs(uint32_t v) {
    const uint32_t e = (v & 0x7Fu) | ((v << 1) & 0x7F00u) | ((v << 2) & 0x7F0000u) | ((v << 3) & 0x7F000000u);
    uint32_t t = e ^ (e >> 4);
    t ^= t >> 2;
    t ^= t >> 1;
    return e | ((t & 0x01010101u) << 7);
}

static const __m256i kmask1 = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                                               3, 3, 3, 3);
static const __m256i kmask2 = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16,
                                               32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
// 32 bytes, 0xFF where the weight is negative
static inline __m256i sign_mask(uint32_t e) {
    const __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32((int) e), kmask1);
    return _mm256_cmpeq_epi8(_mm256_and_si256(b, kmask2), kmask2);
}
static inline __m256i apply(__m256i q8, __m256i m) { return _mm256_sub_epi8(_mm256_xor_si256(q8, m), m); }

// V1: signs computed (no table), the grid as ggml builds it
static float dot_v1(int n, const block_iq2_xxs * x, const block_q8_K * y) {
    const int nb = n / QK_K;
    __m256 acc = _mm256_setzero_ps();
    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *) aux32;
    for (int i = 0; i < nb; ++i) {
        const float d = _cvtsh_ss(x[i].d) * y[i].d;
        const uint16_t * q2 = x[i].qs;
        const int8_t * q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256(), sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
            memcpy(aux32, q2, 4 * sizeof(uint32_t)); q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]], iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]], iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
            const __m256i q8s_1 = apply(q8_1, sign_mask(ext_signs(aux32[1])));
            const __m256i q8s_2 = apply(q8_2, sign_mask(ext_signs(aux32[3])));
            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = aux32[1] >> 28, ls2 = aux32[3] >> 28;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), acc);
    }
    return 0.125f * hsum8(acc);
}

// V2: V1 for R rows at once against the same token (its q8 loaded once for all of them)
template <int R>
static void dot_v2(int n, const block_iq2_xxs * const * x, const block_q8_K * y, float * s) {
    const int nb = n / QK_K;
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t * q8 = y[i].qs;
        __m256i s1[R], s2[R];
        for (int r = 0; r < R; ++r) s1[r] = s2[r] = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) (q8 + 32 * ib32));
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) (q8 + 32 * ib32 + 32));
            for (int r = 0; r < R; ++r) {
                uint32_t aux32[4];
                const uint8_t * aux8 = (const uint8_t *) aux32;
                memcpy(aux32, x[r][i].qs + 4 * ib32, 4 * sizeof(uint32_t));
                const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]], iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
                const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]], iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
                const __m256i dot1 = _mm256_maddubs_epi16(q2_1, apply(q8_1, sign_mask(ext_signs(aux32[1]))));
                const __m256i dot2 = _mm256_maddubs_epi16(q2_2, apply(q8_2, sign_mask(ext_signs(aux32[3]))));
                const uint16_t ls1 = aux32[1] >> 28, ls2 = aux32[3] >> 28;
                s1[r] = _mm256_add_epi32(s1[r], _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1)));
                s2[r] = _mm256_add_epi32(s2[r], _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1)));
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = _cvtsh_ss(x[r][i].d) * y[i].d;
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(s1[r], s2[r])), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = 0.125f * hsum8(acc[r]);
}

// V3: ggml's AVX2 kernel as it is, plus a software prefetch of the weights `pf` bytes ahead
static int g_pf = 0;
// ggml's keven_signs_q2xs: for a 7-bit index, 8 bytes of +1 / -1 (0x01 / 0xFF), the 8th sign making the count even
struct EvenSigns {
    uint64_t v[128];
    EvenSigns() {
        for (int i = 0; i < 128; ++i) {
            const int bits = i | ((__builtin_popcount(i) & 1) << 7);
            uint64_t w = 0;
            for (int j = 0; j < 8; ++j) w |= (uint64_t) ((bits >> j) & 1 ? 0xFF : 0x01) << (8 * j);
            v[i] = w;
        }
    }
};
static const EvenSigns keven;
static float dot_v3(int n, const block_iq2_xxs * x, const block_q8_K * y) {
    const int nb = n / QK_K;
    const uint64_t * signs64 = keven.v;
    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *) aux32;
    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (g_pf) _mm_prefetch((const char *) (x + i) + g_pf, _MM_HINT_T0);
        const float d = _cvtsh_ss(x[i].d) * y[i].d;
        const uint16_t * q2 = x[i].qs;
        const int8_t * q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256(), sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
            memcpy(aux32, q2, 4 * sizeof(uint32_t)); q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]], iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]], iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
            const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                                   signs64[(aux32[1] >> 7) & 127], signs64[(aux32[1] >> 0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[3] >> 21) & 127], signs64[(aux32[3] >> 14) & 127],
                                                   signs64[(aux32[3] >> 7) & 127], signs64[(aux32[3] >> 0) & 127]);
            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8_1, s2_1));
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(q8_2, s2_2));
            const uint16_t ls1 = aux32[1] >> 28, ls2 = aux32[3] >> 28;
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1)));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1)));
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    return 0.125f * hsum8(accumf);
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: bench_iq2xxs MODEL.gguf [layer] [experts]\n"); return 1; }
    ggml_cpu_init();
    const int il = argc > 2 ? atoi(argv[2]) : 3;
    const int ne = argc > 3 ? atoi(argv[3]) : 4;
    GgufModel g;
    g.open(argv[1]);
    const TensorRef & t = g.get("blk." + std::to_string(il) + ".ffn_gate_exps.weight");
    if (t.type != GGML_TYPE_IQ2_XXS) { fprintf(stderr, "layer %d gate is %s, not iq2_xxs\n", il, ggml_type_name((ggml_type) t.type)); return 1; }
    const int n = (int) t.ne[0], rows = (int) t.ne[1] * ne;   // the first `ne` experts' rows
    const size_t rb = ggml_row_size(GGML_TYPE_IQ2_XXS, n);
    std::vector<uint8_t> w(rb * rows);
    memcpy(w.data(), t.data, w.size());
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    std::vector<float> xf(n);
    for (auto & v : xf) v = nd(rng);
    std::vector<block_q8_K> yq(n / QK_K);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(xf.data(), yq.data(), n);
    const auto * tr = ggml_get_type_traits_cpu(GGML_TYPE_IQ2_XXS);
    auto row = [&](int r) { return (const block_iq2_xxs *) (w.data() + rb * r); };
    std::vector<float> ref(rows), got(rows);
    for (int r = 0; r < rows; ++r) tr->vec_dot(n, &ref[r], 0, row(r), 0, yq.data(), 0, 1);
    auto check = [&](const char * name) {
        int bad = 0;
        for (int r = 0; r < rows; ++r) bad += memcmp(&ref[r], &got[r], 4) != 0;
        printf("%-28s %s (%d of %d rows differ)\n", name, bad ? "DIFFERS" : "bit-identical", bad, rows);
    };
    for (int r = 0; r < rows; ++r) got[r] = dot_v1(n, row(r), yq.data());
    check("v1 computed signs");
    for (int r = 0; r + 2 <= rows; r += 2) { const block_iq2_xxs * xs[2] = {row(r), row(r + 1)}; dot_v2<2>(n, xs, yq.data(), &got[r]); }
    check("v2 2 rows");
    for (int r = 0; r + 4 <= rows; r += 4) { const block_iq2_xxs * xs[4] = {row(r), row(r + 1), row(r + 2), row(r + 3)}; dot_v2<4>(n, xs, yq.data(), &got[r]); }
    check("v2 4 rows");
    g_pf = 2048;
    for (int r = 0; r < rows; ++r) got[r] = dot_v3(n, row(r), yq.data());
    check("v3 ggml + prefetch");

    printf("%d rows of %d (%.1f MiB; layer %d)\n", rows, n, rows * rb / 1048576.0, il);
    auto time = [&](const char * name, auto fn) {
        fn();
        double best = 1e30;
        for (int k = 0; k < 7; ++k) { const double t0 = now_ms(); fn(); best = std::min(best, now_ms() - t0); }
        printf("%-28s %8.3f ms  %6.2f ns/row-block  %5.2f GB/s single thread\n", name, best, best * 1e6 / (rows * (n / QK_K)),
               rows * rb / (best * 1e6));
    };
    float sink = 0;
    time("ggml vec_dot", [&] { for (int r = 0; r < rows; ++r) { tr->vec_dot(n, &got[r], 0, row(r), 0, yq.data(), 0, 1); } sink += got[0]; });
    time("v1 computed signs", [&] { for (int r = 0; r < rows; ++r) got[r] = dot_v1(n, row(r), yq.data()); sink += got[0]; });
    time("v2 2 rows", [&] { for (int r = 0; r + 2 <= rows; r += 2) { const block_iq2_xxs * xs[2] = {row(r), row(r + 1)}; dot_v2<2>(n, xs, yq.data(), &got[r]); } sink += got[0]; });
    time("v2 4 rows", [&] { for (int r = 0; r + 4 <= rows; r += 4) { const block_iq2_xxs * xs[4] = {row(r), row(r + 1), row(r + 2), row(r + 3)}; dot_v2<4>(n, xs, yq.data(), &got[r]); } sink += got[0]; });
    printf("(%g)\n", sink * 0);

    // threaded, from DRAM: BNK_MT_EXPERTS experts' rows (default 64, ~180 MB) split evenly over N plain threads
    const int mt_e = getenv("BNK_MT_EXPERTS") ? atoi(getenv("BNK_MT_EXPERTS")) : 64;
    const int mrows = (int) t.ne[1] * mt_e;
    // BNK_MT_THP=0: the buffer on 4 KiB pages (MADV_NOHUGEPAGE), 1: huge pages asked for (MADV_HUGEPAGE)
    const size_t bigsz = rb * mrows;
    uint8_t * bigp = (uint8_t *) mmap(nullptr, bigsz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (getenv("BNK_MT_THP")) madvise(bigp, bigsz, atoi(getenv("BNK_MT_THP")) ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    struct BigBuf { uint8_t * p; size_t n; uint8_t * data() { return p; } size_t size() const { return n; } } big{bigp, bigsz};
    for (size_t off = 0; off < bigsz; off += t.nbytes) memcpy(bigp + off, t.data, std::min(t.nbytes, bigsz - off));
    std::vector<float> outs(mrows);
    g_pf = getenv("BNK_PF") ? atoi(getenv("BNK_PF")) : -1;   // -1: ggml's vec_dot; 0: the copy without prefetch
    for (int nt : {12, 24}) {
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            std::atomic<int> go{0};
            std::vector<std::thread> th;
            std::vector<double> ts(nt), te(nt);
            const double t0 = now_ms();
            for (int k = 0; k < nt; ++k)
                th.emplace_back([&, k] {
                    ts[k] = now_ms() - t0;
                    if (getenv("BNK_MT_PIN")) {
                        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(k, &cs); pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
                    }
                    // BNK_MT_DYN=rows: claim ranges of that many rows from a shared counter instead of a fixed slice
                    static const int dyn = getenv("BNK_MT_DYN") ? atoi(getenv("BNK_MT_DYN")) : 0;
                    auto do_rows = [&](int b, int e) {
                        for (int r = b; r < e; ++r) {
                            const block_iq2_xxs * xr = (const block_iq2_xxs *) (big.data() + rb * r);
                            if (g_pf >= 0) outs[r] = dot_v3(n, xr, yq.data());
                            else tr->vec_dot(n, &outs[r], 0, xr, 0, yq.data(), 0, 1);
                        }
                    };
                    if (dyn > 0) {
                        for (int b = go.fetch_add(dyn); b < mrows; b = go.fetch_add(dyn)) do_rows(b, std::min(mrows, b + dyn));
                    } else {
                        do_rows((int) ((int64_t) mrows * k / nt), (int) ((int64_t) mrows * (k + 1) / nt));
                    }
                    te[k] = now_ms() - t0;
                });
            for (auto & x : th) x.join();
            if (getenv("BNK_MT_TIMES") && rep == 2) {
                printf("  %d threads [start-end ms]:", nt);
                for (int k = 0; k < nt; ++k) printf(" %.1f-%.1f", ts[k], te[k]);
                printf("\n");
            }
            best = std::min(best, now_ms() - t0);
        }
        printf("%s pf %d, %2d threads, DRAM: %7.2f ms  %6.1f GB/s\n", g_pf < 0 ? "ggml vec_dot" : "v3", g_pf, nt, best, big.size() / (best * 1e6));
    }
    // threaded, each thread on its own 64 rows (~85 KB, L2-resident) many times: the cores alone, no memory traffic
    const int l2rows = 64, loops = getenv("BNK_MT_LOOPS") ? atoi(getenv("BNK_MT_LOOPS")) : 400;
    for (int nt : {1, 6, 12, 18, 24, 36, 48}) {
        std::vector<std::thread> th;
        std::vector<double> rate(nt);
        const double t0 = now_ms();
        for (int k = 0; k < nt; ++k)
            th.emplace_back([&, k] {
                if (getenv("BNK_MT_PIN")) {   // 1: CPU k; 2: CPU 2k (every other CPU)
                    const int cpu = atoi(getenv("BNK_MT_PIN")) == 2 ? (2 * k) % 48 : k;
                    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpu, &cs); pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
                }
                std::vector<uint8_t> mine(rb * l2rows);
                memcpy(mine.data(), big.data() + rb * (size_t) ((k * l2rows) % (mrows - l2rows)), mine.size());
                float o[l2rows];
                const double a = now_ms();
                for (int it = 0; it < loops; ++it)
                    for (int r = 0; r < l2rows; ++r)
                        tr->vec_dot(n, &o[r], 0, (const block_iq2_xxs *) (mine.data() + rb * r), 0, yq.data(), 0, 1);
                rate[k] = mine.size() * (double) loops / ((now_ms() - a) * 1e6);
            });
        for (auto & x : th) x.join();
        const double wall = now_ms() - t0;
        double sum = 0, mn = 1e9, mx = 0;
        for (double r : rate) { sum += r; mn = std::min(mn, r); mx = std::max(mx, r); }
        printf("ggml vec_dot, %2d threads, L2-resident: %6.1f GB/s total (per thread %.2f-%.2f), wall %.0f ms\n", nt, sum, mn, mx, wall);
        if (getenv("BNK_MT_PERCPU") && nt == 24) {
            printf("  per thread (GB/s):");
            for (int k = 0; k < nt; ++k) printf(" %d:%.2f", k, rate[k]);
            printf("\n");
        }
    }
    return 0;
}
