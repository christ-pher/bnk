// One-token IQ2_XXS x Q8_K dot variants on real rows of a deepseek41 GGUF (decode's CPU experts), against ggml's
// vec_dot: each variant must give the same bits for every row, then its speed single-threaded on rows in cache
// (the pool is compute-bound: warm and cold run at the same 31 GB/s).
//   bench_iq2xxs MODEL.gguf [layer=3] [experts=4]
#include <immintrin.h>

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
    std::vector<uint8_t> big(rb * mrows);
    memcpy(big.data(), t.data, big.size());
    std::vector<float> outs(mrows);
    for (int nt : {1, 6, 12, 18, 24}) {
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            std::atomic<int> go{0};
            std::vector<std::thread> th;
            const double t0 = now_ms();
            for (int k = 0; k < nt; ++k)
                th.emplace_back([&, k] {
                    if (getenv("BNK_MT_PIN")) {
                        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(k, &cs); pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
                    }
                    const int b = (int) ((int64_t) mrows * k / nt), e = (int) ((int64_t) mrows * (k + 1) / nt);
                    for (int r = b; r < e; ++r)
                        tr->vec_dot(n, &outs[r], 0, (const block_iq2_xxs *) (big.data() + rb * r), 0, yq.data(), 0, 1);
                });
            for (auto & x : th) x.join();
            best = std::min(best, now_ms() - t0);
        }
        printf("ggml vec_dot, %2d threads, DRAM: %7.2f ms  %6.1f GB/s\n", nt, best, big.size() / (best * 1e6));
    }
    return 0;
}
