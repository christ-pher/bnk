// Multi-token AVX2 dot products: one decode of a weight row serves up to 4 activation rows.
// Adapted from ggml's AVX2 vec_dot kernels (ggml-cpu/arch/x86/quants.c, MIT): the weight decode (grid and sign
// lookups) is hoisted out of the per-token loop, which is what a verify window's shared experts need.
#include "cpu/mdot.h"

#include <immintrin.h>

#include <cstdlib>
#include <cstring>
#include <mutex>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml.h"
#include "ggml-impl.h"

namespace bnk {

namespace {

inline float hsum8(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}
inline float fp16(uint16_t h) { return _cvtsh_ss(h); }

// ggml's keven_signs_q2xs: for a 7-bit sign index, 8 int8 multipliers (+1/-1); the 8th sign makes the count even
struct EvenSigns {
    int8_t v[128][8];
    EvenSigns() {
        for (int i = 0; i < 128; ++i) {
            const int bits = i | ((__builtin_popcount(i) & 1) << 7);
            for (int j = 0; j < 8; ++j) v[i][j] = (bits >> j) & 1 ? -1 : 1;
        }
    }
};
const EvenSigns keven_signs;

const uint8_t k_mask1[32] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
const uint8_t k_mask2[32] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
                             1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};

// signed activations: (q8 ^ s) - s negates where the sign mask s is all ones
inline __m256i apply_sign(__m256i q8, __m256i s) { return _mm256_sub_epi8(_mm256_xor_si256(s, q8), s); }
inline __m256i sign_mask16(const uint16_t * signs, __m256i mask1, __m256i mask2) {
    __m256i a = _mm256_set1_epi32(signs[0] | ((uint32_t) signs[1] << 16));
    a = _mm256_and_si256(_mm256_shuffle_epi8(a, mask1), mask2);
    return _mm256_cmpeq_epi8(a, mask2);
}

// ---------------------------------------------------------------------------------------------- IQ3_XXS
template <int NT>
void iq3_xxs_rows(const block_iq3_xxs * x, int nb, const block_q8_K * const * y, float * s) {
    const uint64_t * signs64 = (const uint64_t *) keven_signs.v;
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    uint32_t aux32[2];
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16(x[i].d);
        const uint8_t * q3 = x[i].qs;
        const uint8_t * gas = x[i].qs + QK_K / 4;
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q2_1 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                                  iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            const __m256i q2_2 = _mm256_set_epi32(iq3xxs_grid[q3[15]], iq3xxs_grid[q3[14]], iq3xxs_grid[q3[13]], iq3xxs_grid[q3[12]],
                                                  iq3xxs_grid[q3[11]], iq3xxs_grid[q3[10]], iq3xxs_grid[q3[9]], iq3xxs_grid[q3[8]]);
            q3 += 16;
            memcpy(aux32, gas, 8);
            gas += 8;
            const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[0] >> 21) & 127], signs64[(aux32[0] >> 14) & 127],
                                                   signs64[(aux32[0] >> 7) & 127], signs64[(aux32[0] >> 0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                                   signs64[(aux32[1] >> 7) & 127], signs64[(aux32[1] >> 0) & 127]);
            const __m256i sc1 = _mm256_set1_epi16(2 * (aux32[0] >> 28) + 1);
            const __m256i sc2 = _mm256_set1_epi16(2 * (aux32[1] >> 28) + 1);
            for (int t = 0; t < NT; ++t) {
                const int8_t * q8 = y[t][i].qs + ib32 * 32;
                const __m256i a1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) q8), s2_1);
                const __m256i a2 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (q8 + 32)), s2_2);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_1, a1), sc1);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_2, a2), sc2);
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p1, p2));
            }
        }
        for (int t = 0; t < NT; ++t)
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
    }
    for (int t = 0; t < NT; ++t) s[t] = 0.25f * hsum8(acc[t]);
}

// ---------------------------------------------------------------------------------------------- IQ3_S
template <int NT>
void iq3_s_rows(const block_iq3_s * x, int nb, const block_q8_K * const * y, float * s) {
    const __m256i mask1 = _mm256_loadu_si256((const __m256i *) k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i *) k_mask2);
    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i idx_mask = _mm256_set1_epi32(256);
    union { __m256i vec[2]; uint32_t index[16]; } idx;
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16(x[i].d);
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint16_t * signs = (const uint16_t *) x[i].signs;
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i idx_l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) qs));
            qs += 16;
            idx.vec[0] = _mm256_set1_epi32(qh[ib32 + 0]);
            idx.vec[1] = _mm256_set1_epi32(qh[ib32 + 1]);
            idx.vec[0] = _mm256_and_si256(_mm256_sllv_epi32(idx.vec[0], idx_shift), idx_mask);
            idx.vec[1] = _mm256_and_si256(_mm256_sllv_epi32(idx.vec[1], idx_shift), idx_mask);
            idx.vec[0] = _mm256_or_si256(idx.vec[0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(idx_l)));
            idx.vec[1] = _mm256_or_si256(idx.vec[1], _mm256_cvtepi16_epi32(_mm256_extractf128_si256(idx_l, 1)));
            const __m256i q2_1 = _mm256_set_epi32(iq3s_grid[idx.index[7]], iq3s_grid[idx.index[6]], iq3s_grid[idx.index[5]],
                                                  iq3s_grid[idx.index[4]], iq3s_grid[idx.index[3]], iq3s_grid[idx.index[2]],
                                                  iq3s_grid[idx.index[1]], iq3s_grid[idx.index[0]]);
            const __m256i q2_2 = _mm256_set_epi32(iq3s_grid[idx.index[15]], iq3s_grid[idx.index[14]], iq3s_grid[idx.index[13]],
                                                  iq3s_grid[idx.index[12]], iq3s_grid[idx.index[11]], iq3s_grid[idx.index[10]],
                                                  iq3s_grid[idx.index[9]], iq3s_grid[idx.index[8]]);
            const __m256i s2_1 = sign_mask16(signs, mask1, mask2);
            const __m256i s2_2 = sign_mask16(signs + 2, mask1, mask2);
            signs += 4;
            const uint16_t ls1 = x[i].scales[ib32 / 2] & 0xf;
            const uint16_t ls2 = x[i].scales[ib32 / 2] >> 4;
            const __m256i sc1 = _mm256_set1_epi16(2 * ls1 + 1), sc2 = _mm256_set1_epi16(2 * ls2 + 1);
            for (int t = 0; t < NT; ++t) {
                const int8_t * q8 = y[t][i].qs + ib32 * 32;
                const __m256i a1 = apply_sign(_mm256_loadu_si256((const __m256i *) q8), s2_1);
                const __m256i a2 = apply_sign(_mm256_loadu_si256((const __m256i *) (q8 + 32)), s2_2);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_1, a1), sc1);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_2, a2), sc2);
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p1, p2));
            }
        }
        for (int t = 0; t < NT; ++t)
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
    }
    for (int t = 0; t < NT; ++t) s[t] = hsum8(acc[t]);
}

// ---------------------------------------------------------------------------------------------- IQ2_S
template <int NT>
void iq2_s_rows(const block_iq2_s * x, int nb, const block_q8_K * const * y, float * s) {
    const __m256i mask1 = _mm256_loadu_si256((const __m256i *) k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i *) k_mask2);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16(x[i].d);
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint16_t * signs = (const uint16_t *) (x[i].qs + QK_K / 8);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q2_1 = _mm256_set_epi64x(iq2s_grid[qs[3] | ((qh[ib32 + 0] << 2) & 0x300)],
                                                   iq2s_grid[qs[2] | ((qh[ib32 + 0] << 4) & 0x300)],
                                                   iq2s_grid[qs[1] | ((qh[ib32 + 0] << 6) & 0x300)],
                                                   iq2s_grid[qs[0] | ((qh[ib32 + 0] << 8) & 0x300)]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2s_grid[qs[7] | ((qh[ib32 + 1] << 2) & 0x300)],
                                                   iq2s_grid[qs[6] | ((qh[ib32 + 1] << 4) & 0x300)],
                                                   iq2s_grid[qs[5] | ((qh[ib32 + 1] << 6) & 0x300)],
                                                   iq2s_grid[qs[4] | ((qh[ib32 + 1] << 8) & 0x300)]);
            qs += 8;
            const __m256i s2_1 = sign_mask16(signs, mask1, mask2);
            const __m256i s2_2 = sign_mask16(signs + 2, mask1, mask2);
            signs += 4;
            // per-16 scales: 2*(scale nibble)+1 (the 0.25 * (0.5 + s) of the reference, scaled by 8)
            const int s0 = x[i].scales[ib32] & 0xf, s1 = x[i].scales[ib32] >> 4;
            const int s2 = x[i].scales[ib32 + 1] & 0xf, s3 = x[i].scales[ib32 + 1] >> 4;
            const __m256i sc1 = _mm256_setr_epi16(2 * s0 + 1, 2 * s0 + 1, 2 * s0 + 1, 2 * s0 + 1, 2 * s0 + 1, 2 * s0 + 1, 2 * s0 + 1, 2 * s0 + 1,
                                                  2 * s1 + 1, 2 * s1 + 1, 2 * s1 + 1, 2 * s1 + 1, 2 * s1 + 1, 2 * s1 + 1, 2 * s1 + 1, 2 * s1 + 1);
            const __m256i sc2 = _mm256_setr_epi16(2 * s2 + 1, 2 * s2 + 1, 2 * s2 + 1, 2 * s2 + 1, 2 * s2 + 1, 2 * s2 + 1, 2 * s2 + 1, 2 * s2 + 1,
                                                  2 * s3 + 1, 2 * s3 + 1, 2 * s3 + 1, 2 * s3 + 1, 2 * s3 + 1, 2 * s3 + 1, 2 * s3 + 1, 2 * s3 + 1);
            for (int t = 0; t < NT; ++t) {
                const int8_t * q8 = y[t][i].qs + ib32 * 32;
                const __m256i a1 = apply_sign(_mm256_loadu_si256((const __m256i *) q8), s2_1);
                const __m256i a2 = apply_sign(_mm256_loadu_si256((const __m256i *) (q8 + 32)), s2_2);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_1, a1), sc1);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_2, a2), sc2);
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p1, p2));
            }
        }
        for (int t = 0; t < NT; ++t)
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
    }
    for (int t = 0; t < NT; ++t) s[t] = 0.125f * hsum8(acc[t]);
}

// ---------------------------------------------------------------------------------------------- IQ2_XXS
// Mirrors ggml_vec_dot_iq2_xxs_q8_K (AVX2): grid from iq2xxs_grid, signs from keven_signs applied to the
// activations, one 4-bit scale (2*ls+1) per 32-block; the per-32 weight decode is hoisted out of the token loop.
template <int NT>
void iq2_xxs_rows(const block_iq2_xxs * x, int nb, const block_q8_K * const * y, float * s) {
    const uint64_t * signs64 = (const uint64_t *) keven_signs.v;
    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *) aux32;
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16(x[i].d);
        const uint16_t * q2 = x[i].qs;
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            memcpy(aux32, q2, 4 * sizeof(uint32_t));
            q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]],
                                                   iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]],
                                                   iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
            const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                                   signs64[(aux32[1] >> 7) & 127], signs64[(aux32[1] >> 0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[3] >> 21) & 127], signs64[(aux32[3] >> 14) & 127],
                                                   signs64[(aux32[3] >> 7) & 127], signs64[(aux32[3] >> 0) & 127]);
            const __m256i sc1 = _mm256_set1_epi16(2 * (aux32[1] >> 28) + 1);
            const __m256i sc2 = _mm256_set1_epi16(2 * (aux32[3] >> 28) + 1);
            for (int t = 0; t < NT; ++t) {
                const int8_t * q8 = y[t][i].qs + ib32 * 32;
                const __m256i a1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) q8), s2_1);
                const __m256i a2 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (q8 + 32)), s2_2);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_1, a1), sc1);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_2, a2), sc2);
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p1, p2));
            }
        }
        for (int t = 0; t < NT; ++t)
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
    }
    for (int t = 0; t < NT; ++t) s[t] = 0.125f * hsum8(acc[t]);
}

// The same rows through one table: the grid entry with its signs already applied, for every (grid index, sign index)
// pair at g << 7 | i (256 KB, built on first use), so a 32-value chunk costs 4 table loads instead of 8 and no sign
// pass per token: with q8 + 128 as the unsigned operand of vpmaddubsw, the product is (q8 + 128) . signed_grid, and
// 128 . signed_grid (the chunk's pair sums, s1 / s2) is taken off - the same integers as ggml's |grid| . signed q8, so
// the same bits. After Project Maya's ds4_iq_cpu.cpp (MIT). Measured slower on an EPYC 7402 (Zen 2, 512 KB L2):
// 0.44 vs 0.34 ms per expert at one token (bench_ds_cpu, layer 3), the table and the weight stream sharing L2, so it
// is off unless BNK_CPU_XXS_CT=1 (a CPU with a bigger L2 may differ).
struct SignedGrid {
    alignas(64) uint64_t v[256 * 128];
    SignedGrid() {
        for (int g = 0; g < 256; ++g)
            for (int i = 0; i < 128; ++i) {
                const int8_t * sg = keven_signs.v[i];
                uint64_t w = 0;
                for (int j = 0; j < 8; ++j) {
                    const int gb = (int) ((iq2xxs_grid[g] >> (8 * j)) & 255u);
                    w |= (uint64_t) (uint8_t) (int8_t) (sg[j] < 0 ? -gb : gb) << (8 * j);
                }
                v[(size_t) g << 7 | (size_t) i] = w;
            }
    }
};
const SignedGrid & signed_grid() {
    static const SignedGrid t;
    return t;
}
inline __m256i bq(const void * p) { return _mm256_castpd_si256(_mm256_broadcast_sd((const double *) p)); }
inline __m256i tab4(const uint64_t * t, unsigned a, unsigned b, unsigned c, unsigned d) {   // qwords t[a] t[b] t[c] t[d]
    return _mm256_blend_epi32(_mm256_blend_epi32(bq(t + a), bq(t + b), 0x0C), _mm256_blend_epi32(bq(t + c), bq(t + d), 0xC0), 0xF0);
}
template <int NT>
void iq2_xxs_rows_ct(const block_iq2_xxs * x, int nb, const block_q8_K * const * y, float * s) {
    const uint64_t * ct = signed_grid().v;
    const __m256i k80 = _mm256_set1_epi8((char) 0x80);
    uint32_t aux32[4];
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16(x[i].d);
        const uint16_t * q2 = x[i].qs;
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            memcpy(aux32, q2, 4 * sizeof(uint32_t));
            q2 += 8;
            const uint32_t a0 = aux32[0], a1 = aux32[1], b0 = aux32[2], b1 = aux32[3];
            const __m256i g1 = tab4(ct, (a0 & 255u) << 7 | (a1 & 127u), ((a0 >> 8) & 255u) << 7 | ((a1 >> 7) & 127u),
                                    ((a0 >> 16) & 255u) << 7 | ((a1 >> 14) & 127u), (a0 >> 24) << 7 | ((a1 >> 21) & 127u));
            const __m256i g2 = tab4(ct, (b0 & 255u) << 7 | (b1 & 127u), ((b0 >> 8) & 255u) << 7 | ((b1 >> 7) & 127u),
                                    ((b0 >> 16) & 255u) << 7 | ((b1 >> 14) & 127u), (b0 >> 24) << 7 | ((b1 >> 21) & 127u));
            const __m256i s1 = _mm256_maddubs_epi16(k80, g1), s2 = _mm256_maddubs_epi16(k80, g2);
            const __m256i sc1 = _mm256_set1_epi16((short) (2 * (a1 >> 28) + 1)), sc2 = _mm256_set1_epi16((short) (2 * (b1 >> 28) + 1));
            for (int t = 0; t < NT; ++t) {
                const int8_t * q8 = y[t][i].qs + ib32 * 32;
                const __m256i u1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) q8), k80);
                const __m256i u2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) (q8 + 32)), k80);
                const __m256i d1 = _mm256_sub_epi16(_mm256_maddubs_epi16(u1, g1), s1);
                const __m256i d2 = _mm256_sub_epi16(_mm256_maddubs_epi16(u2, g2), s2);
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, sc1), _mm256_madd_epi16(d2, sc2)));
            }
        }
        for (int t = 0; t < NT; ++t)
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
    }
    for (int t = 0; t < NT; ++t) s[t] = 0.125f * hsum8(acc[t]);
}
bool xxs_ct_on() {
    static const bool on = getenv("BNK_CPU_XXS_CT") && atoi(getenv("BNK_CPU_XXS_CT")) != 0;
    return on;
}

// ---------------------------------------------------------------------------------------------- IQ2_XS
// Mirrors dequantize/vec_dot of iq2_xs: 9-bit grid index and 7-bit sign index packed per uint16, two 4-bit
// per-16 scales per 32-block. Processed one 32-block at a time (grid+signs hoisted out of the token loop).
template <int NT>
void iq2_xs_rows(const block_iq2_xs * x, int nb, const block_q8_K * const * y, float * s) {
    const uint64_t * signs64 = (const uint64_t *) keven_signs.v;
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float dw = fp16(x[i].d);
        const uint16_t * q2 = x[i].qs;
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const __m256i q2v = _mm256_set_epi64x(iq2xs_grid[q2[3] & 511], iq2xs_grid[q2[2] & 511],
                                                  iq2xs_grid[q2[1] & 511], iq2xs_grid[q2[0] & 511]);
            const __m256i s2 = _mm256_set_epi64x(signs64[q2[3] >> 9], signs64[q2[2] >> 9],
                                                 signs64[q2[1] >> 9], signs64[q2[0] >> 9]);
            q2 += 4;
            const int slo = x[i].scales[ib32] & 0xf, shi = x[i].scales[ib32] >> 4;
            const __m256i sc = _mm256_setr_epi16(2 * slo + 1, 2 * slo + 1, 2 * slo + 1, 2 * slo + 1,
                                                 2 * slo + 1, 2 * slo + 1, 2 * slo + 1, 2 * slo + 1,
                                                 2 * shi + 1, 2 * shi + 1, 2 * shi + 1, 2 * shi + 1,
                                                 2 * shi + 1, 2 * shi + 1, 2 * shi + 1, 2 * shi + 1);
            for (int t = 0; t < NT; ++t) {
                const int8_t * q8 = y[t][i].qs + ib32 * 32;
                const __m256i a = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) q8), s2);
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(q2v, a), sc);
                sumi[t] = _mm256_add_epi32(sumi[t], p);
            }
        }
        for (int t = 0; t < NT; ++t)
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
    }
    for (int t = 0; t < NT; ++t) s[t] = 0.125f * hsum8(acc[t]);
}

// ---------------------------------------------------------------------------------------------- IQ4_XS
template <int NT>
void iq4_xs_rows(const block_iq4_xs * x, int nb, const block_q8_K * const * y, float * s) {
    const __m128i values128 = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        uint16_t sh = x[ibl].scales_h;
        const float dw = fp16(x[ibl].d);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const __m128i b1 = _mm_loadu_si128((const __m128i *) qs);
            const __m128i b2 = _mm_loadu_si128((const __m128i *) (qs + 16));
            qs += 32;
            const __m256i w1 = _mm256_set_m128i(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(b1, 4), m4b)),
                                                _mm_shuffle_epi8(values128, _mm_and_si128(b1, m4b)));
            const __m256i w2 = _mm256_set_m128i(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(b2, 4), m4b)),
                                                _mm_shuffle_epi8(values128, _mm_and_si128(b2, m4b)));
            const __m256i aw1 = _mm256_sign_epi8(w1, w1), aw2 = _mm256_sign_epi8(w2, w2);
            const int16_t ls1 = ((x[ibl].scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32;
            const int16_t ls2 = ((x[ibl].scales_l[ib / 2] >> 4) | ((sh << 2) & 0x30)) - 32;
            sh >>= 4;
            const __m256i sc1 = _mm256_set1_epi16(ls1), sc2 = _mm256_set1_epi16(ls2);
            for (int t = 0; t < NT; ++t) {
                const int8_t * q8 = y[t][ibl].qs + ib * 32;
                const __m256i a1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) q8), w1);
                const __m256i a2 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (q8 + 32)), w2);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, a1), sc1);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw2, a2), sc2);
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p1, p2));
            }
        }
        for (int t = 0; t < NT; ++t)
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][ibl].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
    }
    for (int t = 0; t < NT; ++t) s[t] = hsum8(acc[t]);
}

// ---------------------------------------------------------------------------------------------- Q5_K x Q8_K
// Same integer and float operations as ggml_vec_dot_q5_K_q8_K (AVX2), per token, so results are bit-identical.
template <int NT>
void q5_k_rows(const block_q5_K * x, int nb, const block_q8_K * const * y, float * s) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.f; }
    uint32_t utmp[4];
    for (int i = 0; i < nb; ++i) {
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0f) | (((utmp[1] >> 6) & 0x03030303) << 4);
        const uint32_t uaux = utmp[1] & 0x3f3f3f3f;
        utmp[1] = (utmp[2] & 0x0f0f0f0f) | (((utmp[0] >> 6) & 0x03030303) << 4);
        utmp[2] = uaux;
        utmp[0] &= 0x3f3f3f3f;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const uint8_t * sc8 = (const uint8_t *) utmp;  // the 8 sub-block scales
        // decode the 256 weights (8 x 32 unsigned 5-bit values) once
        const __m256i hbits = _mm256_loadu_si256((const __m256i *) x[i].qh);
        __m256i q5[8];
        for (int j = 0; j < 4; ++j) {
            const __m256i q5bits = _mm256_loadu_si256((const __m256i *) (x[i].qs + 32 * j));
            const __m256i h0 = _mm256_and_si256(hbits, _mm256_set1_epi8((char) (1 << (2 * j))));
            const __m256i h1 = _mm256_and_si256(hbits, _mm256_set1_epi8((char) (1 << (2 * j + 1))));
            q5[2 * j] = _mm256_add_epi8(_mm256_and_si256(q5bits, m4), _mm256_slli_epi16(_mm256_srli_epi16(h0, 2 * j), 4));
            q5[2 * j + 1] = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4),
                                            _mm256_slli_epi16(_mm256_srli_epi16(h1, 2 * j + 1), 4));
        }
        const float dx = fp16(x[i].data.data.d), mx = fp16(x[i].data.data.dmin);
        for (int t = 0; t < NT; ++t) {
            const block_q8_K & b = y[t][i];
            const float d = b.d * dx;
            const float dmin = -b.d * mx;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *) b.bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[t] += dmin * _mm_extract_epi32(hsum, 0);
            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                const __m256i q8_0 = _mm256_loadu_si256((const __m256i *) (b.qs + 64 * j));
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) (b.qs + 64 * j + 32));
                const __m256i p0 = _mm256_madd_epi16(_mm256_set1_epi16(sc8[2 * j]), _mm256_maddubs_epi16(q5[2 * j], q8_0));
                const __m256i p1 = _mm256_madd_epi16(_mm256_set1_epi16(sc8[2 * j + 1]), _mm256_maddubs_epi16(q5[2 * j + 1], q8_1));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p1));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) s[t] = hsum8(acc[t]) + summs[t];
}

// ---------------------------------------------------------------------------------------------- IQ4_NL x Q8_0
template <int NT>
void iq4_nl_rows(const block_iq4_nl * x, int nb, const block_q8_0 * const * y, float * s) {
    // two accumulators by block parity, as ggml's kernel, so the result is bit-identical to vec_dot (nb is even)
    const __m128i values128 = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[2][NT];
    for (int t = 0; t < NT; ++t) acc[0][t] = acc[1][t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m128i b = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m256i w = _mm256_set_m128i(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(b, 4), m4b)),
                                           _mm_shuffle_epi8(values128, _mm_and_si128(b, m4b)));
        const __m256i aw = _mm256_sign_epi8(w, w);
        const float dw = fp16(x[ib].d);
        for (int t = 0; t < NT; ++t) {
            const __m256i a = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) y[t][ib].qs), w);
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, a), ones);
            acc[ib & 1][t] = _mm256_fmadd_ps(_mm256_set1_ps(fp16(y[t][ib].d) * dw), _mm256_cvtepi32_ps(p), acc[ib & 1][t]);
        }
    }
    for (int t = 0; t < NT; ++t) s[t] = hsum8(_mm256_add_ps(acc[0][t], acc[1][t]));
}

// ---------------------------------------------------------------------------------------------- MXFP4 x Q8_0
// A 32-weight block holds one E8M0 scale and 16 nibble bytes (low nibbles = elements 0..15, high nibbles = 16..31)
// and pairs 1:1 with Q8_0. Uses ggml's doubled-e2m1 table (kvalues_fp4) and halved E8M0 scale table; two parity
// accumulators match ggml_vec_dot_mxfp4_q8_0 bit-for-bit while hoisting weight decode across NT tokens.
static const float * e8m0_half_table() {
    struct Tab {
        float v[256];
        Tab() {
            for (int i = 0; i < 256; ++i) v[i] = GGML_E8M0_TO_FP32_HALF((uint8_t) i);
        }
    };
    static const Tab t;
    return t.v;
}

// Convert 8 uint8_t E8M0 bytes -> 8 FP32 halved scales (bit-identical to GGML_E8M0_TO_FP32_HALF).
static inline __m256 e8m0_half_8(const uint8_t * p) {
    const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) p));
    const __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i denorm = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    const __m256i lt2 = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(norm, denorm, lt2));
}

// Convert 4 uint8_t E8M0 bytes -> 4 FP32 halved scales (bit-identical to GGML_E8M0_TO_FP32_HALF).
static inline __m128 e8m0_half_4(const uint8_t * p) {
    uint32_t v;
    memcpy(&v, p, 4);
    const __m128i e = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) v));
    const __m128i norm = _mm_slli_epi32(_mm_sub_epi32(e, _mm_set1_epi32(1)), 23);
    const __m128i denorm = _mm_sllv_epi32(_mm_set1_epi32(0x00200000), e);
    const __m128i lt2 = _mm_cmpgt_epi32(_mm_set1_epi32(2), e);
    return _mm_castsi128_ps(_mm_blendv_epi8(norm, denorm, lt2));
}

static inline float hsum4(__m128 x) {
    const __m128 shuf = _mm_movehdup_ps(x);
    const __m128 sums = _mm_add_ps(x, shuf);
    return _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
}

template <int NT>
void mxfp4_rows(const block_mxfp4 * __restrict x, int nb, const block_q8_0 * const * __restrict y, float * __restrict s) {
    const float * eh = e8m0_half_table();
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4));
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const block_q8_0 * yt[NT];
    __m128 acc[NT];
    for (int t = 0; t < NT; ++t) {
        yt[t] = y[t];
        acc[t] = _mm_setzero_ps();
    }
    int ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        __m256i s01[NT], p2[NT];
        {
            const __m128i q = _mm_loadu_si128((const __m128i *) x[ib + 0].qs);
            const __m256i w = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4b256));
            const __m256i aw = _mm256_abs_epi8(w);
#pragma GCC unroll 4
            for (int t = 0; t < NT; ++t)
                s01[t] = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) yt[t][ib + 0].qs), w)), ones);
        }
        {
            const __m128i q = _mm_loadu_si128((const __m128i *) x[ib + 1].qs);
            const __m256i w = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4b256));
            const __m256i aw = _mm256_abs_epi8(w);
#pragma GCC unroll 4
            for (int t = 0; t < NT; ++t) {
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) yt[t][ib + 1].qs), w)), ones);
                s01[t] = _mm256_add_epi32(_mm256_unpacklo_epi32(s01[t], p1), _mm256_unpackhi_epi32(s01[t], p1));
            }
        }
        {
            const __m128i q = _mm_loadu_si128((const __m128i *) x[ib + 2].qs);
            const __m256i w = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4b256));
            const __m256i aw = _mm256_abs_epi8(w);
#pragma GCC unroll 4
            for (int t = 0; t < NT; ++t)
                p2[t] = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) yt[t][ib + 2].qs), w)), ones);
        }
        {
            const __m128i q = _mm_loadu_si128((const __m128i *) x[ib + 3].qs);
            const __m256i w = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4b256));
            const __m256i aw = _mm256_abs_epi8(w);
            const __m128 dw = _mm_set_ps(eh[x[ib + 3].e], eh[x[ib + 2].e], eh[x[ib + 1].e], eh[x[ib + 0].e]);
#pragma GCC unroll 4
            for (int t = 0; t < NT; ++t) {
                const block_q8_0 * yb = yt[t] + ib;
                const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) yb[3].qs), w)), ones);
                const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2[t], p3), _mm256_unpackhi_epi32(p2[t], p3));
                const __m256i h = _mm256_add_epi32(_mm256_unpacklo_epi64(s01[t], s23), _mm256_unpackhi_epi64(s01[t], s23));
                const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
                const __m128 dy = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0, yb[3].d, yb[2].d, yb[1].d, yb[0].d));
                acc[t] = _mm_fmadd_ps(_mm_mul_ps(dw, dy), _mm_cvtepi32_ps(sum4), acc[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        const __m128 shuf = _mm_movehdup_ps(acc[t]);
        const __m128 sums = _mm_add_ps(acc[t], shuf);
        s[t] = _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
    }
    for (; ib < nb; ++ib) {
        const __m128i q = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m256i w = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4b256));
        const __m256i aw = _mm256_abs_epi8(w);
        const float dw = eh[x[ib].e];
        for (int t = 0; t < NT; ++t) {
            const block_q8_0 & yb = yt[t][ib];
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) yb.qs), w)), ones);
            s[t] += (dw * fp16(yb.d)) * hsum8(_mm256_cvtepi32_ps(p));
        }
    }
}

// ---------------------------------------------------------------------------------------------- NVFP4 x Q8_0
// A 64-weight block holds four 16-weight sub-blocks (UE4M3 scale each; byte i of a sub-block's 8 code bytes is
// element i in the low nibble, i + 8 in the high one) and pairs with two Q8_0 blocks. The codes go through the
// doubled-e2m1 table (kvalues_fp4) and the halved scales (ggml's convention), so the products are the weights'.
static const float * ue4m3h_table() {
    struct Tab {
        float v[128];
        Tab() {
            for (int i = 0; i < 128; ++i) v[i] = ggml_ue4m3_to_fp32((uint8_t) i);
        }
    };
    static const Tab t;
    return t.v;
}

template <int NT>
void nvfp4_rows(const block_nvfp4 * x, int nb, const block_q8_0 * const * y, float * s) {
    const float * uh = ue4m3h_table();
    const __m128i lut = _mm_loadu_si128((const __m128i *) kvalues_fp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
#pragma GCC unroll 2
        for (int h = 0; h < 2; ++h) {   // the block's two 32-weight halves = y blocks 2 ib + h
            const __m128i q = _mm_loadu_si128((const __m128i *) (x[ib].qs + 16 * h));
            const __m128i vlo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m4b));                      // A0-7 | B0-7
            const __m128i vhi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m4b));  // A8-15 | B8-15
            const __m256i w = _mm256_set_m128i(_mm_unpackhi_epi64(vlo, vhi), _mm_unpacklo_epi64(vlo, vhi));
            const __m256i aw = _mm256_sign_epi8(w, w);
            const float dA = uh[x[ib].d[2 * h] & 0x7f], dB = uh[x[ib].d[2 * h + 1] & 0x7f];
            for (int t = 0; t < NT; ++t) {
                const block_q8_0 & yb = y[t][2 * ib + h];
                const __m256i a = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) yb.qs), w);
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, a), ones);   // 0-3: A, 4-7: B
                const float yd = fp16(yb.d);
                const __m256 sc = _mm256_set_m128(_mm_set1_ps(dB * yd), _mm_set1_ps(dA * yd));
                acc[t] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(p), acc[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) s[t] = hsum8(acc[t]);
}

// ---------------------------------------------------------------------------------------------- Q8_0 x Q8_0
// ggml's AVX2 kernel with the weight block's load and |w| hoisted out of the token loop: one accumulator, d = dw * dy,
// fmadd per block, then the same horizontal sum, so each token's result is bit-identical to vec_dot.
template <int NT>
void q8_0_rows(const block_q8_0 * x, int nb, const block_q8_0 * const * y, float * s) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m256i w = _mm256_loadu_si256((const __m256i *) x[ib].qs);
        const __m256i aw = _mm256_sign_epi8(w, w);
        const float dw = fp16(x[ib].d);
        for (int t = 0; t < NT; ++t) {
            const __m256i a = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) y[t][ib].qs), w);
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, a), ones);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * fp16(y[t][ib].d)), _mm256_cvtepi32_ps(p), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) s[t] = hsum8(acc[t]);
}

// ---------------------------------------------------------------------------------------------- Separated Q8_0 (R-layout)
// Structure-of-arrays Q8_0: weight row holds contiguous int8_t qs[n] followed immediately by contiguous fp16 scales
// wd[n/32] at off_d; activations hold contiguous int8_t aq[n] and pre-converted fp32 scales ad[n/32].
// Two-pass strictly monotonic linear sweep:
//   Pass 1 reads wq[0..n) strictly forward (0, 32, 64, ...) with zero jumps, keeping Zen 2's L1/L2 stream
//          prefetcher locked onto one linear stream while accumulating 4-block int32 sums into L1-hot bsum[].
//   Pass 2 immediately continues linearly through wd[0..nb) right where wq ended, unpacking 8 fp16 scales at once
//          via F16C (_mm256_cvtph_ps) and accumulating 8 blocks per 256-bit FMA (8x fewer FP converts & FMAs).
template <int NT>
void sep_q8_0_rows(const int8_t * wq, const uint16_t * wd, int nb,
                   const int8_t * const * aq, const float * const * ad, float * out) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    constexpr int kChunk = 256;
    alignas(32) int32_t bsum[NT][kChunk];

    for (int c0 = 0; c0 < nb; c0 += kChunk) {
        const int cn = std::min(kChunk, nb - c0);
        // Pass 1: strictly sequential linear sweep over wq[c0..c0+cn)
        int j = 0;
        for (; j + 3 < cn; j += 4) {
            const int b0 = c0 + j;
            __m256i s01[NT] = {}, p2[NT] = {};
            {
                const __m256i w = _mm256_loadu_si256((const __m256i *) (wq + (b0 + 0) * 32));
                const __m256i aw = _mm256_abs_epi8(w);
                for (int t = 0; t < NT; ++t)
                    s01[t] = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (aq[t] + (b0 + 0) * 32)), w)), ones);
            }
            {
                const __m256i w = _mm256_loadu_si256((const __m256i *) (wq + (b0 + 1) * 32));
                const __m256i aw = _mm256_abs_epi8(w);
                for (int t = 0; t < NT; ++t) {
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (aq[t] + (b0 + 1) * 32)), w)), ones);
                    s01[t] = _mm256_add_epi32(_mm256_unpacklo_epi32(s01[t], p1), _mm256_unpackhi_epi32(s01[t], p1));
                }
            }
            {
                const __m256i w = _mm256_loadu_si256((const __m256i *) (wq + (b0 + 2) * 32));
                const __m256i aw = _mm256_abs_epi8(w);
                for (int t = 0; t < NT; ++t)
                    p2[t] = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (aq[t] + (b0 + 2) * 32)), w)), ones);
            }
            {
                const __m256i w = _mm256_loadu_si256((const __m256i *) (wq + (b0 + 3) * 32));
                const __m256i aw = _mm256_abs_epi8(w);
                for (int t = 0; t < NT; ++t) {
                    const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (aq[t] + (b0 + 3) * 32)), w)), ones);
                    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2[t], p3), _mm256_unpackhi_epi32(p2[t], p3));
                    const __m256i s0123 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01[t], s23), _mm256_unpackhi_epi64(s01[t], s23));
                    const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
                    _mm_store_si128((__m128i *) (bsum[t] + j), sum4);
                }
            }
        }
        for (; j < cn; ++j) {
            const int b = c0 + j;
            const __m256i w = _mm256_loadu_si256((const __m256i *) (wq + b * 32));
            const __m256i aw = _mm256_abs_epi8(w);
            for (int t = 0; t < NT; ++t) {
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (aq[t] + b * 32)), w)), ones);
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
                bsum[t][j] = _mm_cvtsi128_si32(s);
            }
        }
        // Pass 2: strictly sequential linear sweep over wd[c0..c0+cn) (immediately contiguous after wq!)
        int k = 0;
        for (; k + 7 < cn; k += 8) {
            const __m256 dw8 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (wd + c0 + k)));
            for (int t = 0; t < NT; ++t) {
                const __m256i s8 = _mm256_load_si256((const __m256i *) (bsum[t] + k));
                acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw8, _mm256_loadu_ps(ad[t] + c0 + k)), _mm256_cvtepi32_ps(s8), acc[t]);
            }
        }
        if (k + 3 < cn) {
            const __m128 dw4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) (wd + c0 + k)));
            for (int t = 0; t < NT; ++t) {
                const __m128i s4 = _mm_load_si128((const __m128i *) (bsum[t] + k));
                const __m128 f4 = _mm_mul_ps(_mm_mul_ps(dw4, _mm_loadu_ps(ad[t] + c0 + k)), _mm_cvtepi32_ps(s4));
                acc[t] = _mm256_add_ps(acc[t], _mm256_zextps128_ps256(f4));
            }
            k += 4;
        }
        for (; k < cn; ++k) {
            const float dw = fp16(wd[c0 + k]);
            for (int t = 0; t < NT; ++t) {
                const __m128 f1 = _mm_set_ss(dw * ad[t][c0 + k] * (float) bsum[t][k]);
                acc[t] = _mm256_add_ps(acc[t], _mm256_zextps128_ps256(f1));
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(acc[t]);
}

// ---------------------------------------------------------------------------------------------- Separated MXFP4 (R-layout)
// Structure-of-arrays MXFP4: weight row holds contiguous 16-byte nibble blocks wq[nb * 16] (4 blocks = 1 cache line,
// zero 17-byte unaligned stride) followed by contiguous uint8_t E8M0 scales we[nb] at off_e; activations use
// separated Q8_0 (contiguous int8_t aq[n] + pre-converted fp32 ad[nb]).
// Two-pass linear sweep: Pass 1 sweeps wq strictly forward into L1-hot bsum[NT][kChunk] with unpacklo/hi+add
// (no slow vphaddd); Pass 2 converts 8 E8M0 bytes -> 8 FP32 scales in SIMD (zero scalar LUT) + 8-wide FMA.
template <int NT>
void sep_mxfp4_rows(const uint8_t * __restrict wq, const uint8_t * __restrict we, int nb,
                    const int8_t * const * __restrict aq, const float * const * __restrict ad, float * __restrict out) {
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4));
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t * aqt[NT];
    const float * adt[NT];
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) {
        aqt[t] = aq[t];
        adt[t] = ad[t];
        acc[t] = _mm256_setzero_ps();
    }
    constexpr int kChunk = 256;
    alignas(32) int32_t bsum[NT][kChunk];

    for (int c0 = 0; c0 < nb; c0 += kChunk) {
        const int cn = std::min(kChunk, nb - c0);
        // Pass 1: strictly sequential linear sweep over wq[c0*16 .. (c0+cn)*16)
        int j = 0;
        for (; j + 3 < cn; j += 4) {
            const int b0 = c0 + j;
            __m256i s01[NT] = {}, p2[NT] = {};
            {
                const __m128i q = _mm_loadu_si128((const __m128i *) (wq + (b0 + 0) * 16));
                const __m256i w = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4b256));
                const __m256i aw = _mm256_abs_epi8(w);
#pragma GCC unroll 4
                for (int t = 0; t < NT; ++t)
                    s01[t] = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (aqt[t] + (b0 + 0) * 32)), w)), ones);
            }
            {
                const __m128i q = _mm_loadu_si128((const __m128i *) (wq + (b0 + 1) * 16));
                const __m256i w = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4b256));
                const __m256i aw = _mm256_abs_epi8(w);
#pragma GCC unroll 4
                for (int t = 0; t < NT; ++t) {
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (aqt[t] + (b0 + 1) * 32)), w)), ones);
                    s01[t] = _mm256_add_epi32(_mm256_unpacklo_epi32(s01[t], p1), _mm256_unpackhi_epi32(s01[t], p1));
                }
            }
            {
                const __m128i q = _mm_loadu_si128((const __m128i *) (wq + (b0 + 2) * 16));
                const __m256i w = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4b256));
                const __m256i aw = _mm256_abs_epi8(w);
#pragma GCC unroll 4
                for (int t = 0; t < NT; ++t)
                    p2[t] = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (aqt[t] + (b0 + 2) * 32)), w)), ones);
            }
            {
                const __m128i q = _mm_loadu_si128((const __m128i *) (wq + (b0 + 3) * 16));
                const __m256i w = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4b256));
                const __m256i aw = _mm256_abs_epi8(w);
#pragma GCC unroll 4
                for (int t = 0; t < NT; ++t) {
                    const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (aqt[t] + (b0 + 3) * 32)), w)), ones);
                    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2[t], p3), _mm256_unpackhi_epi32(p2[t], p3));
                    const __m256i s0123 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01[t], s23), _mm256_unpackhi_epi64(s01[t], s23));
                    const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
                    _mm_store_si128((__m128i *) (bsum[t] + j), sum4);
                }
            }
        }
        for (; j < cn; ++j) {
            const int b = c0 + j;
            const __m128i q = _mm_loadu_si128((const __m128i *) (wq + b * 16));
            const __m256i w = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4b256));
            const __m256i aw = _mm256_abs_epi8(w);
            for (int t = 0; t < NT; ++t) {
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (aqt[t] + b * 32)), w)), ones);
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
                bsum[t][j] = _mm_cvtsi128_si32(s);
            }
        }
        // Pass 2: strictly sequential sweep over E8M0 scale bytes we[c0..c0+cn) (8-wide SIMD E8M0 -> FP32 + FMA)
        int k = 0;
        for (; k + 7 < cn; k += 8) {
            const __m256 dw8 = e8m0_half_8(we + c0 + k);
#pragma GCC unroll 4
            for (int t = 0; t < NT; ++t) {
                const __m256i s8 = _mm256_load_si256((const __m256i *) (bsum[t] + k));
                acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw8, _mm256_loadu_ps(adt[t] + c0 + k)), _mm256_cvtepi32_ps(s8), acc[t]);
            }
        }
        const float * eh = e8m0_half_table();
        for (; k < cn; ++k) {
            const float dw = eh[we[c0 + k]];
            for (int t = 0; t < NT; ++t) {
                const __m128 f1 = _mm_set_ss(dw * adt[t][c0 + k] * (float) bsum[t][k]);
                acc[t] = _mm256_add_ps(acc[t], _mm256_zextps128_ps256(f1));
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(acc[t]);
}

// 2-row fused separated MXFP4 kernel: loads each activation vector aq[t] once per TWO output weight rows (r0, r1),
// halving L1 activation load pressure and saturating both Zen 2 AVX2 execution pipes.
template <int NT>
void sep_mxfp4_2rows(const uint8_t * __restrict wq0, const uint8_t * __restrict we0,
                     const uint8_t * __restrict wq1, const uint8_t * __restrict we1, int nb,
                     const int8_t * const * __restrict aq, const float * const * __restrict ad,
                     float * __restrict out0, float * __restrict out1) {
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4));
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t * aqt[NT];
    const float * adt[NT];
    __m256 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) {
        aqt[t] = aq[t];
        adt[t] = ad[t];
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }
    constexpr int kChunk = 160;
    alignas(32) int32_t bsum0[NT][kChunk], bsum1[NT][kChunk];

    for (int c0 = 0; c0 < nb; c0 += kChunk) {
        const int cn = std::min(kChunk, nb - c0);
        int j = 0;
        for (; j + 3 < cn; j += 4) {
            const int b0 = c0 + j;
            __m256i s01_0[NT] = {}, p2_0[NT] = {}, s01_1[NT] = {}, p2_1[NT] = {};
            for (int u = 0; u < 4; ++u) {
                const int b = b0 + u;
                const __m128i q0 = _mm_loadu_si128((const __m128i *) (wq0 + b * 16));
                const __m128i q1 = _mm_loadu_si128((const __m128i *) (wq1 + b * 16));
                const __m256i w0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), m4b256));
                const __m256i w1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), m4b256));
                const __m256i aw0 = _mm256_abs_epi8(w0);
                const __m256i aw1 = _mm256_abs_epi8(w1);
#pragma GCC unroll 4
                for (int t = 0; t < NT; ++t) {
                    const __m256i a = _mm256_loadu_si256((const __m256i *) (aqt[t] + b * 32));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(a, w0)), ones);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(a, w1)), ones);
                    if (u == 0) {
                        s01_0[t] = p0;
                        s01_1[t] = p1;
                    } else if (u == 1) {
                        s01_0[t] = _mm256_add_epi32(_mm256_unpacklo_epi32(s01_0[t], p0), _mm256_unpackhi_epi32(s01_0[t], p0));
                        s01_1[t] = _mm256_add_epi32(_mm256_unpacklo_epi32(s01_1[t], p1), _mm256_unpackhi_epi32(s01_1[t], p1));
                    } else if (u == 2) {
                        p2_0[t] = p0;
                        p2_1[t] = p1;
                    } else {
                        const __m256i s23_0 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2_0[t], p0), _mm256_unpackhi_epi32(p2_0[t], p0));
                        const __m256i s0123_0 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01_0[t], s23_0), _mm256_unpackhi_epi64(s01_0[t], s23_0));
                        _mm_store_si128((__m128i *) (bsum0[t] + j), _mm_add_epi32(_mm256_castsi256_si128(s0123_0), _mm256_extracti128_si256(s0123_0, 1)));
                        const __m256i s23_1 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2_1[t], p1), _mm256_unpackhi_epi32(p2_1[t], p1));
                        const __m256i s0123_1 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01_1[t], s23_1), _mm256_unpackhi_epi64(s01_1[t], s23_1));
                        _mm_store_si128((__m128i *) (bsum1[t] + j), _mm_add_epi32(_mm256_castsi256_si128(s0123_1), _mm256_extracti128_si256(s0123_1, 1)));
                    }
                }
            }
        }
        for (; j < cn; ++j) {
            const int b = c0 + j;
            const __m128i q0 = _mm_loadu_si128((const __m128i *) (wq0 + b * 16));
            const __m128i q1 = _mm_loadu_si128((const __m128i *) (wq1 + b * 16));
            const __m256i w0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), m4b256));
            const __m256i w1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), m4b256));
            const __m256i aw0 = _mm256_abs_epi8(w0);
            const __m256i aw1 = _mm256_abs_epi8(w1);
            for (int t = 0; t < NT; ++t) {
                const __m256i a = _mm256_loadu_si256((const __m256i *) (aqt[t] + b * 32));
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(a, w0)), ones);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(a, w1)), ones);
                __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
                s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, 0x4E));
                s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, 0xB1));
                bsum0[t][j] = _mm_cvtsi128_si32(s0);
                __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
                s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0x4E));
                s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0xB1));
                bsum1[t][j] = _mm_cvtsi128_si32(s1);
            }
        }
        int k = 0;
        for (; k + 7 < cn; k += 8) {
            const __m256 dw0 = e8m0_half_8(we0 + c0 + k);
            const __m256 dw1 = e8m0_half_8(we1 + c0 + k);
#pragma GCC unroll 4
            for (int t = 0; t < NT; ++t) {
                const __m256 da = _mm256_loadu_ps(adt[t] + c0 + k);
                acc0[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw0, da), _mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *) (bsum0[t] + k))), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw1, da), _mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *) (bsum1[t] + k))), acc1[t]);
            }
        }
        const float * eh = e8m0_half_table();
        for (; k < cn; ++k) {
            const float dw0 = eh[we0[c0 + k]], dw1 = eh[we1[c0 + k]];
            for (int t = 0; t < NT; ++t) {
                const float da = adt[t][c0 + k];
                acc0[t] = _mm256_add_ps(acc0[t], _mm256_zextps128_ps256(_mm_set_ss(dw0 * da * (float) bsum0[t][k])));
                acc1[t] = _mm256_add_ps(acc1[t], _mm256_zextps128_ps256(_mm_set_ss(dw1 * da * (float) bsum1[t][k])));
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        out0[t] = hsum8(acc0[t]);
        out1[t] = hsum8(acc1[t]);
    }
}

// Zero-sign-op Bias-12 Separated MXFP4: w_u8 = w + 12 in [0..24], so dot(w, a) = dot(w_u8, a) - 12*sum(a).
// Eliminates both _mm256_abs_epi8(w) and _mm256_sign_epi8(a, w) bit-identically (max pair sum 24*127*2 = 6096 << 32767).
static const uint8_t kbias12_fp4[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};

template <int NT>
void sep_mxfp4_rows_b12(const uint8_t * __restrict wq, const uint8_t * __restrict we, int nb,
                        const int8_t * const * __restrict aq, const float * const * __restrict ad,
                        const int32_t * const * __restrict as12, float * __restrict out) {
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kbias12_fp4));
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t * aqt[NT];
    const float * adt[NT];
    const int32_t * ast[NT];
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) {
        aqt[t] = aq[t];
        adt[t] = ad[t];
        ast[t] = as12[t];
        acc[t] = _mm256_setzero_ps();
    }
    constexpr int kChunk = 160;
    alignas(32) int32_t bsum[NT][kChunk];

    for (int c0 = 0; c0 < nb; c0 += kChunk) {
        const int cn = std::min(kChunk, nb - c0);
        int j = 0;
        for (; j + 3 < cn; j += 4) {
            const int b0 = c0 + j;
            __m256i s01[NT] = {}, p2[NT] = {};
            for (int u = 0; u < 4; ++u) {
                const int b = b0 + u;
                const __m128i q = _mm_loadu_si128((const __m128i *) (wq + b * 16));
                const __m256i wu = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4b256));
#pragma GCC unroll 6
                for (int t = 0; t < NT; ++t) {
                    const __m256i a = _mm256_loadu_si256((const __m256i *) (aqt[t] + b * 32));
                    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, a), ones);
                    if (u == 0) s01[t] = p;
                    else if (u == 1) s01[t] = _mm256_add_epi32(_mm256_unpacklo_epi32(s01[t], p), _mm256_unpackhi_epi32(s01[t], p));
                    else if (u == 2) p2[t] = p;
                    else {
                        const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2[t], p), _mm256_unpackhi_epi32(p2[t], p));
                        const __m256i s0123 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01[t], s23), _mm256_unpackhi_epi64(s01[t], s23));
                        _mm_store_si128((__m128i *) (bsum[t] + j), _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1)));
                    }
                }
            }
        }
        for (; j < cn; ++j) {
            const int b = c0 + j;
            const __m128i q = _mm_loadu_si128((const __m128i *) (wq + b * 16));
            const __m256i wu = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4b256));
            for (int t = 0; t < NT; ++t) {
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *) (aqt[t] + b * 32))), ones);
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
                bsum[t][j] = _mm_cvtsi128_si32(s);
            }
        }
        int k = 0;
        for (; k + 7 < cn; k += 8) {
            const __m256 dw8 = e8m0_half_8(we + c0 + k);
#pragma GCC unroll 6
            for (int t = 0; t < NT; ++t) {
                const __m256i s8 = _mm256_sub_epi32(_mm256_load_si256((const __m256i *) (bsum[t] + k)),
                                                    _mm256_loadu_si256((const __m256i *) (ast[t] + c0 + k)));
                acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw8, _mm256_loadu_ps(adt[t] + c0 + k)), _mm256_cvtepi32_ps(s8), acc[t]);
            }
        }
        const float * eh = e8m0_half_table();
        for (; k < cn; ++k) {
            const float dw = eh[we[c0 + k]];
            for (int t = 0; t < NT; ++t) {
                const __m128 f1 = _mm_set_ss(dw * adt[t][c0 + k] * (float) (bsum[t][k] - ast[t][c0 + k]));
                acc[t] = _mm256_add_ps(acc[t], _mm256_zextps128_ps256(f1));
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(acc[t]);
}

template <int NT>
void sep_mxfp4_2rows_b12(const uint8_t * __restrict wq0, const uint8_t * __restrict we0,
                         const uint8_t * __restrict wq1, const uint8_t * __restrict we1, int nb,
                         const int8_t * const * __restrict aq, const float * const * __restrict ad,
                         const int32_t * const * __restrict as12, float * __restrict out0, float * __restrict out1) {
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kbias12_fp4));
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t * aqt[NT];
    const float * adt[NT];
    const int32_t * ast[NT];
    __m256 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) {
        aqt[t] = aq[t];
        adt[t] = ad[t];
        ast[t] = as12[t];
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }
    constexpr int kChunk = 160;
    alignas(32) int32_t bsum0[NT][kChunk], bsum1[NT][kChunk];

    for (int c0 = 0; c0 < nb; c0 += kChunk) {
        const int cn = std::min(kChunk, nb - c0);
        int j = 0;
        for (; j + 3 < cn; j += 4) {
            const int b0 = c0 + j;
            __m256i s01_0[NT] = {}, p2_0[NT] = {}, s01_1[NT] = {}, p2_1[NT] = {};
            for (int u = 0; u < 4; ++u) {
                const int b = b0 + u;
                const __m128i q0 = _mm_loadu_si128((const __m128i *) (wq0 + b * 16));
                const __m128i q1 = _mm_loadu_si128((const __m128i *) (wq1 + b * 16));
                const __m256i wu0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), m4b256));
                const __m256i wu1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), m4b256));
#pragma GCC unroll 6
                for (int t = 0; t < NT; ++t) {
                    const __m256i a = _mm256_loadu_si256((const __m256i *) (aqt[t] + b * 32));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu0, a), ones);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu1, a), ones);
                    if (u == 0) {
                        s01_0[t] = p0;
                        s01_1[t] = p1;
                    } else if (u == 1) {
                        s01_0[t] = _mm256_add_epi32(_mm256_unpacklo_epi32(s01_0[t], p0), _mm256_unpackhi_epi32(s01_0[t], p0));
                        s01_1[t] = _mm256_add_epi32(_mm256_unpacklo_epi32(s01_1[t], p1), _mm256_unpackhi_epi32(s01_1[t], p1));
                    } else if (u == 2) {
                        p2_0[t] = p0;
                        p2_1[t] = p1;
                    } else {
                        const __m256i s23_0 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2_0[t], p0), _mm256_unpackhi_epi32(p2_0[t], p0));
                        const __m256i s0123_0 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01_0[t], s23_0), _mm256_unpackhi_epi64(s01_0[t], s23_0));
                        _mm_store_si128((__m128i *) (bsum0[t] + j), _mm_add_epi32(_mm256_castsi256_si128(s0123_0), _mm256_extracti128_si256(s0123_0, 1)));
                        const __m256i s23_1 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2_1[t], p1), _mm256_unpackhi_epi32(p2_1[t], p1));
                        const __m256i s0123_1 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01_1[t], s23_1), _mm256_unpackhi_epi64(s01_1[t], s23_1));
                        _mm_store_si128((__m128i *) (bsum1[t] + j), _mm_add_epi32(_mm256_castsi256_si128(s0123_1), _mm256_extracti128_si256(s0123_1, 1)));
                    }
                }
            }
        }
        for (; j < cn; ++j) {
            const int b = c0 + j;
            const __m128i q0 = _mm_loadu_si128((const __m128i *) (wq0 + b * 16));
            const __m128i q1 = _mm_loadu_si128((const __m128i *) (wq1 + b * 16));
            const __m256i wu0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), m4b256));
            const __m256i wu1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), m4b256));
            for (int t = 0; t < NT; ++t) {
                const __m256i a = _mm256_loadu_si256((const __m256i *) (aqt[t] + b * 32));
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu0, a), ones);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu1, a), ones);
                __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
                s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, 0x4E));
                s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, 0xB1));
                bsum0[t][j] = _mm_cvtsi128_si32(s0);
                __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
                s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0x4E));
                s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0xB1));
                bsum1[t][j] = _mm_cvtsi128_si32(s1);
            }
        }
        int k = 0;
        for (; k + 7 < cn; k += 8) {
            const __m256 dw0 = e8m0_half_8(we0 + c0 + k);
            const __m256 dw1 = e8m0_half_8(we1 + c0 + k);
#pragma GCC unroll 6
            for (int t = 0; t < NT; ++t) {
                const __m256 da = _mm256_loadu_ps(adt[t] + c0 + k);
                const __m256i bias = _mm256_loadu_si256((const __m256i *) (ast[t] + c0 + k));
                acc0[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw0, da), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i *) (bsum0[t] + k)), bias)), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw1, da), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i *) (bsum1[t] + k)), bias)), acc1[t]);
            }
        }
        const float * eh = e8m0_half_table();
        for (; k < cn; ++k) {
            const float dw0 = eh[we0[c0 + k]], dw1 = eh[we1[c0 + k]];
            for (int t = 0; t < NT; ++t) {
                const float da = adt[t][c0 + k];
                const int32_t bias = ast[t][c0 + k];
                acc0[t] = _mm256_add_ps(acc0[t], _mm256_zextps128_ps256(_mm_set_ss(dw0 * da * (float) (bsum0[t][k] - bias))));
                acc1[t] = _mm256_add_ps(acc1[t], _mm256_zextps128_ps256(_mm_set_ss(dw1 * da * (float) (bsum1[t][k] - bias))));
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        out0[t] = hsum8(acc0[t]);
        out1[t] = hsum8(acc1[t]);
    }
}

// 4-row fused zero-sign-op bias-12 separated MXFP4 kernel for NT=1..2: loads each activation vector once per FOUR
// output weight rows (+26% at NT=1, +34% at NT=2 on EPYC 7402 DDR4, bit-exact 0.000e+00).
template <int NT>
void sep_mxfp4_4rows_b12(const uint8_t * __restrict base, size_t rstride, size_t off_e, int nb,
                         const int8_t * const * __restrict aq, const float * const * __restrict ad,
                         const int32_t * const * __restrict as12,
                         float * __restrict o0, float * __restrict o1, float * __restrict o2, float * __restrict o3) {
    const uint8_t * wq0 = base, * wq1 = base + rstride, * wq2 = base + 2 * rstride, * wq3 = base + 3 * rstride;
    const uint8_t * we0 = wq0 + off_e, * we1 = wq1 + off_e, * we2 = wq2 + off_e, * we3 = wq3 + off_e;
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kbias12_fp4));
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t * aqt[NT];
    const float * adt[NT];
    const int32_t * ast[NT];
    __m256 acc0[NT], acc1[NT], acc2[NT], acc3[NT];
    for (int t = 0; t < NT; ++t) {
        aqt[t] = aq[t];
        adt[t] = ad[t];
        ast[t] = as12[t];
        acc0[t] = acc1[t] = acc2[t] = acc3[t] = _mm256_setzero_ps();
    }
    constexpr int kChunk = 80;
    alignas(32) int32_t b0a[NT][kChunk], b1a[NT][kChunk], b2a[NT][kChunk], b3a[NT][kChunk];

    for (int c0 = 0; c0 < nb; c0 += kChunk) {
        const int cn = std::min(kChunk, nb - c0);
        int j = 0;
        for (; j + 3 < cn; j += 4) {
            const int bb = c0 + j;
            __m256i s01_0[NT] = {}, p2_0[NT] = {}, s01_1[NT] = {}, p2_1[NT] = {}, s01_2[NT] = {}, p2_2[NT] = {}, s01_3[NT] = {}, p2_3[NT] = {};
            for (int u = 0; u < 4; ++u) {
                const int b = bb + u;
                const __m128i q0 = _mm_loadu_si128((const __m128i *) (wq0 + b * 16));
                const __m128i q1 = _mm_loadu_si128((const __m128i *) (wq1 + b * 16));
                const __m128i q2 = _mm_loadu_si128((const __m128i *) (wq2 + b * 16));
                const __m128i q3 = _mm_loadu_si128((const __m128i *) (wq3 + b * 16));
                const __m256i wu0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), m4b256));
                const __m256i wu1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), m4b256));
                const __m256i wu2 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q2, 4), q2), m4b256));
                const __m256i wu3 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q3, 4), q3), m4b256));
#pragma GCC unroll 2
                for (int t = 0; t < NT; ++t) {
                    const __m256i a = _mm256_loadu_si256((const __m256i *) (aqt[t] + b * 32));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu0, a), ones);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu1, a), ones);
                    const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu2, a), ones);
                    const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu3, a), ones);
                    if (u == 0) {
                        s01_0[t] = p0; s01_1[t] = p1; s01_2[t] = p2; s01_3[t] = p3;
                    } else if (u == 1) {
                        s01_0[t] = _mm256_add_epi32(_mm256_unpacklo_epi32(s01_0[t], p0), _mm256_unpackhi_epi32(s01_0[t], p0));
                        s01_1[t] = _mm256_add_epi32(_mm256_unpacklo_epi32(s01_1[t], p1), _mm256_unpackhi_epi32(s01_1[t], p1));
                        s01_2[t] = _mm256_add_epi32(_mm256_unpacklo_epi32(s01_2[t], p2), _mm256_unpackhi_epi32(s01_2[t], p2));
                        s01_3[t] = _mm256_add_epi32(_mm256_unpacklo_epi32(s01_3[t], p3), _mm256_unpackhi_epi32(s01_3[t], p3));
                    } else if (u == 2) {
                        p2_0[t] = p0; p2_1[t] = p1; p2_2[t] = p2; p2_3[t] = p3;
                    } else {
                        auto f4 = [](__m256i s01, __m256i p2v, __m256i p3v, int32_t * dst) {
                            const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2v, p3v), _mm256_unpackhi_epi32(p2v, p3v));
                            const __m256i s = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
                            _mm_store_si128((__m128i *) dst, _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)));
                        };
                        f4(s01_0[t], p2_0[t], p0, b0a[t] + j);
                        f4(s01_1[t], p2_1[t], p1, b1a[t] + j);
                        f4(s01_2[t], p2_2[t], p2, b2a[t] + j);
                        f4(s01_3[t], p2_3[t], p3, b3a[t] + j);
                    }
                }
            }
        }
        for (; j < cn; ++j) {
            const int b = c0 + j;
            const __m128i q0 = _mm_loadu_si128((const __m128i *) (wq0 + b * 16));
            const __m128i q1 = _mm_loadu_si128((const __m128i *) (wq1 + b * 16));
            const __m128i q2 = _mm_loadu_si128((const __m128i *) (wq2 + b * 16));
            const __m128i q3 = _mm_loadu_si128((const __m128i *) (wq3 + b * 16));
            const __m256i wu0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), m4b256));
            const __m256i wu1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), m4b256));
            const __m256i wu2 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q2, 4), q2), m4b256));
            const __m256i wu3 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q3, 4), q3), m4b256));
            auto red1 = [&](__m256i p) {
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
                return _mm_cvtsi128_si32(s);
            };
            for (int t = 0; t < NT; ++t) {
                const __m256i a = _mm256_loadu_si256((const __m256i *) (aqt[t] + b * 32));
                b0a[t][j] = red1(_mm256_madd_epi16(_mm256_maddubs_epi16(wu0, a), ones));
                b1a[t][j] = red1(_mm256_madd_epi16(_mm256_maddubs_epi16(wu1, a), ones));
                b2a[t][j] = red1(_mm256_madd_epi16(_mm256_maddubs_epi16(wu2, a), ones));
                b3a[t][j] = red1(_mm256_madd_epi16(_mm256_maddubs_epi16(wu3, a), ones));
            }
        }
        int k = 0;
        for (; k + 7 < cn; k += 8) {
            const __m256 dw0 = e8m0_half_8(we0 + c0 + k), dw1 = e8m0_half_8(we1 + c0 + k);
            const __m256 dw2 = e8m0_half_8(we2 + c0 + k), dw3 = e8m0_half_8(we3 + c0 + k);
            for (int t = 0; t < NT; ++t) {
                const __m256 da = _mm256_loadu_ps(adt[t] + c0 + k);
                const __m256i bias = _mm256_loadu_si256((const __m256i *) (ast[t] + c0 + k));
                acc0[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw0, da), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i *) (b0a[t] + k)), bias)), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw1, da), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i *) (b1a[t] + k)), bias)), acc1[t]);
                acc2[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw2, da), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i *) (b2a[t] + k)), bias)), acc2[t]);
                acc3[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw3, da), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i *) (b3a[t] + k)), bias)), acc3[t]);
            }
        }
        const float * eh = e8m0_half_table();
        for (; k < cn; ++k) {
            const float dw0 = eh[we0[c0 + k]], dw1 = eh[we1[c0 + k]], dw2 = eh[we2[c0 + k]], dw3 = eh[we3[c0 + k]];
            for (int t = 0; t < NT; ++t) {
                const float da = adt[t][c0 + k];
                const int32_t bias = ast[t][c0 + k];
                acc0[t] = _mm256_add_ps(acc0[t], _mm256_zextps128_ps256(_mm_set_ss(dw0 * da * (float) (b0a[t][k] - bias))));
                acc1[t] = _mm256_add_ps(acc1[t], _mm256_zextps128_ps256(_mm_set_ss(dw1 * da * (float) (b1a[t][k] - bias))));
                acc2[t] = _mm256_add_ps(acc2[t], _mm256_zextps128_ps256(_mm_set_ss(dw2 * da * (float) (b2a[t][k] - bias))));
                acc3[t] = _mm256_add_ps(acc3[t], _mm256_zextps128_ps256(_mm_set_ss(dw3 * da * (float) (b3a[t][k] - bias))));
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        o0[t] = hsum8(acc0[t]);
        o1[t] = hsum8(acc1[t]);
        o2[t] = hsum8(acc2[t]);
        o3[t] = hsum8(acc3[t]);
    }
}

// 2-block-at-a-time zero-vinserti128, zero-bsum[] in-register pair-interleaved bias-12 MXFP4 kernels.
// Expects aq[t] packed by quantize_sep_q8_0(..., s12 != nullptr) when nb % 2 == 0: for each pair (b0, b1),
// aq[t] + b0*32 holds [a(b0)[0..15] | a(b1)[0..15]] and +32 holds [a(b0)[16..31] | a(b1)[16..31]].
// One 256-bit load fetches 2 MXFP4 weight blocks (64 weights), adds maddubs(lo)+maddubs(hi) in int16 (max +-12288),
// uses 1 madd_epi16 per 64 weights, and reduces 8 blocks in registers via unpacklo/hi + vpermd -> zero stack traffic!
// Reduce 2 pairs of 32-weight block partial sums (p01 = [b0_0..3 | b1_0..3], p23 = [b2_0..3 | b3_0..3])
// into 4 exact int32 block dot products [sum(b0), sum(b1), sum(b2), sum(b3)] with 1 cross-lane op and zero perm8 reg.
static inline __m128i pair_reduce4(__m256i p01, __m256i p23) {
    const __m256i s02_13 = _mm256_add_epi32(_mm256_unpacklo_epi32(p01, p23), _mm256_unpackhi_epi32(p01, p23));
    __m128i lo = _mm256_castsi256_si128(s02_13);
    __m128i hi = _mm256_extracti128_si256(s02_13, 1);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    hi = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, 0x4E));
    return _mm_unpacklo_epi32(lo, hi);
}

static inline void pair_reduce2_store(__m256i p01, int32_t & out0, int32_t & out1) {
    __m128i lo = _mm256_castsi256_si128(p01);
    __m128i hi = _mm256_extracti128_si256(p01, 1);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    hi = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, 0x4E));
    hi = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, 0xB1));
    out0 = _mm_cvtsi128_si32(lo);
    out1 = _mm_cvtsi128_si32(hi);
}

// Zero-spill 1-row x NT (1..6) two-pass pair-interleaved bias-12 separated MXFP4 kernel.
// Pass 1 sweeps wq strictly forward (<=14 live YMMs at NT<=6 -> 0 spills) storing 4-block int32 sums in L1-hot bsum;
// Pass 2 sweeps contiguous E8M0 scales we[0..nb) with 8-wide SIMD FMA (<=10 live YMMs -> 0 spills, bit-exact 0.00e+00).
template <int NT>
void sep_mxfp4_rows_pair_b12(const uint8_t * __restrict wq, const uint8_t * __restrict we, int nb,
                             const int8_t * const * __restrict aq, const float * const * __restrict ad,
                             const int32_t * const * __restrict as12, float * __restrict out) {
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kbias12_fp4));
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t * aqt[NT];
    const float * adt[NT];
    const int32_t * ast[NT];
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) {
        aqt[t] = aq[t];
        adt[t] = ad[t];
        ast[t] = as12[t];
        acc[t] = _mm256_setzero_ps();
    }
    constexpr int kChunk = 160;
    alignas(32) int32_t bsum[NT][kChunk];

    for (int c0 = 0; c0 < nb; c0 += kChunk) {
        const int cn = std::min(kChunk, nb - c0);
        int j = 0;
        for (; j + 3 < cn; j += 4) {
            const int b = c0 + j;
            _mm_prefetch((const char *) (wq + (b + 16) * 16), _MM_HINT_T0);
            __m256i p01[NT];
            {
                const __m256i q = _mm256_loadu_si256((const __m256i *) (wq + b * 16));
                const __m256i wlo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q, m4b256));
                const __m256i whi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b256));
#pragma GCC unroll 6
                for (int t = 0; t < NT; ++t) {
                    const int8_t * ap = aqt[t] + b * 32;
                    p01[t] = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *) ap)),
                                                                _mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *) (ap + 32)))), ones);
                }
            }
            {
                const __m256i q = _mm256_loadu_si256((const __m256i *) (wq + (b + 2) * 16));
                const __m256i wlo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q, m4b256));
                const __m256i whi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b256));
#pragma GCC unroll 6
                for (int t = 0; t < NT; ++t) {
                    const int8_t * ap = aqt[t] + (b + 2) * 32;
                    const __m256i p23 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *) ap)),
                                                                           _mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *) (ap + 32)))), ones);
                    _mm_store_si128((__m128i *) (bsum[t] + j), pair_reduce4(p01[t], p23));
                }
            }
        }
        for (; j + 1 < cn; j += 2) {
            const int b = c0 + j;
            const __m256i q = _mm256_loadu_si256((const __m256i *) (wq + b * 16));
            const __m256i wlo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q, m4b256));
            const __m256i whi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b256));
            for (int t = 0; t < NT; ++t) {
                const int8_t * ap = aqt[t] + b * 32;
                const __m256i m16 = _mm256_add_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *) ap)),
                                                     _mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *) (ap + 32))));
                pair_reduce2_store(_mm256_madd_epi16(m16, ones), bsum[t][j], bsum[t][j + 1]);
            }
        }
        int k = 0;
        for (; k + 7 < cn; k += 8) {
            const __m256 dw8 = e8m0_half_8(we + c0 + k);
#pragma GCC unroll 6
            for (int t = 0; t < NT; ++t) {
                const __m256i s8 = _mm256_sub_epi32(_mm256_load_si256((const __m256i *) (bsum[t] + k)),
                                                    _mm256_loadu_si256((const __m256i *) (ast[t] + c0 + k)));
                acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw8, _mm256_loadu_ps(adt[t] + c0 + k)), _mm256_cvtepi32_ps(s8), acc[t]);
            }
        }
        const float * eh = e8m0_half_table();
        for (; k < cn; ++k) {
            const float dw = eh[we[c0 + k]];
            for (int t = 0; t < NT; ++t) {
                const __m128 f1 = _mm_set_ss(dw * adt[t][c0 + k] * (float) (bsum[t][k] - ast[t][c0 + k]));
                acc[t] = _mm256_add_ps(acc[t], _mm256_zextps128_ps256(f1));
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(acc[t]);
}

// Zero-spill 2-row x NT (1..2) two-pass pair-interleaved bias-12 separated MXFP4 kernel.
// Pass 1 uses 12 live YMMs at NT=2 (0 spills); Pass 2 uses 10 live YMMs (0 spills, bit-exact 0.00e+00).
template <int NT>
void sep_mxfp4_2rows_pair_b12(const uint8_t * __restrict wq0, const uint8_t * __restrict we0,
                              const uint8_t * __restrict wq1, const uint8_t * __restrict we1, int nb,
                              const int8_t * const * __restrict aq, const float * const * __restrict ad,
                              const int32_t * const * __restrict as12, float * __restrict out0, float * __restrict out1) {
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kbias12_fp4));
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t * aqt[NT];
    const float * adt[NT];
    const int32_t * ast[NT];
    __m256 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) {
        aqt[t] = aq[t];
        adt[t] = ad[t];
        ast[t] = as12[t];
        acc0[t] = acc1[t] = _mm256_setzero_ps();
    }
    constexpr int kChunk = 160;
    alignas(32) int32_t bsum0[NT][kChunk], bsum1[NT][kChunk];

    for (int c0 = 0; c0 < nb; c0 += kChunk) {
        const int cn = std::min(kChunk, nb - c0);
        int j = 0;
        for (; j + 3 < cn; j += 4) {
            const int b = c0 + j;
            _mm_prefetch((const char *) (wq0 + (b + 16) * 16), _MM_HINT_T0);
            _mm_prefetch((const char *) (wq1 + (b + 16) * 16), _MM_HINT_T0);
            __m256i p0[NT], p1[NT];
            {
                const __m256i q0 = _mm256_loadu_si256((const __m256i *) (wq0 + b * 16));
                const __m256i wlo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q0, m4b256));
                const __m256i whi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4b256));
#pragma GCC unroll 2
                for (int t = 0; t < NT; ++t) {
                    const int8_t * ap = aqt[t] + b * 32;
                    p0[t] = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *) ap)),
                                                               _mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *) (ap + 32)))), ones);
                }
            }
            {
                const __m256i q1 = _mm256_loadu_si256((const __m256i *) (wq1 + b * 16));
                const __m256i wlo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q1, m4b256));
                const __m256i whi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4b256));
#pragma GCC unroll 2
                for (int t = 0; t < NT; ++t) {
                    const int8_t * ap = aqt[t] + b * 32;
                    p1[t] = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *) ap)),
                                                               _mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *) (ap + 32)))), ones);
                }
            }
            {
                const __m256i q0 = _mm256_loadu_si256((const __m256i *) (wq0 + (b + 2) * 16));
                const __m256i wlo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q0, m4b256));
                const __m256i whi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4b256));
#pragma GCC unroll 2
                for (int t = 0; t < NT; ++t) {
                    const int8_t * ap = aqt[t] + (b + 2) * 32;
                    const __m256i q23 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *) ap)),
                                                                           _mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *) (ap + 32)))), ones);
                    _mm_store_si128((__m128i *) (bsum0[t] + j), pair_reduce4(p0[t], q23));
                }
            }
            {
                const __m256i q1 = _mm256_loadu_si256((const __m256i *) (wq1 + (b + 2) * 16));
                const __m256i wlo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q1, m4b256));
                const __m256i whi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4b256));
#pragma GCC unroll 2
                for (int t = 0; t < NT; ++t) {
                    const int8_t * ap = aqt[t] + (b + 2) * 32;
                    const __m256i q23 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *) ap)),
                                                                           _mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *) (ap + 32)))), ones);
                    _mm_store_si128((__m128i *) (bsum1[t] + j), pair_reduce4(p1[t], q23));
                }
            }
        }
        for (; j + 1 < cn; j += 2) {
            const int b = c0 + j;
            const __m256i q0 = _mm256_loadu_si256((const __m256i *) (wq0 + b * 16));
            const __m256i q1 = _mm256_loadu_si256((const __m256i *) (wq1 + b * 16));
            const __m256i w0lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q0, m4b256));
            const __m256i w0hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4b256));
            const __m256i w1lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q1, m4b256));
            const __m256i w1hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4b256));
            for (int t = 0; t < NT; ++t) {
                const int8_t * ap = aqt[t] + b * 32;
                const __m256i alo = _mm256_loadu_si256((const __m256i *) ap);
                const __m256i ahi = _mm256_loadu_si256((const __m256i *) (ap + 32));
                pair_reduce2_store(_mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0lo, alo), _mm256_maddubs_epi16(w0hi, ahi)), ones), bsum0[t][j], bsum0[t][j + 1]);
                pair_reduce2_store(_mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w1lo, alo), _mm256_maddubs_epi16(w1hi, ahi)), ones), bsum1[t][j], bsum1[t][j + 1]);
            }
        }
        int k = 0;
        for (; k + 7 < cn; k += 8) {
            const __m256 dw0 = e8m0_half_8(we0 + c0 + k);
            const __m256 dw1 = e8m0_half_8(we1 + c0 + k);
#pragma GCC unroll 2
            for (int t = 0; t < NT; ++t) {
                const __m256 da = _mm256_loadu_ps(adt[t] + c0 + k);
                const __m256i bias = _mm256_loadu_si256((const __m256i *) (ast[t] + c0 + k));
                acc0[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw0, da), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i *) (bsum0[t] + k)), bias)), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw1, da), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i *) (bsum1[t] + k)), bias)), acc1[t]);
            }
        }
        const float * eh = e8m0_half_table();
        for (; k < cn; ++k) {
            const float dw0 = eh[we0[c0 + k]], dw1 = eh[we1[c0 + k]];
            for (int t = 0; t < NT; ++t) {
                const float da = adt[t][c0 + k];
                const int32_t bias = ast[t][c0 + k];
                acc0[t] = _mm256_add_ps(acc0[t], _mm256_zextps128_ps256(_mm_set_ss(dw0 * da * (float) (bsum0[t][k] - bias))));
                acc1[t] = _mm256_add_ps(acc1[t], _mm256_zextps128_ps256(_mm_set_ss(dw1 * da * (float) (bsum1[t][k] - bias))));
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        out0[t] = hsum8(acc0[t]);
        out1[t] = hsum8(acc1[t]);
    }
}

// Zero-spill 4-row x 1-token two-pass pair-interleaved bias-12 separated MXFP4 kernel.
// Pass 1 uses 12 live YMMs (0 spills); Pass 2 uses 11 live YMMs (0 spills, bit-exact 0.00e+00).
void sep_mxfp4_4rows_pair_b12_t1(const uint8_t * __restrict base, size_t rstride, size_t off_e, int nb,
                                 const int8_t * __restrict aq, const float * __restrict ad, const int32_t * __restrict as12,
                                 float * __restrict o0, float * __restrict o1, float * __restrict o2, float * __restrict o3) {
    const uint8_t * wq0 = base, * wq1 = base + rstride, * wq2 = base + 2 * rstride, * wq3 = base + 3 * rstride;
    const uint8_t * we0 = wq0 + off_e, * we1 = wq1 + off_e, * we2 = wq2 + off_e, * we3 = wq3 + off_e;
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kbias12_fp4));
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    auto dot_pair = [&](const uint8_t * wq, int bo, __m256i alo, __m256i ahi) {
        const __m256i q = _mm256_loadu_si256((const __m256i *) (wq + bo * 16));
        const __m256i wlo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q, m4b256));
        const __m256i whi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b256));
        return _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wlo, alo), _mm256_maddubs_epi16(whi, ahi)), ones);
    };
    constexpr int kChunk = 160;
    alignas(32) int32_t b0a[kChunk], b1a[kChunk], b2a[kChunk], b3a[kChunk];

    for (int c0 = 0; c0 < nb; c0 += kChunk) {
        const int cn = std::min(kChunk, nb - c0);
        int j = 0;
        for (; j + 3 < cn; j += 4) {
            const int b = c0 + j;
            _mm_prefetch((const char *) (wq0 + (b + 16) * 16), _MM_HINT_T0);
            _mm_prefetch((const char *) (wq1 + (b + 16) * 16), _MM_HINT_T0);
            _mm_prefetch((const char *) (wq2 + (b + 16) * 16), _MM_HINT_T0);
            _mm_prefetch((const char *) (wq3 + (b + 16) * 16), _MM_HINT_T0);
            __m256i p0, p1, p2, p3;
            {
                const __m256i alo = _mm256_loadu_si256((const __m256i *) (aq + b * 32));
                const __m256i ahi = _mm256_loadu_si256((const __m256i *) (aq + b * 32 + 32));
                p0 = dot_pair(wq0, b, alo, ahi);
                p1 = dot_pair(wq1, b, alo, ahi);
                p2 = dot_pair(wq2, b, alo, ahi);
                p3 = dot_pair(wq3, b, alo, ahi);
            }
            {
                const __m256i alo = _mm256_loadu_si256((const __m256i *) (aq + (b + 2) * 32));
                const __m256i ahi = _mm256_loadu_si256((const __m256i *) (aq + (b + 2) * 32 + 32));
                _mm_store_si128((__m128i *) (b0a + j), pair_reduce4(p0, dot_pair(wq0, b + 2, alo, ahi)));
                _mm_store_si128((__m128i *) (b1a + j), pair_reduce4(p1, dot_pair(wq1, b + 2, alo, ahi)));
                _mm_store_si128((__m128i *) (b2a + j), pair_reduce4(p2, dot_pair(wq2, b + 2, alo, ahi)));
                _mm_store_si128((__m128i *) (b3a + j), pair_reduce4(p3, dot_pair(wq3, b + 2, alo, ahi)));
            }
        }
        for (; j + 1 < cn; j += 2) {
            const int b = c0 + j;
            const __m256i alo = _mm256_loadu_si256((const __m256i *) (aq + b * 32));
            const __m256i ahi = _mm256_loadu_si256((const __m256i *) (aq + b * 32 + 32));
            pair_reduce2_store(dot_pair(wq0, b, alo, ahi), b0a[j], b0a[j + 1]);
            pair_reduce2_store(dot_pair(wq1, b, alo, ahi), b1a[j], b1a[j + 1]);
            pair_reduce2_store(dot_pair(wq2, b, alo, ahi), b2a[j], b2a[j + 1]);
            pair_reduce2_store(dot_pair(wq3, b, alo, ahi), b3a[j], b3a[j + 1]);
        }
        int k = 0;
        for (; k + 7 < cn; k += 8) {
            const __m256 da = _mm256_loadu_ps(ad + c0 + k);
            const __m256i bias = _mm256_loadu_si256((const __m256i *) (as12 + c0 + k));
            acc0 = _mm256_fmadd_ps(_mm256_mul_ps(e8m0_half_8(we0 + c0 + k), da), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i *) (b0a + k)), bias)), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_mul_ps(e8m0_half_8(we1 + c0 + k), da), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i *) (b1a + k)), bias)), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_mul_ps(e8m0_half_8(we2 + c0 + k), da), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i *) (b2a + k)), bias)), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_mul_ps(e8m0_half_8(we3 + c0 + k), da), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i *) (b3a + k)), bias)), acc3);
        }
        const float * eh = e8m0_half_table();
        for (; k < cn; ++k) {
            const float da = ad[c0 + k];
            const int32_t bias = as12[c0 + k];
            acc0 = _mm256_add_ps(acc0, _mm256_zextps128_ps256(_mm_set_ss(eh[we0[c0 + k]] * da * (float) (b0a[k] - bias))));
            acc1 = _mm256_add_ps(acc1, _mm256_zextps128_ps256(_mm_set_ss(eh[we1[c0 + k]] * da * (float) (b1a[k] - bias))));
            acc2 = _mm256_add_ps(acc2, _mm256_zextps128_ps256(_mm_set_ss(eh[we2[c0 + k]] * da * (float) (b2a[k] - bias))));
            acc3 = _mm256_add_ps(acc3, _mm256_zextps128_ps256(_mm_set_ss(eh[we3[c0 + k]] * da * (float) (b3a[k] - bias))));
        }
    }
    *o0 = hsum8(acc0);
    *o1 = hsum8(acc1);
    *o2 = hsum8(acc2);
    *o3 = hsum8(acc3);
}

// Fast exact 8-wide AVX2 expf(z) for z in [-88, 88] (Cody-Waite + degree-6 Horner, max rel error < 1e-7).
static inline __m256 avx2_expf(__m256 z) {
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(z, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, z));
    __m256 p = _mm256_set1_ps(1.3888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3333338e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1666668e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000000e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0000000e+0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0000000e+0f));
    const __m256i expi = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(expi));
}

static inline __m256 avx2_silu_mul(__m256 g, __m256 u, __m256 vsg, __m256 vsu, bool clamp, __m256 vlim, __m256 vnlim) {
    __m256 gv = _mm256_mul_ps(g, vsg);
    __m256 uv = _mm256_mul_ps(u, vsu);
    if (clamp) {
        gv = _mm256_min_ps(gv, vlim);
        uv = _mm256_min_ps(_mm256_max_ps(uv, vnlim), vlim);
    }
    const __m256 neg_g = _mm256_sub_ps(_mm256_setzero_ps(), gv);
    const __m256 z = _mm256_min_ps(_mm256_max_ps(neg_g, _mm256_set1_ps(-88.f)), _mm256_set1_ps(88.f));
    const __m256 silu = _mm256_div_ps(gv, _mm256_add_ps(_mm256_set1_ps(1.f), avx2_expf(z)));
    const __m256 ok = _mm256_cmp_ps(gv, _mm256_set1_ps(-88.f), _CMP_GT_OQ);
    return _mm256_mul_ps(_mm256_and_ps(silu, ok), uv);
}

static inline __m256i quant32_block(__m256 v0, __m256 v1, __m256 v2, __m256 v3,
                                    __m256 sign_mask, __m256i shuf_lane, float & d_out, int32_t * s12_out,
                                    __m256i ones8, __m256i ones16) {
    __m256 m = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1)),
                             _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
    const float amax = _mm_cvtss_f32(m4);
    d_out = amax * (1.f / 127.f);
    const float id = amax > 0.f ? 127.f / amax : 0.f;
    const __m256 vid = _mm256_set1_ps(id);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
    const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
    const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
    const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
    const __m256i q = _mm256_permutevar8x32_epi32(p, shuf_lane);
    if (s12_out) {
        const __m256i sum32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, q), ones16);
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        *s12_out = 12 * _mm_cvtsi128_si32(s);
    }
    return q;
}

template <typename BX, typename BY, void (*K1)(const BX *, int, const BY * const *, float *),
          void (*K2)(const BX *, int, const BY * const *, float *), void (*K3)(const BX *, int, const BY * const *, float *),
          void (*K4)(const BX *, int, const BY * const *, float *)>
void dispatch(const void * row, int nb, const void * const * y, int T, float * s) {
    const BX * x = (const BX *) row;
    const BY * const * yy = (const BY * const *) y;
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int n = T - t0 < 4 ? T - t0 : 4;
        switch (n) {
            case 1: K1(x, nb, yy + t0, s + t0); break;
            case 2: K2(x, nb, yy + t0, s + t0); break;
            case 3: K3(x, nb, yy + t0, s + t0); break;
            default: K4(x, nb, yy + t0, s + t0);
        }
    }
}

}  // namespace

// BNK_CPU_MDOT_Q8=0: Q8_0 experts through ggml's one-token dot (the multi-token kernel is bit-identical to it)
static bool q8_mdot_on() {
    static const bool on = !getenv("BNK_CPU_MDOT_Q8") || atoi(getenv("BNK_CPU_MDOT_Q8")) != 0;
    return on;
}

int mdot_min_tokens(int type) {
    // BNK_CPU_MDOT1=1: every supported format from one token; IQ2_XXS's table rows (xxs_ct_on) beat ggml's
    // one-token dot from one token. (Separated MXFP4 runs from T=1 via mdot_sep_mxfp4 directly.)
    static const int mdot1 = getenv("BNK_CPU_MDOT1") ? atoi(getenv("BNK_CPU_MDOT1")) : 0;
    if (mdot1) return 1;
    if (type == GGML_TYPE_IQ2_XXS && xxs_ct_on()) return 1;
    return 2;
}

bool mdot_supported(int type) {
    return type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_S ||
           type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
           type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4 ||
           (type == GGML_TYPE_Q8_0 && q8_mdot_on());
}

void mdot(int type, int n, const void * row, const void * const * y, int T, float * s) {
    switch (type) {
        case GGML_TYPE_IQ3_XXS:
            dispatch<block_iq3_xxs, block_q8_K, iq3_xxs_rows<1>, iq3_xxs_rows<2>, iq3_xxs_rows<3>, iq3_xxs_rows<4>>(row, n / QK_K, y, T, s);
            break;
        case GGML_TYPE_IQ3_S:
            dispatch<block_iq3_s, block_q8_K, iq3_s_rows<1>, iq3_s_rows<2>, iq3_s_rows<3>, iq3_s_rows<4>>(row, n / QK_K, y, T, s);
            break;
        case GGML_TYPE_IQ2_S:
            dispatch<block_iq2_s, block_q8_K, iq2_s_rows<1>, iq2_s_rows<2>, iq2_s_rows<3>, iq2_s_rows<4>>(row, n / QK_K, y, T, s);
            break;
        case GGML_TYPE_IQ2_XXS:
            if (xxs_ct_on())
                dispatch<block_iq2_xxs, block_q8_K, iq2_xxs_rows_ct<1>, iq2_xxs_rows_ct<2>, iq2_xxs_rows_ct<3>, iq2_xxs_rows_ct<4>>(row, n / QK_K, y, T, s);
            else
                dispatch<block_iq2_xxs, block_q8_K, iq2_xxs_rows<1>, iq2_xxs_rows<2>, iq2_xxs_rows<3>, iq2_xxs_rows<4>>(row, n / QK_K, y, T, s);
            break;
        case GGML_TYPE_IQ2_XS:
            dispatch<block_iq2_xs, block_q8_K, iq2_xs_rows<1>, iq2_xs_rows<2>, iq2_xs_rows<3>, iq2_xs_rows<4>>(row, n / QK_K, y, T, s);
            break;
        case GGML_TYPE_IQ4_XS:
            dispatch<block_iq4_xs, block_q8_K, iq4_xs_rows<1>, iq4_xs_rows<2>, iq4_xs_rows<3>, iq4_xs_rows<4>>(row, n / QK_K, y, T, s);
            break;
        case GGML_TYPE_IQ4_NL:
            dispatch<block_iq4_nl, block_q8_0, iq4_nl_rows<1>, iq4_nl_rows<2>, iq4_nl_rows<3>, iq4_nl_rows<4>>(row, n / QK4_NL, y, T, s);
            break;
        case GGML_TYPE_Q5_K:
            dispatch<block_q5_K, block_q8_K, q5_k_rows<1>, q5_k_rows<2>, q5_k_rows<3>, q5_k_rows<4>>(row, n / QK_K, y, T, s);
            break;
        case GGML_TYPE_MXFP4:
            dispatch<block_mxfp4, block_q8_0, mxfp4_rows<1>, mxfp4_rows<2>, mxfp4_rows<3>, mxfp4_rows<4>>(row, n / QK_MXFP4, y, T, s);
            break;
        case GGML_TYPE_NVFP4:
            dispatch<block_nvfp4, block_q8_0, nvfp4_rows<1>, nvfp4_rows<2>, nvfp4_rows<3>, nvfp4_rows<4>>(row, n / QK_NVFP4, y, T, s);
            break;
        case GGML_TYPE_Q8_0:
            dispatch<block_q8_0, block_q8_0, q8_0_rows<1>, q8_0_rows<2>, q8_0_rows<3>, q8_0_rows<4>>(row, n / QK8_0, y, T, s);
            break;
        default: break;
    }
}

bool sep_q8_enabled() {
    static const bool on = !getenv("BNK_SEP_Q8") || atoi(getenv("BNK_SEP_Q8")) != 0;
    return on;
}

void quantize_sep_q8_0(const float * x, int n, int8_t * qs, float * ds, int32_t * s12) {
    const int nb = n / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i shuf_lane = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    if (s12 && (nb & 1) == 0) {
        for (int i = 0; i < nb; i += 2) {
            const float * xb0 = x + i * 32, * xb1 = xb0 + 32;
            const __m256i q0 = quant32_block(_mm256_loadu_ps(xb0), _mm256_loadu_ps(xb0 + 8), _mm256_loadu_ps(xb0 + 16),
                                             _mm256_loadu_ps(xb0 + 24), sign_mask, shuf_lane, ds[i], s12 + i, ones8, ones16);
            const __m256i q1 = quant32_block(_mm256_loadu_ps(xb1), _mm256_loadu_ps(xb1 + 8), _mm256_loadu_ps(xb1 + 16),
                                             _mm256_loadu_ps(xb1 + 24), sign_mask, shuf_lane, ds[i + 1], s12 + i + 1, ones8, ones16);
            _mm256_storeu_si256((__m256i *) (qs + i * 32), _mm256_permute2x128_si256(q0, q1, 0x20));
            _mm256_storeu_si256((__m256i *) (qs + i * 32 + 32), _mm256_permute2x128_si256(q0, q1, 0x31));
        }
        return;
    }
    for (int i = 0; i < nb; ++i) {
        const float * xb = x + i * 32;
        const __m256i q = quant32_block(_mm256_loadu_ps(xb), _mm256_loadu_ps(xb + 8), _mm256_loadu_ps(xb + 16),
                                        _mm256_loadu_ps(xb + 24), sign_mask, shuf_lane, ds[i], s12 ? s12 + i : nullptr, ones8, ones16);
        _mm256_storeu_si256((__m256i *) (qs + i * 32), q);
    }
}

void silu_mul_quant_sep_q8_0(const float * gate, const float * up, int n, float sg, float su, float lim,
                             int8_t * qs, float * ds, int32_t * s12) {
    const int nb = n / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i shuf_lane = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256 vsg = _mm256_set1_ps(sg), vsu = _mm256_set1_ps(su);
    const bool clamp = lim > 0.f;
    const __m256 vlim = _mm256_set1_ps(lim), vnlim = _mm256_set1_ps(-lim);
    auto eval32 = [&](int idx, float & d_out, int32_t * s_out) {
        const float * gb = gate + idx * 32, * ub = up + idx * 32;
        const __m256 v0 = avx2_silu_mul(_mm256_loadu_ps(gb + 0), _mm256_loadu_ps(ub + 0), vsg, vsu, clamp, vlim, vnlim);
        const __m256 v1 = avx2_silu_mul(_mm256_loadu_ps(gb + 8), _mm256_loadu_ps(ub + 8), vsg, vsu, clamp, vlim, vnlim);
        const __m256 v2 = avx2_silu_mul(_mm256_loadu_ps(gb + 16), _mm256_loadu_ps(ub + 16), vsg, vsu, clamp, vlim, vnlim);
        const __m256 v3 = avx2_silu_mul(_mm256_loadu_ps(gb + 24), _mm256_loadu_ps(ub + 24), vsg, vsu, clamp, vlim, vnlim);
        return quant32_block(v0, v1, v2, v3, sign_mask, shuf_lane, d_out, s_out, ones8, ones16);
    };
    if (s12 && (nb & 1) == 0) {
        for (int i = 0; i < nb; i += 2) {
            const __m256i q0 = eval32(i, ds[i], s12 + i);
            const __m256i q1 = eval32(i + 1, ds[i + 1], s12 + i + 1);
            _mm256_storeu_si256((__m256i *) (qs + i * 32), _mm256_permute2x128_si256(q0, q1, 0x20));
            _mm256_storeu_si256((__m256i *) (qs + i * 32 + 32), _mm256_permute2x128_si256(q0, q1, 0x31));
        }
        return;
    }
    for (int i = 0; i < nb; ++i)
        _mm256_storeu_si256((__m256i *) (qs + i * 32), eval32(i, ds[i], s12 ? s12 + i : nullptr));
}

void mdot_sep_q8_0(int n, const uint8_t * row, size_t off_d, const int8_t * const * aq, const float * const * ad, int T, float * s) {
    const int nb = n / 32;
    const int8_t * wq = (const int8_t *) row;
    const uint16_t * wd = (const uint16_t *) (row + off_d);
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int nt = T - t0 < 4 ? T - t0 : 4;
        switch (nt) {
            case 1: sep_q8_0_rows<1>(wq, wd, nb, aq + t0, ad + t0, s + t0); break;
            case 2: sep_q8_0_rows<2>(wq, wd, nb, aq + t0, ad + t0, s + t0); break;
            case 3: sep_q8_0_rows<3>(wq, wd, nb, aq + t0, ad + t0, s + t0); break;
            default: sep_q8_0_rows<4>(wq, wd, nb, aq + t0, ad + t0, s + t0); break;
        }
    }
}

bool sep_mxfp4_enabled() {
    static const bool on = !getenv("BNK_SEP_MXFP4") || atoi(getenv("BNK_SEP_MXFP4")) != 0;
    return on;
}

void mdot_sep_mxfp4(int n, const uint8_t * row, size_t off_e, const int8_t * const * aq, const float * const * ad, int T, float * s,
                    const int32_t * const * as12) {
    const int nb = n / 32;
    const uint8_t * wq = row;
    const uint8_t * we = row + off_e;
    if (as12) {
        if ((nb & 1) == 0) {
            if (T == 5) {
                sep_mxfp4_rows_pair_b12<5>(wq, we, nb, aq, ad, as12, s);
                return;
            }
            if (T == 6) {
                sep_mxfp4_rows_pair_b12<6>(wq, we, nb, aq, ad, as12, s);
                return;
            }
            for (int t0 = 0; t0 < T; t0 += 4) {
                const int nt = T - t0 < 4 ? T - t0 : 4;
                switch (nt) {
                    case 1: sep_mxfp4_rows_pair_b12<1>(wq, we, nb, aq + t0, ad + t0, as12 + t0, s + t0); break;
                    case 2: sep_mxfp4_rows_pair_b12<2>(wq, we, nb, aq + t0, ad + t0, as12 + t0, s + t0); break;
                    case 3: sep_mxfp4_rows_pair_b12<3>(wq, we, nb, aq + t0, ad + t0, as12 + t0, s + t0); break;
                    default: sep_mxfp4_rows_pair_b12<4>(wq, we, nb, aq + t0, ad + t0, as12 + t0, s + t0); break;
                }
            }
            return;
        }
        for (int t0 = 0; t0 < T; t0 += 6) {
            const int nt = T - t0 < 6 ? T - t0 : 6;
            switch (nt) {
                case 1: sep_mxfp4_rows_b12<1>(wq, we, nb, aq + t0, ad + t0, as12 + t0, s + t0); break;
                case 2: sep_mxfp4_rows_b12<2>(wq, we, nb, aq + t0, ad + t0, as12 + t0, s + t0); break;
                case 3: sep_mxfp4_rows_b12<3>(wq, we, nb, aq + t0, ad + t0, as12 + t0, s + t0); break;
                case 4: sep_mxfp4_rows_b12<4>(wq, we, nb, aq + t0, ad + t0, as12 + t0, s + t0); break;
                case 5: sep_mxfp4_rows_b12<5>(wq, we, nb, aq + t0, ad + t0, as12 + t0, s + t0); break;
                default: sep_mxfp4_rows_b12<6>(wq, we, nb, aq + t0, ad + t0, as12 + t0, s + t0); break;
            }
        }
        return;
    }
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int nt = T - t0 < 4 ? T - t0 : 4;
        switch (nt) {
            case 1: sep_mxfp4_rows<1>(wq, we, nb, aq + t0, ad + t0, s + t0); break;
            case 2: sep_mxfp4_rows<2>(wq, we, nb, aq + t0, ad + t0, s + t0); break;
            case 3: sep_mxfp4_rows<3>(wq, we, nb, aq + t0, ad + t0, s + t0); break;
            default: sep_mxfp4_rows<4>(wq, we, nb, aq + t0, ad + t0, s + t0); break;
        }
    }
}

void mdot_sep_mxfp4_2rows(int n, const uint8_t * r0, const uint8_t * r1, size_t off_e,
                          const int8_t * const * aq, const float * const * ad, int T, float * s0, float * s1,
                          const int32_t * const * as12) {
    const int nb = n / 32;
    const uint8_t * wq0 = r0, * we0 = r0 + off_e;
    const uint8_t * wq1 = r1, * we1 = r1 + off_e;
    if (as12) {
        if ((nb & 1) == 0) {
            if (T == 1) {
                sep_mxfp4_2rows_pair_b12<1>(wq0, we0, wq1, we1, nb, aq, ad, as12, s0, s1);
            } else if (T == 2) {
                sep_mxfp4_2rows_pair_b12<2>(wq0, we0, wq1, we1, nb, aq, ad, as12, s0, s1);
            } else {
                // NT >= 3: 1-row x 4-token zero-spill kernel keeps all accumulators & partials in 15 YMMs!
                mdot_sep_mxfp4(n, r0, off_e, aq, ad, T, s0, as12);
                mdot_sep_mxfp4(n, r1, off_e, aq, ad, T, s1, as12);
            }
            return;
        }
        for (int t0 = 0; t0 < T; t0 += 6) {
            const int nt = T - t0 < 6 ? T - t0 : 6;
            switch (nt) {
                case 1: sep_mxfp4_2rows_b12<1>(wq0, we0, wq1, we1, nb, aq + t0, ad + t0, as12 + t0, s0 + t0, s1 + t0); break;
                case 2: sep_mxfp4_2rows_b12<2>(wq0, we0, wq1, we1, nb, aq + t0, ad + t0, as12 + t0, s0 + t0, s1 + t0); break;
                case 3: sep_mxfp4_2rows_b12<3>(wq0, we0, wq1, we1, nb, aq + t0, ad + t0, as12 + t0, s0 + t0, s1 + t0); break;
                case 4: sep_mxfp4_2rows_b12<4>(wq0, we0, wq1, we1, nb, aq + t0, ad + t0, as12 + t0, s0 + t0, s1 + t0); break;
                case 5: sep_mxfp4_2rows_b12<5>(wq0, we0, wq1, we1, nb, aq + t0, ad + t0, as12 + t0, s0 + t0, s1 + t0); break;
                default: sep_mxfp4_2rows_b12<6>(wq0, we0, wq1, we1, nb, aq + t0, ad + t0, as12 + t0, s0 + t0, s1 + t0); break;
            }
        }
        return;
    }
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int nt = T - t0 < 4 ? T - t0 : 4;
        switch (nt) {
            case 1: sep_mxfp4_2rows<1>(wq0, we0, wq1, we1, nb, aq + t0, ad + t0, s0 + t0, s1 + t0); break;
            case 2: sep_mxfp4_2rows<2>(wq0, we0, wq1, we1, nb, aq + t0, ad + t0, s0 + t0, s1 + t0); break;
            case 3: sep_mxfp4_2rows<3>(wq0, we0, wq1, we1, nb, aq + t0, ad + t0, s0 + t0, s1 + t0); break;
            default: sep_mxfp4_2rows<4>(wq0, we0, wq1, we1, nb, aq + t0, ad + t0, s0 + t0, s1 + t0); break;
        }
    }
}

void mdot_sep_mxfp4_4rows(int n, const uint8_t * base, size_t rstride, size_t off_e,
                          const int8_t * const * aq, const float * const * ad, const int32_t * const * as12,
                          int T, float * s0, float * s1, float * s2, float * s3) {
    const int nb = n / 32;
    if ((nb & 1) == 0) {
        if (T == 1) {
            sep_mxfp4_4rows_pair_b12_t1(base, rstride, off_e, nb, aq[0], ad[0], as12[0], s0, s1, s2, s3);
        } else if (T == 2) {
            const uint8_t * r0 = base, * r1 = base + rstride, * r2 = base + 2 * rstride, * r3 = base + 3 * rstride;
            sep_mxfp4_2rows_pair_b12<2>(r0, r0 + off_e, r1, r1 + off_e, nb, aq, ad, as12, s0, s1);
            sep_mxfp4_2rows_pair_b12<2>(r2, r2 + off_e, r3, r3 + off_e, nb, aq, ad, as12, s2, s3);
        } else {
            mdot_sep_mxfp4(n, base, off_e, aq, ad, T, s0, as12);
            mdot_sep_mxfp4(n, base + rstride, off_e, aq, ad, T, s1, as12);
            mdot_sep_mxfp4(n, base + 2 * rstride, off_e, aq, ad, T, s2, as12);
            mdot_sep_mxfp4(n, base + 3 * rstride, off_e, aq, ad, T, s3, as12);
        }
        return;
    }
    for (int t0 = 0; t0 < T; t0 += 2) {
        const int nt = T - t0 < 2 ? T - t0 : 2;
        if (nt == 1) sep_mxfp4_4rows_b12<1>(base, rstride, off_e, nb, aq + t0, ad + t0, as12 + t0, s0 + t0, s1 + t0, s2 + t0, s3 + t0);
        else         sep_mxfp4_4rows_b12<2>(base, rstride, off_e, nb, aq + t0, ad + t0, as12 + t0, s0 + t0, s1 + t0, s2 + t0, s3 + t0);
    }
}

namespace {

inline __m256 bf16_load8(const uint16_t * p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *) p)), 16));
}

template <int NT>
void bf16_rows(const uint16_t * __restrict w, int n, const float * const * __restrict x, float * __restrict out) {
    __m256 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }
    int i = 0;
    for (; i + 15 < n; i += 16) {
        const __m256 w0 = bf16_load8(w + i);
        const __m256 w1 = bf16_load8(w + i + 8);
#pragma GCC unroll 4
        for (int t = 0; t < NT; ++t) {
            acc0[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[t] + i), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x[t] + i + 8), acc1[t]);
        }
    }
    for (; i + 7 < n; i += 8) {
        const __m256 w0 = bf16_load8(w + i);
#pragma GCC unroll 4
        for (int t = 0; t < NT; ++t) acc0[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[t] + i), acc0[t]);
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(_mm256_add_ps(acc0[t], acc1[t]));
    for (; i < n; ++i) {
        const uint32_t bits = (uint32_t) w[i] << 16;
        float wf;
        memcpy(&wf, &bits, 4);
        for (int t = 0; t < NT; ++t) out[t] += wf * x[t][i];
    }
}

}  // namespace

void mdot_bf16(int n, const uint16_t * row, const float * const * x, int T, float * s) {
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int nt = T - t0 < 4 ? T - t0 : 4;
        switch (nt) {
            case 1: bf16_rows<1>(row, n, x + t0, s + t0); break;
            case 2: bf16_rows<2>(row, n, x + t0, s + t0); break;
            case 3: bf16_rows<3>(row, n, x + t0, s + t0); break;
            default: bf16_rows<4>(row, n, x + t0, s + t0); break;
        }
    }
}

void mdot_bf16_4rows(int n, const uint16_t * __restrict base, size_t row_elems, const float * __restrict x,
                     float * s0, float * s1, float * s2, float * s3) {
    const uint16_t * r0 = base;
    const uint16_t * r1 = base + row_elems;
    const uint16_t * r2 = base + 2 * row_elems;
    const uint16_t * r3 = base + 3 * row_elems;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        const __m256 xv = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(bf16_load8(r0 + i), xv, a0);
        a1 = _mm256_fmadd_ps(bf16_load8(r1 + i), xv, a1);
        a2 = _mm256_fmadd_ps(bf16_load8(r2 + i), xv, a2);
        a3 = _mm256_fmadd_ps(bf16_load8(r3 + i), xv, a3);
    }
    float v0 = hsum8(a0), v1 = hsum8(a1), v2 = hsum8(a2), v3 = hsum8(a3);
    for (; i < n; ++i) {
        const float xv = x[i];
        auto f = [](uint16_t u) { uint32_t b = (uint32_t) u << 16; float r; memcpy(&r, &b, 4); return r; };
        v0 += f(r0[i]) * xv; v1 += f(r1[i]) * xv; v2 += f(r2[i]) * xv; v3 += f(r3[i]) * xv;
    }
    *s0 = v0; *s1 = v1; *s2 = v2; *s3 = v3;
}

}  // namespace bnk
