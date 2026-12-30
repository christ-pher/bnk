// GEMV v2: R-layout quant rows (dp4a) and float rows, LPR lanes per row, optional split-K.
#include <algorithm>
#include <cstdio>
#include <utility>
#include <cstdlib>
#include <mma.h>

#include "core/util.h"
#include "kernels/cutlass_opt.cuh"
#include "kernels/gemv.h"
#include "kernels/mma.cuh"
#include "kernels/qdot.cuh"
#include "kernels/rfmt.cuh"

namespace bnk {

// the output cell of (token t, row r): y, or the second output from row sp.r1 on
__device__ __forceinline__ float * gemv_out(const GemvSplit & sp, float * y, int64_t ldy, int t, int r) {
    return r < sp.r1 ? y + (int64_t) t * ldy + r
                     : r < sp.r2 ? sp.y2 + (int64_t) t * sp.ldy2 + (r - sp.r1) : sp.y3 + (int64_t) t * sp.ldy3 + (r - sp.r2);
}

static int sm_count2() {
    static int n = 0;
    if (!n) {
        int dev;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    }
    return n;
}

// ------------------------------------------------------------------------------ quant (R layout)
// Block: 8 warps. Without split-K each warp owns 32/LPR rows (LPR lanes per row) and blocks stride over
// row groups. With split-K (SK = 8) all 8 warps share the block's row group and split its sub-blocks.
template <int FMT, int NT, int LPR, bool SPLITK, bool SMEM, typename CutlassTag = cutlass_tag_t<NT == 2>>
__global__ void __launch_bounds__(256, 4) gemv_r_k(const uint8_t * __restrict__ W, size_t row_bytes, ROff o, int rows,
                                                int nsb, const int8_t * __restrict__ aq, const float * __restrict__ ad,
                                                const int16_t * __restrict__ asum, int64_t cols_pad, int T,
                                                float * __restrict__ y, int64_t ldy, int accumulate, GemvSplit sp) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int RPW = 32 / LPR;  // rows per warp
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int sub = lane % LPR, rsel = lane / LPR;
    const int64_t nb = cols_pad / 32;

    const int8_t * aq_s = aq;
    const float * ad_s = ad;
    const int16_t * as_s = asum;
    if constexpr (SMEM) {
        int8_t * q = (int8_t *) smem;
        float * d = (float *) (smem + (size_t) NT * cols_pad);
        int * sm2 = (int *) (d + NT * nb);
        const int nq16 = (int) (T * cols_pad / 16);
        for (int i = threadIdx.x; i < nq16; i += 256) ((int4 *) q)[i] = ((const int4 *) aq)[i];
        for (int i = threadIdx.x; i < T * nb; i += 256) d[i] = ad[i];
        if (RT<FMT>::HAS_MIN && asum)
            for (int i = threadIdx.x; i < T * nb; i += 256) sm2[i] = ((const int *) asum)[i];
        __syncthreads();
        aq_s = q;
        ad_s = d;
        if (asum) as_s = (const int16_t *) sm2;
    }
    __shared__ float red[SPLITK ? 8 : 1][32][NT];

    const int groups_per_block = SPLITK ? 1 : 8;  // row groups (of RPW rows) per block per step
    const int ngroups = (rows + RPW - 1) / RPW;
    for (int g0 = blockIdx.x * groups_per_block; g0 < ngroups; g0 += gridDim.x * groups_per_block) {
        const int grp = SPLITK ? g0 : g0 + warp;
        const int r = grp * RPW + rsel;
        const bool rok = grp < ngroups && r < rows;
        // the row's activation columns start (block-diagonal products: GemvSplit::grp_rows)
        const int64_t goff = sp.grp_rows > 0 && rok ? (int64_t) (r / sp.grp_rows) * sp.grp_cols : 0;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.f;
        if (rok) {
            const uint8_t * row = W + (size_t) r * row_bytes;
            int sb0 = sub, sb1 = nsb, step = LPR;
            if constexpr (SPLITK) {
                const int per = (nsb + 7) / 8;
                sb0 = warp * per + sub;
                sb1 = min(nsb, (warp + 1) * per);
            }
            for (int sb = sb0; sb < sb1; sb += step) {
                Unpacked u;
                RT<FMT>::unpack(row, o, sb, u);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < T) {
                        const int4 * ap = (const int4 *) (aq_s + t * cols_pad + goff + sb * 32);
                        const int4 a0 = ap[0], a1 = ap[1];
                        int i0 = __dp4a(u.w[0], a0.x, 0);
                        i0 = __dp4a(u.w[1], a0.y, i0);
                        i0 = __dp4a(u.w[2], a0.z, i0);
                        i0 = __dp4a(u.w[3], a0.w, i0);
                        float v;
                        if constexpr (FMT == QT_Q8_0 || FMT == QT_IQ4_NL || FMT == QT_MXFP4) {
                            i0 = __dp4a(u.w[4], a1.x, i0);
                            i0 = __dp4a(u.w[5], a1.y, i0);
                            i0 = __dp4a(u.w[6], a1.z, i0);
                            i0 = __dp4a(u.w[7], a1.w, i0);
                            v = u.d0 * (float) i0;
                        } else {
                            int i1 = __dp4a(u.w[4], a1.x, 0);
                            i1 = __dp4a(u.w[5], a1.y, i1);
                            i1 = __dp4a(u.w[6], a1.z, i1);
                            i1 = __dp4a(u.w[7], a1.w, i1);
                            v = u.d0 * (float) i0 + u.d1 * (float) i1;
                        }
                        if constexpr (RT<FMT>::HAS_MIN) {
                            int s0, s1;
                            if (as_s) {
                                const int pk = ((const int *) as_s)[t * nb + goff / 32 + sb];
                                s0 = (int) (int16_t) (pk & 0xffff);
                                s1 = pk >> 16;
                            } else {
                                s0 = __dp4a(a0.x, 0x01010101, 0);
                                s0 = __dp4a(a0.y, 0x01010101, s0);
                                s0 = __dp4a(a0.z, 0x01010101, s0);
                                s0 = __dp4a(a0.w, 0x01010101, s0);
                                s1 = __dp4a(a1.x, 0x01010101, 0);
                                s1 = __dp4a(a1.y, 0x01010101, s1);
                                s1 = __dp4a(a1.z, 0x01010101, s1);
                                s1 = __dp4a(a1.w, 0x01010101, s1);
                            }
                            v -= u.m0 * (float) s0 + u.m1 * (float) s1;
                        }
                        acc[t] += ad_s[t * nb + goff / 32 + sb] * v;
                    }
                }
            }
        }
        // reduce over the LPR lanes of a row
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int off = LPR / 2; off > 0; off >>= 1) acc[t] += __shfl_xor_sync(0xffffffff, acc[t], off);
        }
        if constexpr (SPLITK) {
            if (sub == 0) {
#pragma unroll
                for (int t = 0; t < NT; ++t) red[warp][rsel][t] = acc[t];
            }
            __syncthreads();
            if (warp == 0 && sub == 0 && rok) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < T) {
                        float s = 0.f;
#pragma unroll
                        for (int w = 0; w < 8; ++w) s += red[w][rsel][t];
                        float * yp = gemv_out(sp, y, ldy, t, r);
                        s *= sp.wscale;
                        *yp = accumulate ? *yp + s : s;
                    }
                }
            }
            __syncthreads();
        } else if (sub == 0 && rok) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    float * yp = gemv_out(sp, y, ldy, t, r);
                    const float v = acc[t] * sp.wscale;
                    *yp = accumulate ? *yp + v : v;
                }
            }
        }
    }
}

template <int FMT, int NT, int LPR, bool SPLITK>
static void launch_r2(const QMat & W, const ActQ8 & a, int T, float * y, int64_t ldy, bool acc, cudaStream_t s, GemvSplit sp) {
    const int nsb = (int) (W.cols / 32);
    constexpr int RPW = 32 / LPR;
    const int ngroups = (int) ((W.rows + RPW - 1) / RPW);
    const size_t smem = (size_t) NT * a.cols_pad + (size_t) NT * (a.cols_pad / 32) * 8;
    // static shared memory (the split-K reduction) plus this must stay under the 48 KiB default
    const size_t static_smem = SPLITK ? (size_t) 8 * 32 * NT * 4 : 0;
    static const bool no_smem = getenv("BNK_GEMV_NOSMEM") != nullptr;
    const bool use_smem = !no_smem && NT <= 4 && smem + static_smem <= 46 * 1024;
    int grid;
    if (SPLITK) grid = ngroups;
    else grid = std::min((ngroups + 7) / 8, sm_count2() * (use_smem ? 4 : 8));
    const ROff o{W.r_off[0], W.r_off[1], W.r_off[2], W.r_off[3], W.r_off[4]};
    const int accf = acc ? 1 : 0;
    if (use_smem)
        gemv_r_k<FMT, NT, LPR, SPLITK, true><<<grid, 256, smem, s>>>((const uint8_t *) W.data, W.row_bytes, o,
                                                                    (int) W.rows, nsb, a.q, a.d, a.s, a.cols_pad, T, y,
                                                                    ldy, accf, sp);
    else
        gemv_r_k<FMT, NT, LPR, SPLITK, false><<<grid, 256, 0, s>>>((const uint8_t *) W.data, W.row_bytes, o,
                                                                  (int) W.rows, nsb, a.q, a.d, a.s, a.cols_pad, T, y, ldy,
                                                                  accf, sp);
    check_launch("gemv_r");
}

template <int NT>
static void launch_r1(const QMat & W, const ActQ8 & a, int T, float * y, int64_t ldy, bool acc, cudaStream_t s, GemvSplit sp) {
    const int nsb = (int) (W.cols / 32);
    // few rows and a long K: split K across the 8 warps of a block
    const bool splitk = W.rows * 8 < (int64_t) sm_count2() * 64 && nsb >= 64;
    auto f = [&]<int FMT>() {
        if (splitk) launch_r2<FMT, NT, 32, true>(W, a, T, y, ldy, acc, s, sp);
        else if (nsb >= 24) launch_r2<FMT, NT, 32, false>(W, a, T, y, ldy, acc, s, sp);
        else if (nsb >= 12) launch_r2<FMT, NT, 16, false>(W, a, T, y, ldy, acc, s, sp);
        else if (nsb >= 6) launch_r2<FMT, NT, 8, false>(W, a, T, y, ldy, acc, s, sp);
        else launch_r2<FMT, NT, 4, false>(W, a, T, y, ldy, acc, s, sp);
    };
    BNK_DISPATCH_R(W.type, f);
}

// ------------------------------------------------------------------------------ quant (R layout), tensor cores
// Several tokens: the dp4a kernel above repeats the dot product (and its scale arithmetic) per token, so at 8 tokens
// it is bound by instruction issue (~25% of HBM bandwidth). Here a thread unpacks a row's sub-block once (the same
// RT<FMT>::unpack), turns it into fp16 weights (d * q - m) in registers and feeds them straight to the tensor cores:
// mma.m8n8k4 (sm_70) takes, per thread of a quad pair, 4 consecutive weights of one of 8 rows (A) and 4 activations
// of one of 8 tokens (B), fp32 accumulators. A warp owns 8 rows; its 4 quad pairs take 4 consecutive sub-blocks
// (the loads of a row stay contiguous) and add up at the end. The warps of a block split K and add up through
// shared memory, in a fixed order (deterministic, and a token's result does not depend on the other tokens).

// FMT: an R-layout quant format, or QT_F16 (plain fp16 rows: no unpacking). XF: the activations as fp32 (x, ldx),
// converted on the way; else fp16 (the fp16 copy quantize_act writes). RG row groups of 8 rows per warp share each
// activation load (RG = 2: half the activation traffic, which was ~2.5x the weight bytes). KS warps split a row
// block's K (1, 2, 4 or 8); a block holds 8 / KS row blocks of 8 * RG rows.
// NTG token groups of 8 (2: windows of 9-16 tokens): each unpacked weight fragment feeds NTG mma calls.
template <int FMT, bool XF, int RG, int NTG, int U = 1, bool CO = false,
          typename CutlassTag = cutlass_tag_t<FMT == QT_F16 && !XF && NTG == 1 && U == 1 && !CO>>
__global__ void __launch_bounds__(256) gemv_mma_k(const uint8_t * __restrict__ W, size_t row_bytes, ROff o, int rows,
                                                  int nsb, const void * __restrict__ xv_, int64_t ldx, int T,
                                                  float * __restrict__ y, int64_t ldy, int accumulate, int ks,
                                                  GemvSplit sp) {
    __shared__ float part[8][64 * RG * NTG];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int grp = blockIdx.x * (8 / ks) + warp / ks, kp = warp % ks;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);   // quad pair; row / token within it
    const uint8_t * rowp[RG];
#pragma unroll
    for (int g = 0; g < RG; ++g) rowp[g] = W + (size_t) min(grp * 8 * RG + g * 8 + j, rows - 1) * row_bytes;
    const int per = (nsb + ks - 1) / ks, sb0 = kp * per, sb1 = min(nsb, sb0 + per);
    // the warp's rows' activation columns start (block-diagonal products: GemvSplit::grp_rows, a multiple of 8 RG)
    const int64_t goff = sp.grp_rows > 0 ? (int64_t) (min(grp * 8 * RG, rows - 1) / sp.grp_rows) * sp.grp_cols : 0;
    float c[RG][NTG][8], c2[RG][NTG][8];   // c2: odd k steps when CO (two independent mma chains)
#pragma unroll
    for (int g = 0; g < RG; ++g)
#pragma unroll
        for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
            for (int i = 0; i < 8; ++i) c[g][tg][i] = c2[g][tg][i] = 0.f;
    // U steps of 4 sub-blocks at a time: every load of the U steps is issued before their mma calls (a warp's
    // whole share is often 1-2 steps: one load in flight at a time left HBM idle between the steps)
    for (int s = sb0; s < sb1; s += 4 * U) {
        uint32_t xw[U][NTG][16];   // token (8 tg + j)'s 32 activations of a sub-block, fp16
        uint32_t w[U][RG][16];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if constexpr (FMT == QT_F16 && CO) {
                // coalesced fp16: piece i of the thread is 8 columns (16 B) of sub-block s + 4u + i, at qp * 8: the 4
                // quad pairs read a row's 64 contiguous bytes per load (the order of k within a dot product is free;
                // the activations take the same columns)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int sbi = s + 4 * u + i;
                    const bool oki = sbi < sb1;
                    const int64_t col = (int64_t) sbi * 32 + qp * 8;
#pragma unroll
                    for (int tg = 0; tg < NTG; ++tg) {
                        const int tj = 8 * tg + j;
                        if (!oki || tj >= T) {
                            xw[u][tg][4 * i] = xw[u][tg][4 * i + 1] = xw[u][tg][4 * i + 2] = xw[u][tg][4 * i + 3] = 0;
                        } else if constexpr (XF) {
                            const float4 * xp = (const float4 *) ((const float *) xv_ + (int64_t) tj * ldx + goff + col);
                            const float4 f0 = __ldg(xp), f1 = __ldg(xp + 1);
                            xw[u][tg][4 * i] = h2u(__floats2half2_rn(sat_h(f0.x), sat_h(f0.y)));
                            xw[u][tg][4 * i + 1] = h2u(__floats2half2_rn(sat_h(f0.z), sat_h(f0.w)));
                            xw[u][tg][4 * i + 2] = h2u(__floats2half2_rn(sat_h(f1.x), sat_h(f1.y)));
                            xw[u][tg][4 * i + 3] = h2u(__floats2half2_rn(sat_h(f1.z), sat_h(f1.w)));
                        } else {
                            *(uint4 *) &xw[u][tg][4 * i] = __ldg((const uint4 *) ((const half *) xv_ + (int64_t) tj * ldx + goff + col));
                        }
                    }
#pragma unroll
                    for (int g = 0; g < RG; ++g) {
                        if (oki) *(uint4 *) &w[u][g][4 * i] = __ldg((const uint4 *) (rowp[g] + col * 2));
                        else w[u][g][4 * i] = w[u][g][4 * i + 1] = w[u][g][4 * i + 2] = w[u][g][4 * i + 3] = 0;
                    }
                }
                continue;
            }
            const int sb = s + 4 * u + qp;
            const bool ok = sb < sb1;
#pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const int tj = 8 * tg + j;
                if (!ok || tj >= T) {   // past K, or a token past the window (its column is not stored): zeros, no loads
#pragma unroll
                    for (int i = 0; i < 16; ++i) xw[u][tg][i] = 0;
                } else if constexpr (XF) {
                    const float4 * xp = (const float4 *) ((const float *) xv_ + (int64_t) tj * ldx + goff + (int64_t) sb * 32);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float4 f = __ldg(xp + i);
                        xw[u][tg][2 * i] = h2u(__floats2half2_rn(sat_h(f.x), sat_h(f.y)));
                        xw[u][tg][2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z), sat_h(f.w)));
                    }
                } else {
                    const uint4 * xp = (const uint4 *) ((const half *) xv_ + (int64_t) tj * ldx + goff + (int64_t) sb * 32);
#pragma unroll
                    for (int i = 0; i < 4; ++i) ((uint4 *) xw[u][tg])[i] = __ldg(xp + i);
                }
            }
#pragma unroll
            for (int g = 0; g < RG; ++g) {
                if (ok) mma_weights<FMT>(rowp[g], o, sb, w[u][g]);
                else
#pragma unroll
                    for (int i = 0; i < 16; ++i) w[u][g][i] = 0;
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int g = 0; g < RG; ++g)
#pragma unroll
                for (int kk = 0; kk < 8; ++kk)
#pragma unroll
                    for (int tg = 0; tg < NTG; ++tg)
                        mma884(CO && (kk & 1) ? c2[g][tg] : c[g][tg], w[u][g][2 * kk], w[u][g][2 * kk + 1],
                               xw[u][tg][2 * kk], xw[u][tg][2 * kk + 1]);
    }
    if constexpr (CO)
#pragma unroll
        for (int g = 0; g < RG; ++g)
#pragma unroll
            for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
                for (int i = 0; i < 8; ++i) c[g][tg][i] += c2[g][tg][i];
    // the 4 quad pairs hold partial sums of the same tiles in the same registers
#pragma unroll
    for (int g = 0; g < RG; ++g)
#pragma unroll
        for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                c[g][tg][i] += __shfl_xor_sync(0xffffffff, c[g][tg][i], 4);
                c[g][tg][i] += __shfl_xor_sync(0xffffffff, c[g][tg][i], 8);
            }
    if (qp == 0) {
#pragma unroll
        for (int g = 0; g < RG; ++g)
#pragma unroll
            for (int tg = 0; tg < NTG; ++tg)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rr = (lane & 1) + (i & 2) + ((lane >> 4) << 2), t = 8 * tg + (i & 4) + (lane & 2) + (i & 1);
                    part[warp][t * 8 * RG + g * 8 + rr] = c[g][tg][i];
                }
    }
    __syncthreads();
    // each row block's K parts added in a fixed order (deterministic)
    constexpr int E = 64 * RG * NTG;   // (token, row) pairs per row block
    for (int idx = threadIdx.x; idx < (8 / ks) * E; idx += 256) {
        const int gg = idx / E, e = idx % E;
        const int t = e / (8 * RG), rr = (blockIdx.x * (8 / ks) + gg) * 8 * RG + e % (8 * RG);
        if (t < T && rr < rows) {
            float v = 0.f;
            for (int w = 0; w < ks; ++w) v += part[gg * ks + w][e];
            v *= sp.wscale;
            float * yp = gemv_out(sp, y, ldy, t, rr);
            *yp = accumulate ? *yp + v : v;
        }
    }
}

// K-splitting warps per row group: ~8 sub-blocks or more each, up to 8
// Prefer a split whose share per warp is a multiple of 4 (the quad pairs take 4 sub-blocks per step; 80 sub-blocks
// over 8 warps left half the quad pairs idle in each warp's last step): 80 -> 4 warps (attn_q 45.5 -> 39.9 us at 5
// tokens), 192 -> 8. BNK_GEMV_MMA_KS overrides.
static int mma_ks(int nsb) {
    static const int env = getenv("BNK_GEMV_MMA_KS") ? atoi(getenv("BNK_GEMV_MMA_KS")) : 0;
    if (env) return env;
    // BNK_GEMV_MMA_KS_EVEN=1: the share per warp a multiple of 4 sub-blocks first (the rule before 2026-10-20; more
    // warps in flight measured faster since: 8 rows, Q8_0 and NVFP4 27B forwards -4-5%)
    static const bool even = getenv("BNK_GEMV_MMA_KS_EVEN") && atoi(getenv("BNK_GEMV_MMA_KS_EVEN"));
    if (even)
        for (int ks = 8; ks >= 2; ks >>= 1)
            if (nsb >= ks * 8 && nsb % (4 * ks) == 0) return ks;
    // nsb=72 (e.g. DeepSeek ffn_down_shexp 5120x2304): KS=8 gives per=9 (9%4=1 -> 25% wasted tail mmas),
    // whereas KS=2 gives per=36 (36%4=0) and runs +17% faster (27.2 -> 23.2 us) on Volta.
    if (nsb == 72) return 2;
    int ks = 8;
    while (ks > 1 && nsb < ks * 8) ks >>= 1;
    return ks;
}

template <int FMT, bool XF>
static void launch_mma_k(const QMat & W, const void * x, int64_t ldx, int T, float * y, int64_t ldy, bool acc,
                         cudaStream_t s, GemvSplit sp = {}) {
    const int nsb = (int) (W.cols / 32), ks = mma_ks(nsb);
    // BNK_GEMV_MMA_RG=2: 16 rows per warp (half the activation loads; measured no faster on a V100, so off)
    // fp16 weights on fp16 activations: 16 rows a warp from K = 2048 on (half the activation loads, which bound
    // this case: 8192 x 2048 at 3-8 rows 48 -> 42 us, 2048 x 4096 27 -> 21 us); BNK_GEMV_MMA_RG=1 / 2 forces
    static const int rg_env = getenv("BNK_GEMV_MMA_RG") ? atoi(getenv("BNK_GEMV_MMA_RG")) : 0;
    const int rg = rg_env == 2 ? (W.rows >= 2048 ? 2 : 1)
                 : rg_env == 1 ? 1
                 : FMT == QT_F16 && !XF && nsb >= 64 && W.rows >= 2048 ? 2 : 1;
    const int groups = (int) ((W.rows + 8 * rg - 1) / (8 * rg)), per_block = 8 / ks;
    const ROff o{W.r_off[0], W.r_off[1], W.r_off[2], W.r_off[3], W.r_off[4]};
    // BNK_GEMV_MMA_U: steps of loads issued together (default 1: 64 regs = 4 blocks/SM on V100; U=2 halves occupancy)
    static const int u_env = getenv("BNK_GEMV_MMA_U") ? atoi(getenv("BNK_GEMV_MMA_U")) : 0;
    const int u = (FMT == QT_F16 && T <= 8) ? (u_env ? u_env : 1)
                : (FMT == QT_Q8_0 && T <= 8 && rg == 1) ? (u_env ? u_env : 1) : 1;
    // BNK_GEMV_MMA_CO=1: fp16 weights read coalesced (a row's 4 quad pairs on 64 contiguous bytes)
    static const bool co_env = getenv("BNK_GEMV_MMA_CO") && atoi(getenv("BNK_GEMV_MMA_CO"));
    const bool co = FMT == QT_F16 && co_env;
    auto k = T > 8 ? (co ? (rg == 2 ? gemv_mma_k<FMT, XF, 2, 2, 1, true> : gemv_mma_k<FMT, XF, 1, 2, 1, true>)
                         : (rg == 2 ? gemv_mma_k<FMT, XF, 2, 2> : gemv_mma_k<FMT, XF, 1, 2>))
           : co ? (u >= 2 ? (rg == 2 ? gemv_mma_k<FMT, XF, 2, 1, 2, true> : gemv_mma_k<FMT, XF, 1, 1, 2, true>)
                          : (rg == 2 ? gemv_mma_k<FMT, XF, 2, 1, 1, true> : gemv_mma_k<FMT, XF, 1, 1, 1, true>))
           : u >= 4 ? (rg == 2 ? gemv_mma_k<FMT, XF, 2, 1, 4> : gemv_mma_k<FMT, XF, 1, 1, 4>)
           : u == 2 ? (rg == 2 ? gemv_mma_k<FMT, XF, 2, 1, 2> : gemv_mma_k<FMT, XF, 1, 1, 2>)
                    : (rg == 2 ? gemv_mma_k<FMT, XF, 2, 1> : gemv_mma_k<FMT, XF, 1, 1>);
    k<<<(groups + per_block - 1) / per_block, 256, 0, s>>>((const uint8_t *) W.data, W.row_bytes, o, (int) W.rows, nsb,
                                                           x, ldx, T, y, ldy, acc ? 1 : 0, ks, sp);
    check_launch("gemv_mma");
}

static void launch_mma(const QMat & W, const ActQ8 & a, int T, float * y, int64_t ldy, bool acc, cudaStream_t s, GemvSplit sp) {
    auto f = [&]<int FMT>() { launch_mma_k<FMT, false>(W, a.h, a.cols_pad, T, y, ldy, acc, s, sp); };
    BNK_DISPATCH_R(W.type, f);
}

// from this many tokens on, the tensor-core kernel (when the activations have their fp16 copy); BNK_GEMV_MMA_MIN
static int mma_min_tokens() {
    // BNK_EXACT=1: every window on the tensor cores, so a token's result never depends on how many rows share its
    // window (batched / two-lane decoding then equal decoding alone, token for token)
    static const int n = getenv("BNK_GEMV_MMA_MIN") ? atoi(getenv("BNK_GEMV_MMA_MIN"))
                         : getenv("BNK_EXACT") && atoi(getenv("BNK_EXACT")) ? 1 : 4;
    return n;
}

// an F16 matrix given only the quantized activations (their fp16 copy, a.h): the tensor-core kernel
void gemv_f16_act(const QMat & W, const ActQ8 & a, int T, float * y, int64_t ldy, bool accumulate, cudaStream_t s,
                  GemvSplit sp) {
    sp.wscale = W.scale;
    launch_mma_k<QT_F16, false>(W, a.h, a.cols_pad, T, y, ldy, accumulate, s, sp);
}

void gemv_r(const QMat & W, const ActQ8 & a, int T, float * y, int64_t ldy, bool accumulate, cudaStream_t s, GemvSplit sp) {
    sp.wscale = W.scale;
    const int mm = sp.mma_min > 0 ? sp.mma_min : mma_min_tokens();
    if (a.h && T >= mm && mm > 0) return launch_mma(W, a, T, y, ldy, accumulate, s, sp);
    if (T > 8) {   // the dp4a kernels hold at most 8 tokens: two calls (the weights read twice)
        gemv_r(W, a, 8, y, ldy, accumulate, s, sp);
        gemv_r(W, act_rows(a, 8), T - 8, y + 8 * ldy, ldy, accumulate, s, split_rows(sp, 8));
        return;
    }
    if (T == 1) launch_r1<1>(W, a, T, y, ldy, accumulate, s, sp);
    else if (T == 2) launch_r1<2>(W, a, T, y, ldy, accumulate, s, sp);
    else if (T <= 4) launch_r1<4>(W, a, T, y, ldy, accumulate, s, sp);
    else launch_r1<8>(W, a, T, y, ldy, accumulate, s, sp);
}

// ------------------------------------------------------------------------------ float rows
template <int FMT>
__device__ __forceinline__ void loadf8(const uint8_t * row, int64_t i, float (&w)[8]) {
    if constexpr (FMT == QT_F32) {
        const float4 * p = (const float4 *) (row + i * 4);
        const float4 a = __ldg(p), b = __ldg(p + 1);
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
    } else if constexpr (FMT == QT_F16) {
        const uint4 v = __ldg((const uint4 *) (row + i * 2));
        const __half2 * h = (const __half2 *) &v;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(h[k]);
            w[2 * k] = f.x;
            w[2 * k + 1] = f.y;
        }
    } else {
        const uint4 v = __ldg((const uint4 *) (row + i * 2));
        const uint32_t * u = (const uint32_t *) &v;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[2 * k] = __uint_as_float(u[k] << 16);
            w[2 * k + 1] = __uint_as_float(u[k] & 0xffff0000u);
        }
    }
}

// chunks of 8 elements; LPR lanes per row; optional split-K over the block's 8 warps
template <int FMT, int NT, int LPR, bool SPLITK>
__global__ void __launch_bounds__(256) gemv_f_k(const uint8_t * __restrict__ W, size_t row_bytes, int rows,
                                                int nch, const float * __restrict__ x, int64_t ldx, int T,
                                                float * __restrict__ y, int64_t ldy, int accumulate, GemvSplit sp) {
    constexpr int RPW = 32 / LPR;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int sub = lane % LPR, rsel = lane / LPR;
    __shared__ float red[SPLITK ? 8 : 1][32][NT];
    const int groups_per_block = SPLITK ? 1 : 8;
    const int ngroups = (rows + RPW - 1) / RPW;
    for (int g0 = blockIdx.x * groups_per_block; g0 < ngroups; g0 += gridDim.x * groups_per_block) {
        const int grp = SPLITK ? g0 : g0 + warp;
        const int r = grp * RPW + rsel;
        const bool rok = grp < ngroups && r < rows;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.f;
        if (rok) {
            const uint8_t * row = W + (size_t) r * row_bytes;
            int c0 = sub, c1 = nch;
            if constexpr (SPLITK) {
                const int per = (nch + 7) / 8;
                c0 = warp * per + sub;
                c1 = min(nch, (warp + 1) * per);
            }
#pragma unroll 4
            for (int c = c0; c < c1; c += LPR) {
                float w[8];
                loadf8<FMT>(row, (int64_t) c * 8, w);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < T) {
                        const float4 * xp = (const float4 *) (x + t * ldx + (int64_t) c * 8);
                        const float4 a = __ldg(xp), b = __ldg(xp + 1);
                        acc[t] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y +
                                  w[6] * b.z + w[7] * b.w;
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int off = LPR / 2; off > 0; off >>= 1) acc[t] += __shfl_xor_sync(0xffffffff, acc[t], off);
        }
        if constexpr (SPLITK) {
            if (sub == 0) {
#pragma unroll
                for (int t = 0; t < NT; ++t) red[warp][rsel][t] = acc[t];
            }
            __syncthreads();
            if (warp == 0 && sub == 0 && rok) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < T) {
                        float s = 0.f;
#pragma unroll
                        for (int w = 0; w < 8; ++w) s += red[w][rsel][t];
                        float * yp = gemv_out(sp, y, ldy, t, r);
                        s *= sp.wscale;
                        *yp = accumulate ? *yp + s : s;
                    }
                }
            }
            __syncthreads();
        } else if (sub == 0 && rok) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    float * yp = gemv_out(sp, y, ldy, t, r);
                    const float v = acc[t] * sp.wscale;
                    *yp = accumulate ? *yp + v : v;
                }
            }
        }
    }
}

// Float-row GEMV, v2: each warp computes R rows at once (one activation load serves R rows; R independent weight
// loads in flight a lane), and KS warps of the block split the columns of one row group (small matrices still fill
// the GPU). A block is 8 warps: 8 / KS row groups of R rows. fp32 accumulation, as gemv_f_k.
template <int FMT, int NT, int R, int KS>
__global__ void __launch_bounds__(256) gemv_fx_k(const uint8_t * __restrict__ W, size_t row_bytes, int rows,
                                                 int nch, const float * __restrict__ x, int64_t ldx, int T,
                                                 float * __restrict__ y, int64_t ldy, int accumulate, GemvSplit sp) {
    constexpr int RG = 8 / KS;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rg = warp / KS, ks = warp % KS;
    const int r0 = (blockIdx.x * RG + rg) * R;
    __shared__ float red[KS > 1 ? 8 : 1][R][NT];
    float acc[R][NT];
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[j][t] = 0.f;
    const int per = (nch + KS - 1) / KS;
    const int c_beg = ks * per, c_end = min(nch, c_beg + per);
    const uint8_t * rowp[R];
#pragma unroll
    for (int j = 0; j < R; ++j) rowp[j] = W + (size_t) min(r0 + j, rows - 1) * row_bytes;   // clamped: never stored
    if (r0 < rows) {
#pragma unroll 2
        for (int c = c_beg + lane; c < c_end; c += 32) {
            float w[R][8];
#pragma unroll
            for (int j = 0; j < R; ++j) loadf8<FMT>(rowp[j], (int64_t) c * 8, w[j]);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    const float4 * xp = (const float4 *) (x + t * ldx + (int64_t) c * 8);
                    const float4 a = __ldg(xp), b = __ldg(xp + 1);
#pragma unroll
                    for (int j = 0; j < R; ++j)
                        acc[j][t] += w[j][0] * a.x + w[j][1] * a.y + w[j][2] * a.z + w[j][3] * a.w + w[j][4] * b.x +
                                     w[j][5] * b.y + w[j][6] * b.z + w[j][7] * b.w;
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[j][t] += __shfl_xor_sync(0xffffffff, acc[j][t], off);
    if constexpr (KS > 1) {
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < R; ++j)
#pragma unroll
                for (int t = 0; t < NT; ++t) red[warp][j][t] = acc[j][t];
        }
        __syncthreads();
        // thread i: output (row group, j, t) = i
        const int i = threadIdx.x;
        if (i < RG * R * NT) {
            const int g = i / (R * NT), j = (i / NT) % R, t = i % NT;
            const int r = (blockIdx.x * RG + g) * R + j;
            if (t < T && r < rows) {
                float v = 0.f;
#pragma unroll
                for (int k = 0; k < KS; ++k) v += red[g * KS + k][j][t];
                float * yp = gemv_out(sp, y, ldy, t, r);
                v *= sp.wscale;
                *yp = accumulate ? *yp + v : v;
            }
        }
    } else if (lane == 0) {
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int r = r0 + j;
            if (r >= rows) break;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    float * yp = gemv_out(sp, y, ldy, t, r);
                    const float v = acc[j][t] * sp.wscale;
                    *yp = accumulate ? *yp + v : v;
                }
            }
        }
    }
}

template <int FMT, int NT, int R, int KS>
static void launch_fx(const QMat & W, const float * x, int64_t ldx, int T, float * y, int64_t ldy, bool acc,
                      cudaStream_t s, GemvSplit sp) {
    const int nch = (int) (W.cols / 8);
    constexpr int rows_per_block = (8 / KS) * R;
    const int grid = (int) ((W.rows + rows_per_block - 1) / rows_per_block);
    gemv_fx_k<FMT, NT, R, KS><<<grid, 256, 0, s>>>((const uint8_t *) W.data, W.row_bytes, (int) W.rows, nch, x, ldx,
                                                    T, y, ldy, acc ? 1 : 0, sp);
    check_launch("gemv_fx");
}

// (R, KS) for a float-row GEMV of this shape; {0, 0}: the v1 kernel. BNK_GEMVF_V2="R,KS" forces one (experiments).
static std::pair<int, int> fx_shape(const QMat & W, int T) {
    static const char * f = getenv("BNK_GEMVF_V2");
    if (f) {
        int r = 0, k = 0;
        if (sscanf(f, "%d,%d", &r, &k) == 2) return {r, k};
    }
    static const bool off = getenv("BNK_GEMVF_V2_OFF") != nullptr;   // the v1 kernel only (A/B)
    if (off) return {0, 0};
    // measured on a V100 with cold L2 (tests/bench_gemv BENCH_COLD=1, Qwen4-35B-A3B's F16 matrices); see
    // bench/qwen4/PLAN.md E2
    const int64_t nch = W.cols / 8;
    if (T == 1) {
        if (nch >= 256) {
            if (W.rows <= 256) return {1, 8};   // small-row F32 projections (e.g. GDP db [96, 3072]): 96 blocks vs 48
            return W.rows >= 2048 ? std::pair<int, int>{1, 8} : std::pair<int, int>{1, 4};
        }
        return {0, 0};   // short rows: v1 (one warp a row) is as fast
    }
    if (nch >= 256) {
        if (W.rows <= 256) return {1, 8};    // e.g. GDP db [96, 3072]: 96 blocks vs 24 (4x SM utilization)
        if (W.rows <= 1024) return {1, 4};   // e.g. MoE router [512, 3072]: 256 blocks & per=96=3*32 (0 idle lanes)
        return W.rows >= 4096 ? std::pair<int, int>{4, 4} : std::pair<int, int>{4, 8};
    }
    if (nch >= 64) return {4, 2};
    return {2, 1};
}

template <int FMT, int NT>
static bool launch_fx_any(const QMat & W, const float * x, int64_t ldx, int T, float * y, int64_t ldy, bool acc,
                          cudaStream_t s, GemvSplit sp) {
    if (W.cols % 8 != 0) return false;
    const auto [r, k] = fx_shape(W, T);
#define BNK_FX(RR, KK) if (r == RR && k == KK) { launch_fx<FMT, NT, RR, KK>(W, x, ldx, T, y, ldy, acc, s, sp); return true; }
    BNK_FX(1, 1) BNK_FX(1, 2) BNK_FX(1, 4) BNK_FX(1, 8)
    BNK_FX(2, 1) BNK_FX(2, 2) BNK_FX(2, 4) BNK_FX(2, 8)
    BNK_FX(4, 1) BNK_FX(4, 2) BNK_FX(4, 4) BNK_FX(4, 8)
#undef BNK_FX
    return false;
}

template <int FMT, int NT, int LPR, bool SPLITK>
static void launch_f2(const QMat & W, const float * x, int64_t ldx, int T, float * y, int64_t ldy, bool acc,
                      cudaStream_t s, GemvSplit sp) {
    const int nch = (int) (W.cols / 8);
    constexpr int RPW = 32 / LPR;
    const int ngroups = (int) ((W.rows + RPW - 1) / RPW);
    const int grid = SPLITK ? ngroups : std::min((ngroups + 7) / 8, sm_count2() * 8);
    gemv_f_k<FMT, NT, LPR, SPLITK><<<grid, 256, 0, s>>>((const uint8_t *) W.data, W.row_bytes, (int) W.rows, nch, x,
                                                        ldx, T, y, ldy, acc ? 1 : 0, sp);
    check_launch("gemv_f");
}

template <int FMT, int NT>
static void launch_f1(const QMat & W, const float * x, int64_t ldx, int T, float * y, int64_t ldy, bool acc,
                      cudaStream_t s, GemvSplit sp) {
    if constexpr (FMT == QT_F16 || FMT == QT_F32) {
        if (launch_fx_any<FMT, NT>(W, x, ldx, T, y, ldy, acc, s, sp)) return;
    }
    const int nch = (int) (W.cols / 8);
    // BNK_GEMVF_LPR=32|8|4 / BNK_GEMVF_SPLITK=0|1: force a variant (kernel experiments)
    static const int force_lpr = getenv("BNK_GEMVF_LPR") ? atoi(getenv("BNK_GEMVF_LPR")) : 0;
    static const int force_sk = getenv("BNK_GEMVF_SPLITK") ? atoi(getenv("BNK_GEMVF_SPLITK")) : -1;
    if (force_sk == 1 && nch >= 64) return launch_f2<FMT, NT, 32, true>(W, x, ldx, T, y, ldy, acc, s, sp);
    if (force_lpr == 32) return launch_f2<FMT, NT, 32, false>(W, x, ldx, T, y, ldy, acc, s, sp);
    if (force_lpr == 8 && nch % 8 == 0) return launch_f2<FMT, NT, 8, false>(W, x, ldx, T, y, ldy, acc, s, sp);
    if (force_lpr == 4 && nch % 4 == 0) return launch_f2<FMT, NT, 4, false>(W, x, ldx, T, y, ldy, acc, s, sp);
    const bool splitk = force_sk != 0 && W.rows * 8 < (int64_t) sm_count2() * 64 && nch >= 256;
    if (splitk) launch_f2<FMT, NT, 32, true>(W, x, ldx, T, y, ldy, acc, s, sp);
    else if (nch >= 96 || nch % 32 == 0) launch_f2<FMT, NT, 32, false>(W, x, ldx, T, y, ldy, acc, s, sp);
    else if (nch % 8 == 0 || nch >= 48) launch_f2<FMT, NT, 8, false>(W, x, ldx, T, y, ldy, acc, s, sp);
    else launch_f2<FMT, NT, 4, false>(W, x, ldx, T, y, ldy, acc, s, sp);
}

template <int NT>
static void launch_f0(const QMat & W, const float * x, int64_t ldx, int T, float * y, int64_t ldy, bool acc,
                      cudaStream_t s, GemvSplit sp) {
    switch (W.type) {
        case QT_F32: launch_f1<QT_F32, NT>(W, x, ldx, T, y, ldy, acc, s, sp); break;
        case QT_F16: launch_f1<QT_F16, NT>(W, x, ldx, T, y, ldy, acc, s, sp); break;
        case QT_BF16: launch_f1<QT_BF16, NT>(W, x, ldx, T, y, ldy, acc, s, sp); break;
        default: bnk_unsupported_format(W.type);
    }
}

void gemv_float2(const QMat & W, const float * x, int64_t ldx, int T, float * y, int64_t ldy, bool accumulate,
                 cudaStream_t s, GemvSplit sp) {
    // fp16 rows, several tokens: the tensor cores (x read as fp32 and converted)
    // (not tiny matrices: a few row groups cannot fill the GPU)
    if (W.type == QT_F16 && W.rows >= 256 && W.cols % 32 == 0 && ldx % 4 == 0 && T >= mma_min_tokens() &&
        mma_min_tokens() > 0)
        return launch_mma_k<QT_F16, true>(W, x, ldx, T, y, ldy, accumulate, s, sp);
    if (T > 8) {   // as gemv_r
        gemv_float2(W, x, ldx, 8, y, ldy, accumulate, s, sp);
        gemv_float2(W, x + 8 * ldx, ldx, T - 8, y + 8 * ldy, ldy, accumulate, s, split_rows(sp, 8));
        return;
    }
    if (T == 1) launch_f0<1>(W, x, ldx, T, y, ldy, accumulate, s, sp);
    else if (T == 2) launch_f0<2>(W, x, ldx, T, y, ldy, accumulate, s, sp);
    else if (T <= 4) launch_f0<4>(W, x, ldx, T, y, ldy, accumulate, s, sp);
    else launch_f0<8>(W, x, ldx, T, y, ldy, accumulate, s, sp);
}

}  // namespace bnk
