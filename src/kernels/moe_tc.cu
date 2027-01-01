// Prompt-path routed experts on the tensor cores: every token routed to an expert against the expert's quantized
// rows, the weights unpacked once per 64-token tile straight into fp16 A fragments. No fp16 copy of the expert goes
// through HBM and no per-expert cuBLAS kernel runs: one launch covers every (expert, token tile, row tile) of the
// layer. The product is mma.m8n8k4 as in the decode GEMV (mma.cuh): a warp owns 8 rows of each of its two row
// groups, its 4 quad pairs take 4 consecutive sub-blocks of K and add up at the end; the tile's activations are
// staged in shared memory per K step and read as B fragments.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "kernels/mma.cuh"
#include "kernels/moe.h"
#include "kernels/qdot.cuh"
#include "kernels/rfmt.cuh"

namespace bnk {

__device__ float g_tc_limit = 0.f;   // SwiGLU clamp (DeepSeek-V4), 0 = none
// SITU in place of SiLU (Inkling 2): beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb); beta 0 = SiLU
__device__ float g_tc_situ_beta = 0.f, g_tc_situ_lb = 0.f;


constexpr int kTcK = 128;         // K per step: 4 sub-blocks, one per quad pair
constexpr int kTcLd = kTcK + 8;   // shared-memory row stride (halfs): 8 tokens' 16-byte reads hit 8 different banks
// 8 warps per block, one block per SM (the gate/up kernel takes 255 registers). 4 warps and two blocks per SM
// measured slower (every block fills its own copy of the activation tile: twice the L2 traffic per row).
constexpr int kTcWarps = 8, kTcThreads = 32 * kTcWarps;
constexpr int kTcRows = 8 * kTcWarps;   // rows per row group of a block

// a row's sub-block as A fragments: R-layout rows (tables in shared memory when the format has them) or ggml rows
template <int FMT, bool RL>
__device__ __forceinline__ void tc_weights(const uint8_t * row, const ROff & o, int sb, uint32_t (&w)[16]) {
    if constexpr (FMT == QT_BF16) {
        const uint4 * wp = (const uint4 *) (row + (size_t) sb * 64);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = __ldg(wp + i);
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float f0 = __uint_as_float(u[j] << 16);
                const float f1 = __uint_as_float(u[j] & 0xFFFF0000u);
                w[4 * i + j] = h2u(__floats2half2_rn(sat_h(f0), sat_h(f1)));
            }
        }
    } else if constexpr (FMT == QT_MXFP4 && RL) {
        const uint4 q = __ldg((const uint4 *) (row + o.a + 16 * sb));
        const uint32_t e = (uint32_t) __ldg(row + o.b + sb);
        mma_weights_mxfp4_raw(q, e, w);
    } else {
        Unpacked u;
        if constexpr (RL) {
            unpack_sm<FMT>(row, o, sb, u);
            mma_weights_u<RT<FMT>::HAS_MIN>(u, w);
        } else {
            unpack_sub<FMT>(row, sb, u);
            mma_weights_u<QTraits<FMT>::HAS_MIN>(u, w);
        }
    }
}

// Bytes per sub-block of an R-layout row's two big fields (the codes, and the high bits / signs / scales that come
// next), to prefetch the next step's sub-block into L1 while the current step's products run. The remaining
// fields are 1-2 bytes per sub-block and sit in lines already touched.
template <int FMT> struct RFields { static constexpr int A = 16, B = 2; };
template <> struct RFields<QT_Q5_K> { static constexpr int A = 16, B = 4; };
template <> struct RFields<QT_Q6_K> { static constexpr int A = 16, B = 8; };
template <> struct RFields<QT_Q8_0> { static constexpr int A = 32, B = 2; };
template <> struct RFields<QT_IQ4_XS> { static constexpr int A = 16, B = 1; };
template <> struct RFields<QT_MXFP4> { static constexpr int A = 16, B = 1; };
template <> struct RFields<QT_IQ2_S> { static constexpr int A = 4, B = 4; };
template <> struct RFields<QT_IQ2_XXS> { static constexpr int A = 4, B = 4; };
template <> struct RFields<QT_IQ2_XS> { static constexpr int A = 8, B = 1; };
template <> struct RFields<QT_IQ3_XXS> { static constexpr int A = 8, B = 4; };
template <> struct RFields<QT_IQ3_S> { static constexpr int A = 8, B = 4; };
template <> struct RFields<QT_Q2_0> { static constexpr int A = 8, B = 1; };
template <> struct RFields<QT_BF16> { static constexpr int A = 64, B = 0; };

template <int FMT, bool RL>
__device__ __forceinline__ void tc_prefetch(const uint8_t * row, const ROff & o, int sb) {
    if constexpr (RL) {
        const uint8_t * a = row + o.a + (size_t) RFields<FMT>::A * sb;
        asm volatile("prefetch.global.L1 [%0];" ::"l"(a));
        if constexpr (RFields<FMT>::B > 0) {
            const uint8_t * b = row + o.b + (size_t) RFields<FMT>::B * sb;
            asm volatile("prefetch.global.L1 [%0];" ::"l"(b));
        }
    }
}

// GU: the block covers gate rows [R y, R y + R) (R = kTcRows) and the same up rows (K = E), and writes h =
// silu(gate) * up as fp16 to out[pair][ldo]; the activation of pair p is x[perm[p]]. Otherwise the down matrix's
// rows [2 R y, 2 R y + 2 R) (K = F), the activation of pair p is x[p], and out[pair][row] = the product. `off` is
// the up (GU) or down matrix's offset in the blob, rowb its row stride, nrows the matrix's rows (F or E), ncols its K.
//
// Software pipelined: the activation tile of step s+1 is loaded into registers before step s's products and stored
// into the other half of the double-buffered tile after them; the weights of step s+1 are unpacked after the
// products too, from lines prefetched into L1 a step earlier. One barrier per step.
template <int FMT, bool RL, bool GU, int Tile = kTcTile>
__global__ void __launch_bounds__(kTcThreads, Tile == kTcNarrowTile ? 2 : 1) moe_tc_k(const TcItem * __restrict__ items, const TcBlock * __restrict__ blocks,
                                                   size_t off, size_t rowb, int nrows, int ncols,
                                                   const half * __restrict__ x, int64_t ldx,
                                                   const int32_t * __restrict__ perm, half * __restrict__ out,
                                                   int64_t ldo, ROff ro, ExpScales es) {
    constexpr int kTcFill = Tile * 16 / kTcThreads;
    constexpr int kGroups = Tile / 8;
    __shared__ __align__(16) half xs[2][Tile * kTcLd];
    const TcBlock bk = blocks[blockIdx.x];
    if (bk.item < 0) return;                        // a padding block (a plan made on the device: ink_tc_plan)
    const TcItem it = items[bk.item];
    // NVFP4 global scales: gate and up before the silu product, down on its product (all stored as fp16)
    const float sg = (GU && es.gate) ? es.gate[it.expert] : 1.f, su = (GU && es.up) ? es.up[it.expert] : 1.f;
    const float sd = (!GU && es.down) ? es.down[it.expert] : 1.f;
    const int p0 = it.p0 + bk.t0;                   // the tile's first pair
    const int n = min(Tile, it.n - bk.t0);       // its tokens
    const int ngrp = (n + 7) >> 3;                  // token groups of 8
    if constexpr (RL && FMT != QT_BF16) rt_tables_load<FMT>();        // (synchronized below, before the first unpack)
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);   // quad pair; row / token within it
    const uint8_t * rowp[2];
    if constexpr (GU) {
        const int r = min(blockIdx.y * kTcRows + warp * 8 + j, nrows - 1);
        rowp[0] = it.blob + (size_t) r * rowb;         // gate row
        rowp[1] = it.blob + off + (size_t) r * rowb;   // the same up row
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g)
            rowp[g] = it.blob + off + (size_t) min(blockIdx.y * 2 * kTcRows + g * kTcRows + warp * 8 + j, nrows - 1) * rowb;
    }
    const int nsb = ncols / 32, nsteps = (nsb + 3) / 4;
    // the activation tile of step s for k in [128 s, 128 s + 128): Tile tokens x 16 uint4, zeros past the tile's
    // tokens and past K; every load of a thread is issued before its first store
    auto fill_load = [&](int s, uint4 (&fill)[kTcFill]) {
#pragma unroll
        for (int f = 0; f < kTcFill; ++f) {
            const int i = threadIdx.x + f * kTcThreads, t = i >> 4, c16 = i & 15, k0 = s * 128 + c16 * 8;
            fill[f] = make_uint4(0u, 0u, 0u, 0u);
            if (t < n && k0 < ncols) {
                const int pr = p0 + t;
                const int64_t row = perm ? (int64_t) perm[pr] : (int64_t) pr;
                fill[f] = __ldg((const uint4 *) (x + row * ldx + k0));
            }
        }
    };
    auto fill_store = [&](int s, const uint4 (&fill)[kTcFill]) {
#pragma unroll
        for (int f = 0; f < kTcFill; ++f) {
            const int i = threadIdx.x + f * kTcThreads;
            *(uint4 *) (xs[s & 1] + (i >> 4) * kTcLd + (i & 15) * 8) = fill[f];
        }
    };
    // this thread's rows' sub-block of step s as A fragments (zeros past K)
    auto weights = [&](int s, uint32_t (&w)[2][16]) {
        const int sb = s * 4 + qp;
        if (sb < nsb) {
            tc_weights<FMT, RL>(rowp[0], ro, sb, w[0]);
            tc_weights<FMT, RL>(rowp[1], ro, sb, w[1]);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) w[0][i] = w[1][i] = 0u;
        }
    };
    auto prefetch = [&](int s) {
        const int sb = s * 4 + qp;
        if (s < nsteps && sb < nsb) {
            tc_prefetch<FMT, RL>(rowp[0], ro, sb);
            tc_prefetch<FMT, RL>(rowp[1], ro, sb);
        }
    };
    float c[2][kGroups][8];
#pragma unroll
    for (int g = 0; g < 2; ++g)
#pragma unroll
        for (int t = 0; t < kGroups; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) c[g][t][i] = 0.f;
    uint32_t w[2][16];
    {
        uint4 fill[kTcFill];
        fill_load(0, fill);
        prefetch(0);
        prefetch(1);
        fill_store(0, fill);
        __syncthreads();   // the tile of step 0, and the tables
        weights(0, w);
    }
    for (int s = 0; s < nsteps; ++s) {
        const bool more = s + 1 < nsteps;
        uint4 fill[kTcFill];
        if (more) fill_load(s + 1, fill);
        const half * xt = xs[s & 1];
        if constexpr (Tile == kTcMidTile) {
            // 1 token group at a time keeps live registers <= 128 -> ZERO stack spills at 2 blocks/SM!
#pragma unroll
            for (int g8 = 0; g8 < kGroups; ++g8) {
                if (g8 < ngrp) {
                    uint32_t xa[16];
                    const uint4 * pa = (const uint4 *) (xt + (g8 * 8 + j) * kTcLd + qp * 32);
#pragma unroll
                    for (int i = 0; i < 4; ++i) ((uint4 *) xa)[i] = pa[i];
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        mma884(c[0][g8], w[0][2 * kk], w[0][2 * kk + 1], xa[2 * kk], xa[2 * kk + 1]);
                        mma884(c[1][g8], w[1][2 * kk], w[1][2 * kk + 1], xa[2 * kk], xa[2 * kk + 1]);
                    }
                }
            }
        } else {
            // two token groups at a time: 4 independent accumulator chains per mma step
#pragma unroll
            for (int g8 = 0; g8 < kGroups; g8 += 2) {
                if (g8 < ngrp) {   // block-uniform
                    uint32_t xa[16], xb[16];
                    const uint4 * pa = (const uint4 *) (xt + (g8 * 8 + j) * kTcLd + qp * 32);
                    const uint4 * pb = (const uint4 *) (xt + (g8 * 8 + 8 + j) * kTcLd + qp * 32);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        ((uint4 *) xa)[i] = pa[i];
                        ((uint4 *) xb)[i] = pb[i];
                    }
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        mma884(c[0][g8], w[0][2 * kk], w[0][2 * kk + 1], xa[2 * kk], xa[2 * kk + 1]);
                        mma884(c[1][g8], w[1][2 * kk], w[1][2 * kk + 1], xa[2 * kk], xa[2 * kk + 1]);
                        mma884(c[0][g8 + 1], w[0][2 * kk], w[0][2 * kk + 1], xb[2 * kk], xb[2 * kk + 1]);
                        mma884(c[1][g8 + 1], w[1][2 * kk], w[1][2 * kk + 1], xb[2 * kk], xb[2 * kk + 1]);
                    }
                }
            }
        }
        if (more) {
            fill_store(s + 1, fill);   // the other buffer: nobody reads it until the barrier below
            prefetch(s + 2);
            weights(s + 1, w);
            __syncthreads();
        }
    }
    // the 4 quad pairs hold partial sums of the same tiles in the same registers: add them (fixed order)
#pragma unroll
    for (int g = 0; g < 2; ++g)
#pragma unroll
        for (int t = 0; t < kGroups; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                c[g][t][i] += __shfl_xor_sync(0xffffffff, c[g][t][i], 4);
                c[g][t][i] += __shfl_xor_sync(0xffffffff, c[g][t][i], 8);
            }
    if (qp != 0) return;
#pragma unroll
    for (int g8 = 0; g8 < kGroups; ++g8) {
        if (g8 >= ngrp) break;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (lane & 1) + (i & 2) + ((lane >> 4) << 2), t = (i & 4) + (lane & 2) + (i & 1);
            const int tt = g8 * 8 + t;
            if (tt >= n) continue;
            half * o = out + (int64_t) (p0 + tt) * ldo;
            if constexpr (GU) {
                const int row = blockIdx.y * kTcRows + warp * 8 + rr;
                if (row < nrows) {
                    float gv = c[0][g8][i] * sg, uv = c[1][g8][i] * su;
                    if (g_tc_limit > 0.f) { gv = fminf(gv, g_tc_limit); uv = fminf(fmaxf(uv, -g_tc_limit), g_tc_limit); }
                    if (g_tc_situ_beta > 0.f) {
                        const float b = g_tc_situ_beta, lb = g_tc_situ_lb;
                        o[row] = __float2half(b * tanhf(gv / b) / (1.f + __expf(-gv)) * (lb > 0.f ? lb * tanhf(uv / lb) : uv));
                    } else {
                        o[row] = __float2half(gv / (1.f + __expf(-gv)) * uv);
                    }
                }
            } else {
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int row = blockIdx.y * 2 * kTcRows + g * kTcRows + warp * 8 + rr;
                    if (row < nrows) o[row] = __float2half(c[g][g8][i] * sd);
                }
            }
        }
    }
}

void moe_tc_set_swiglu_limit(float limit) { cudaMemcpyToSymbol(g_tc_limit, &limit, sizeof(float)); }
void moe_tc_set_situ(float beta, float lb) {
    cudaMemcpyToSymbol(g_tc_situ_beta, &beta, sizeof(float));
    cudaMemcpyToSymbol(g_tc_situ_lb, &lb, sizeof(float));
}

void moe_tc_gu_tile(const TcItem * items, const TcBlock * blocks, int nblocks, const MoeLayerDesc & d, const half * x,
                    int64_t ldx, const int32_t * perm, half * h, int E, int F, cudaStream_t st, int tile) {
    if (nblocks <= 0) return;
    if (E % kTcK != 0 || F % kTcRows != 0) throw std::runtime_error("moe_tc: unsupported expert shape");
    const ROff go{d.go[0], d.go[1], d.go[2], d.go[3], d.go[4]};
    const dim3 grid(nblocks, F / kTcRows);
    if (d.rlay) {
        if (d.gate_type == QT_BF16) {
            moe_tc_k<QT_BF16, true, true><<<grid, kTcThreads, 0, st>>>(items, blocks, d.gate_bytes, d.grow, F, E, x, ldx, perm, h, F, go, d.scales);
            check_launch("moe_tc_gu");
            return;
        }
        auto f = [&]<int FMT>() {
            if constexpr (FMT == QT_IQ2_XXS || FMT == QT_IQ2_XS || FMT == QT_IQ2_S || FMT == QT_MXFP4) {
                if (tile == kTcNarrowTile) {
                    moe_tc_k<FMT, true, true, kTcNarrowTile><<<grid, kTcThreads, 0, st>>>(items, blocks, d.gate_bytes, d.grow, F, E, x, ldx, perm, h, F, go, d.scales);
                    return;
                }
                if constexpr (FMT == QT_MXFP4) {
                    if (tile == kTcMidTile) {
                        moe_tc_k<FMT, true, true, kTcMidTile><<<grid, kTcThreads, 0, st>>>(items, blocks, d.gate_bytes, d.grow, F, E, x, ldx, perm, h, F, go, d.scales);
                        return;
                    }
                }
            }
            moe_tc_k<FMT, true, true><<<grid, kTcThreads, 0, st>>>(items, blocks, d.gate_bytes, d.grow, F, E, x, ldx, perm, h, F, go, d.scales);
        };
        BNK_DISPATCH_R(d.gate_type, f);
    } else {
        auto f = [&]<int FMT>() {
            if constexpr (FMT == QT_IQ2_XXS || FMT == QT_IQ2_XS || FMT == QT_IQ2_S || FMT == QT_MXFP4) {
                if (tile == kTcNarrowTile) {
                    moe_tc_k<FMT, false, true, kTcNarrowTile><<<grid, kTcThreads, 0, st>>>(items, blocks, d.gate_bytes, d.grow, F, E, x, ldx, perm, h, F, go, d.scales);
                    return;
                }
                if constexpr (FMT == QT_MXFP4) {
                    if (tile == kTcMidTile) {
                        moe_tc_k<FMT, false, true, kTcMidTile><<<grid, kTcThreads, 0, st>>>(items, blocks, d.gate_bytes, d.grow, F, E, x, ldx, perm, h, F, go, d.scales);
                        return;
                    }
                }
            }
            moe_tc_k<FMT, false, true><<<grid, kTcThreads, 0, st>>>(items, blocks, d.gate_bytes, d.grow, F, E, x, ldx, perm, h, F, go, d.scales);
        };
        if (d.gate_type == QT_BF16) f.template operator()<QT_BF16>();
        else if (d.gate_type == QT_MXFP4) f.template operator()<QT_MXFP4>();
        else BNK_DISPATCH_DP4A(d.gate_type, f);
    }
    check_launch("moe_tc_gu");
}

void moe_tc_gu(const TcItem * items, const TcBlock * blocks, int nblocks, const MoeLayerDesc & d, const half * x,
               int64_t ldx, const int32_t * perm, half * h, int E, int F, cudaStream_t st, bool narrow) {
    moe_tc_gu_tile(items, blocks, nblocks, d, x, ldx, perm, h, E, F, st, narrow ? kTcNarrowTile : kTcTile);
}

void moe_tc_down_tile(const TcItem * items, const TcBlock * blocks, int nblocks, const MoeLayerDesc & d, const half * h,
                      half * D, int E, int F, cudaStream_t st, int tile) {
    if (nblocks <= 0) return;
    if (F % 32 != 0 || E % (2 * kTcRows) != 0) throw std::runtime_error("moe_tc: unsupported expert shape");
    const ROff dof{d.dof[0], d.dof[1], d.dof[2], d.dof[3], d.dof[4]};
    const size_t off = d.gate_bytes + d.up_bytes;
    const dim3 grid(nblocks, E / (2 * kTcRows));
    if (d.rlay) {
        if (d.down_type == QT_BF16) {
            moe_tc_k<QT_BF16, true, false><<<grid, kTcThreads, 0, st>>>(items, blocks, off, d.drow, E, F, h, F, nullptr, D, E, dof, d.scales);
            check_launch("moe_tc_down");
            return;
        }
        auto f = [&]<int FMT>() {
            if constexpr (FMT == QT_IQ2_XXS || FMT == QT_IQ2_XS || FMT == QT_IQ2_S || FMT == QT_MXFP4) {
                if (tile == kTcNarrowTile) {
                    moe_tc_k<FMT, true, false, kTcNarrowTile><<<grid, kTcThreads, 0, st>>>(items, blocks, off, d.drow, E, F, h, F, nullptr, D, E, dof, d.scales);
                    return;
                }
                if constexpr (FMT == QT_MXFP4) {
                    if (tile == kTcMidTile) {
                        moe_tc_k<FMT, true, false, kTcMidTile><<<grid, kTcThreads, 0, st>>>(items, blocks, off, d.drow, E, F, h, F, nullptr, D, E, dof, d.scales);
                        return;
                    }
                }
            }
            moe_tc_k<FMT, true, false><<<grid, kTcThreads, 0, st>>>(items, blocks, off, d.drow, E, F, h, F, nullptr, D, E, dof, d.scales);
        };
        BNK_DISPATCH_R(d.down_type, f);
    } else {
        auto f = [&]<int FMT>() {
            if constexpr (FMT == QT_IQ2_XXS || FMT == QT_IQ2_XS || FMT == QT_IQ2_S || FMT == QT_MXFP4) {
                if (tile == kTcNarrowTile) {
                    moe_tc_k<FMT, false, false, kTcNarrowTile><<<grid, kTcThreads, 0, st>>>(items, blocks, off, d.drow, E, F, h, F, nullptr, D, E, dof, d.scales);
                    return;
                }
                if constexpr (FMT == QT_MXFP4) {
                    if (tile == kTcMidTile) {
                        moe_tc_k<FMT, false, false, kTcMidTile><<<grid, kTcThreads, 0, st>>>(items, blocks, off, d.drow, E, F, h, F, nullptr, D, E, dof, d.scales);
                        return;
                    }
                }
            }
            moe_tc_k<FMT, false, false><<<grid, kTcThreads, 0, st>>>(items, blocks, off, d.drow, E, F, h, F, nullptr, D, E, dof, d.scales);
        };
        if (d.down_type == QT_BF16) f.template operator()<QT_BF16>();
        else if (d.down_type == QT_MXFP4) f.template operator()<QT_MXFP4>();
        else BNK_DISPATCH_DP4A(d.down_type, f);
    }
    check_launch("moe_tc_down");
}

void moe_tc_down(const TcItem * items, const TcBlock * blocks, int nblocks, const MoeLayerDesc & d, const half * h,
                 half * D, int E, int F, cudaStream_t st, bool narrow) {
    moe_tc_down_tile(items, blocks, nblocks, d, h, D, E, F, st, narrow ? kTcNarrowTile : kTcTile);
}

constexpr int kMoeTcPlanMaxExp = 512;

__global__ void moe_tc_plan_k(const int32_t * __restrict__ ids, int P, int k, int n_exp, const int32_t * __restrict__ slot_of,
                              const uint8_t * base, size_t blob, int32_t * __restrict__ perm, int32_t * __restrict__ inv,
                              TcItem * __restrict__ items, TcBlock * __restrict__ blocks, int max_blocks) {
    __shared__ int cnt[kMoeTcPlanMaxExp], start[kMoeTcPlanMaxExp], fill[kMoeTcPlanMaxExp];
    __shared__ int item[kMoeTcPlanMaxExp], bstart[kMoeTcPlanMaxExp];
    __shared__ int total_blocks;
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = threadIdx.x; i < P; i += blockDim.x) atomicAdd(&cnt[ids[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int p = 0, it = 0, b = 0;
        for (int e = 0; e < n_exp; ++e) {
            start[e] = p;
            item[e] = cnt[e] ? it : -1;
            bstart[e] = b;
            p += cnt[e];
            if (cnt[e]) {
                ++it;
                b += (cnt[e] + kTcTile - 1) / kTcTile;
            }
        }
        total_blocks = b;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) {
        const int m = cnt[e];
        if (!m) continue;
        const int it = item[e];
        const int sl = slot_of[e];
        items[it] = TcItem{base + (size_t) sl * blob, start[e], m, e};
        for (int t0 = 0, b = bstart[e]; t0 < m; t0 += kTcTile, ++b) blocks[b] = TcBlock{it, t0};
    }
    for (int b = total_blocks + threadIdx.x; b < max_blocks; b += blockDim.x) blocks[b] = TcBlock{-1, 0};
    for (int i = threadIdx.x; i < P; i += blockDim.x) {
        const int e = ids[i];
        const int p = start[e] + atomicAdd(&fill[e], 1);
        perm[p] = i / k;
        inv[i] = p;
    }
}

void moe_tc_plan(const int32_t * ids, int P, int k, int n_exp, const MoeLayerDesc & d, int32_t * perm, int32_t * inv,
                 TcItem * items, TcBlock * blocks, int max_blocks, cudaStream_t st) {
    if (n_exp > kMoeTcPlanMaxExp) throw std::runtime_error("moe_tc_plan: too many experts");
    moe_tc_plan_k<<<1, 1024, 0, st>>>(ids, P, k, n_exp, d.slot_of, d.base, d.blob, perm, inv, items, blocks, max_blocks);
    check_launch("moe_tc_plan");
}

}  // namespace bnk
