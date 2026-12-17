// Mistral 5 Nano's (NemoChonk) kernels: the wide residual, the Gated DeltaProduct, the clamped squared ReLU, the
// K/V store and the latent MoE's routed experts (MXFP4, every expert resident). docs/NEMOCHONK.md.
#include "chonk/chonk_ops.h"

#include <cfloat>
#include <cstdio>
#include <stdexcept>

#include "kernels/gemv.h"
#include "kernels/quant.cuh"

namespace bnk {

namespace {

__device__ __forceinline__ float wsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// block-wide sum of two values (blockDim a multiple of 32, at most 1024)
__device__ __forceinline__ float2 bsum2(float a, float b) {
    __shared__ float ra[32], rb[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    a = wsum(a);
    b = wsum(b);
    __syncthreads();
    if (lane == 0) { ra[w] = a; rb[w] = b; }
    __syncthreads();
    a = lane < nw ? ra[lane] : 0.f;
    b = lane < nw ? rb[lane] : 0.f;
    a = wsum(a);
    b = wsum(b);
    return make_float2(a, b);
}

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float relu2c(float x, float c) {
    const float y = fmaxf(c * tanhf(x / c), 0.f);
    return y * y;
}

// ------------------------------------------------------------------------------------------------ wide residual
__global__ void k_wide(float * S, int E, WideWr ww, bool write, const float * u, const float * u2, WideRd r1,
                       const float * n1, float * o1, WideRd r2, bool two, const float * n2, float * o2, float eps) {
    const int t = blockIdx.x;
    float * row = S + (size_t) t * kChonkStreams * E;
    float ss1 = 0.f, ss2 = 0.f;
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        float s0 = row[c], s1 = row[E + c], s2 = row[2 * E + c];
        if (write) {
            float uu = u[(size_t) t * E + c];
            if (u2) uu += u2[(size_t) t * E + c];
            s0 = s0 * ww.r[0] + ww.w[0] * uu;
            s1 = s1 * ww.r[1] + ww.w[1] * uu;
            s2 = s2 * ww.r[2] + ww.w[2] * uu;
            row[c] = s0;
            row[E + c] = s1;
            row[2 * E + c] = s2;
        }
        if (!o1) continue;   // a write only
        const float m1 = r1.f[0] * s0 + r1.f[1] * s1 + r1.f[2] * s2;
        o1[(size_t) t * E + c] = m1;
        ss1 += m1 * m1;
        if (two) {
            const float m2 = r2.f[0] * s0 + r2.f[1] * s1 + r2.f[2] * s2;
            o2[(size_t) t * E + c] = m2;
            ss2 += m2 * m2;
        }
    }
    if (!o1) return;
    const float2 ss = bsum2(ss1, ss2);
    const float sc1 = rsqrtf(ss.x / E + eps), sc2 = rsqrtf(ss.y / E + eps);
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        o1[(size_t) t * E + c] *= sc1 * n1[c];
        if (two) o2[(size_t) t * E + c] *= sc2 * n2[c];
    }
}

__global__ void k_wide_init(const float * x, float * S, int E) {
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        const float v = x[(size_t) t * E + c];
#pragma unroll
        for (int s = 0; s < kChonkStreams; ++s) S[((size_t) t * kChonkStreams + s) * E + c] = v;
    }
}

// ------------------------------------------------------------------------------------------------ GDP
__global__ void k_conv_silu(const float * x, int64_t ldx, const float * state, const float * w, float * y, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tt = t - 3 + i;
        const float xv = tt >= 0 ? x[(int64_t) tt * ldx + c] : state[(size_t) (tt + 3) * C + c];
        acc += w[(size_t) c * 4 + i] * xv;
    }
    y[(size_t) t * C + c] = acc / (1.f + expf(-acc));
}

// the state after T more inputs: the last three of (state, x)
__global__ void k_conv_advance(const float * x, int64_t ldx, float * state, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h[3] = {state[c], state[C + c], state[2 * C + c]};
    float n[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int src = T + i;   // position in the sequence (h[0..2], x[0..T-1]) of the new state's row i
        n[i] = src < 3 ? h[src] : x[(int64_t) (src - 3) * ldx + c];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) state[(size_t) i * C + c] = n[i];
}

__global__ void k_l2norm(float * x, int64_t ld, int n_vec, int D, float eps) {
    const int t = blockIdx.x, lane = threadIdx.x & 31;
    for (int v = threadIdx.x >> 5; v < n_vec; v += blockDim.x >> 5) {
        float * p = x + (int64_t) t * ld + (int64_t) v * D;
        float ss = 0.f;
        for (int i = lane; i < D; i += 32) ss += p[i] * p[i];
        ss = wsum(ss);
        const float inv = rsqrtf(ss + eps);
        for (int i = lane; i < D; i += 32) p[i] *= inv;
    }
}

__global__ void k_gdp_gates(const float * db, int64_t ld, const float * a_log, const float * dt_bias, float * g,
                            float * beta, int H, int NB) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < H + NB; i += blockDim.x) {
        const float v = db[(int64_t) t * ld + i];
        if (i < H) {
            const float z = v + dt_bias[i];
            const float sp = z > 20.f ? z : log1pf(expf(z));
            g[(size_t) t * H + i] = -expf(a_log[i]) * sp;
        } else {
            beta[(size_t) t * NB + (i - H)] = sigm(v);
        }
    }
}

// grid (H, V / 32), NW warps: each thread holds column j of the state's K rows [w R, (w + 1) R)
template <int K, int NW, int NH>
__global__ void __launch_bounds__(32 * NW) k_gdp_rec(const float * __restrict__ qkv, int64_t ld, const float * __restrict__ g,
                                                     const float * __restrict__ beta, float * __restrict__ state,
                                                     float * __restrict__ out, int T, int H, int V) {
    constexpr int R = K / NW;
    const int h = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int j = blockIdx.y * 32 + lane;
    __shared__ float qs[K], ks[NH][K], red[NW][32];
    float col[R];
    float * st = state + ((int64_t) h * K + w * R) * V + j;
#pragma unroll
    for (int i = 0; i < R; ++i) col[i] = st[(int64_t) i * V];
    const float scale = rsqrtf((float) K);
    const int64_t qoff = (int64_t) h * K, koff = (int64_t) H * K + (int64_t) h * NH * K,
                  voff = (int64_t) H * K + (int64_t) H * NH * K + (int64_t) h * NH * V;
    for (int t = 0; t < T; ++t) {
        const float * row = qkv + (int64_t) t * ld;
        __syncthreads();
        for (int i = threadIdx.x; i < K; i += blockDim.x) qs[i] = row[qoff + i];
        for (int i = threadIdx.x; i < NH * K; i += blockDim.x) ks[i / K][i % K] = row[koff + i];
        float vj[NH], bj[NH];
#pragma unroll
        for (int jj = 0; jj < NH; ++jj) {
            vj[jj] = row[voff + jj * V + j];
            bj[jj] = beta[((int64_t) t * H + h) * NH + jj];
        }
        const float decay = __expf(g[(int64_t) t * H + h]);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < R; ++i) col[i] *= decay;
#pragma unroll
        for (int jj = 0; jj < NH; ++jj) {
            float kv = 0.f;
#pragma unroll
            for (int i = 0; i < R; ++i) kv += col[i] * ks[jj][w * R + i];
            red[w][lane] = kv;
            __syncthreads();
            kv = 0.f;
#pragma unroll
            for (int q = 0; q < NW; ++q) kv += red[q][lane];
            __syncthreads();   // every warp has read red
            const float delta = (vj[jj] - kv) * bj[jj];
#pragma unroll
            for (int i = 0; i < R; ++i) col[i] += ks[jj][w * R + i] * delta;
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < R; ++i) o += col[i] * qs[w * R + i];
        red[w][lane] = o;
        __syncthreads();
        if (w == 0) {
            float os = 0.f;
#pragma unroll
            for (int q = 0; q < NW; ++q) os += red[q][lane];
            out[((int64_t) t * H + h) * V + j] = os * scale;
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) st[(int64_t) i * V] = col[i];
}

// block (t, h), V threads
__global__ void k_gated_norm(const float * o, const float * z, int64_t ldz, const float * w, float * y, int H, int V,
                             float eps) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const float zz = z[(int64_t) t * ldz + h * V + i];
    const float x = o[((int64_t) t * H + h) * V + i] * (zz / (1.f + expf(-zz)));
    const float ss = bsum2(x * x, 0.f).x;
    y[((int64_t) t * H + h) * V + i] = x * rsqrtf(ss / V + eps) * w[h * V + i];
}

__global__ void k_relu2c(float * x, int64_t ld, int n, float c) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float * p = x + (int64_t) t * ld + i;
        *p = relu2c(*p, c);
    }
}

__global__ void k_kv_store(const float * k, const float * v, int64_t ld, half * K, half * V, const int * pos0_dev, int pos0,
                           int D) {
    const int t = blockIdx.x;
    const int p = (pos0_dev ? *pos0_dev : pos0) + t;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        K[(int64_t) p * D + d] = __float2half_rn(k[(int64_t) t * ld + d]);
        V[(int64_t) p * D + d] = __float2half_rn(v[(int64_t) t * ld + d]);
    }
}

// ------------------------------------------------------------------------------------------------ MoE
// plan layout (ints): n_u, expert[n_exp], start[n_exp + 1], fill[n_exp], tok[P], pair_slot[P], wt[P] (float bits)
struct Plan {
    int * n_u, * expert, * start, * fill, * tok, * pair_slot;
    float * wt;
};
__host__ __device__ inline Plan plan_of(int32_t * p, int P, int n_exp) {
    Plan r;
    r.n_u = p;
    r.expert = p + 1;
    r.start = r.expert + n_exp;
    r.fill = r.start + n_exp + 1;
    r.tok = r.fill + n_exp;
    r.pair_slot = r.tok + P;
    r.wt = (float *) (r.pair_slot + P);
    return r;
}

// a warp per token: sigmoid, the top k of sigmoid + bias (ties: the lower expert), weights / sum * scale
template <int PER>
__global__ void k_route(const float * logits, const float * bias, int T, int n_exp, int k, float w_scale, int32_t * ids,
                        float * w) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    float p[PER], sel[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        if (e < n_exp) {
            p[i] = sigm(logits[(int64_t) t * n_exp + e]);
            sel[i] = p[i] + bias[e];
        } else {
            p[i] = 0.f;
            sel[i] = -FLT_MAX;
        }
    }
    float sum = 0.f, mine = 0.f;
    int my_e = -1;
    for (int jj = 0; jj < k; ++jj) {
        float bv = -FLT_MAX;
        int be = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int e = lane + 32 * i;
            if (sel[i] > bv || (sel[i] == bv && e < be)) { bv = sel[i]; be = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        float pv = 0.f;
        if ((be & 31) == lane) {
#pragma unroll
            for (int i = 0; i < PER; ++i)
                if (i == be / 32) { pv = p[i]; sel[i] = -FLT_MAX; }
        }
        pv = __shfl_sync(0xffffffffu, pv, be & 31);
        if (lane == jj) { mine = pv; my_e = be; }
        sum += pv;
    }
    if (lane < k) {
        ids[(int64_t) t * k + lane] = my_e;
        w[(int64_t) t * k + lane] = mine / sum * w_scale;
    }
}

// one block: the pairs grouped by expert (ascending experts; within one expert in no fixed order)
__global__ void k_plan(const int32_t * ids, const float * w, int P, int k, int n_exp, int32_t * pbuf) {
    Plan pl = plan_of(pbuf, P, n_exp);
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) pl.fill[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) atomicAdd(&pl.fill[ids[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int nu = 0, off = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = pl.fill[e];
            pl.fill[e] = off;
            if (c) {
                pl.expert[nu] = e;
                pl.start[nu] = off;
                ++nu;
                off += c;
            }
        }
        pl.start[nu] = P;
        *pl.n_u = nu;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int slot = atomicAdd(&pl.fill[ids[p]], 1);
        pl.tok[slot] = p / k;
        pl.wt[slot] = w[p];
        pl.pair_slot[p] = slot;
    }
}

// y[slot][r] = W_e[r] . x[src(slot)] on int8 activations (dp4a), MXFP4 rows: a warp (LPR = 32) or half-warp per row,
// RW rows each, the activations of up to NT slots of the expert in shared memory; src the slot's token (by token) or
// the slot itself (by slot)
template <int NT, int RW, int LPR>
__global__ void __launch_bounds__(256) k_egemv(const int32_t * pbuf, int P, int n_exp, const int8_t * xq, const float * xd,
                                               int64_t cols_pad, bool by_slot, int cols, const uint8_t * W, size_t row_bytes,
                                               int rows_e, float * y) {
    extern __shared__ int32_t sq[];   // [NT][cols / 4], then [NT][cols / 32] scales
    float * sd = (float *) (sq + NT * cols / 4);
    const Plan pl = plan_of((int32_t *) pbuf, P, n_exp);
    const int u = blockIdx.y;
    if (u >= *pl.n_u) return;
    constexpr int RPW = 32 / LPR;
    const int lane = threadIdx.x & 31, sub = lane & (LPR - 1), row_in_w = lane / LPR;
    const int r0 = (blockIdx.x * 8 * RPW + (threadIdx.x >> 5) * RPW + row_in_w) * RW;
    const int e = pl.expert[u], s0 = pl.start[u], n = pl.start[u + 1] - s0;
    const int nsb = cols / 32;
    for (int g = 0; g < n; g += NT) {
        const int m = min(NT, n - g);
        __syncthreads();
        for (int i = 0; i < m; ++i) {
            const int src = by_slot ? s0 + g + i : pl.tok[s0 + g + i];
            const int32_t * qr = (const int32_t *) (xq + (size_t) src * cols_pad);
            for (int c = threadIdx.x; c < cols / 4; c += blockDim.x) sq[i * (cols / 4) + c] = qr[c];
            for (int c = threadIdx.x; c < nsb; c += blockDim.x) sd[i * nsb + c] = xd[(size_t) src * (cols_pad / 32) + c];
        }
        __syncthreads();
        for (int rr = 0; rr < RW; ++rr) {
            const int r = r0 + rr;
            if (r >= rows_e) break;
            const uint8_t * row = W + ((size_t) e * rows_e + r) * row_bytes;
            float acc[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) acc[i] = 0.f;
            for (int sb = sub; sb < nsb; sb += LPR) {
                Unpacked uw;
                unpack_sub<QT_MXFP4>(row, sb, uw);
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    if (i >= m) break;
                    const int4 * xa = (const int4 *) (sq + i * (cols / 4) + sb * 8);
                    const int4 a = xa[0], b = xa[1];
                    const int s0v = __dp4a(uw.w[0], a.x, __dp4a(uw.w[1], a.y, __dp4a(uw.w[2], a.z, __dp4a(uw.w[3], a.w, 0))));
                    const int s1v = __dp4a(uw.w[4], b.x, __dp4a(uw.w[5], b.y, __dp4a(uw.w[6], b.z, __dp4a(uw.w[7], b.w, 0))));
                    acc[i] += (uw.d0 * (float) s0v + uw.d1 * (float) s1v) * sd[i * nsb + sb];
                }
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (i >= m) break;
                float v = acc[i];
#pragma unroll
                for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                if (sub == 0) y[(size_t) (s0 + g + i) * rows_e + r] = v;
            }
        }
    }
}

template <int NT>
void egemv_nt(const int32_t * pbuf, int P, int n_exp, const ActQ8 & a, bool by_slot, int cols, const uint8_t * W, size_t rb,
              int rows_e, float * y, int groups, cudaStream_t s) {
    constexpr int RW = 4;
    const size_t sh = (size_t) NT * cols + (size_t) NT * (cols / 32) * 4;
    if (cols / 32 <= 24) {
        const dim3 g((rows_e + 16 * RW - 1) / (16 * RW), groups);
        k_egemv<NT, RW, 16><<<g, 256, sh, s>>>(pbuf, P, n_exp, a.q, a.d, a.cols_pad, by_slot, cols, W, rb, rows_e, y);
    } else {
        const dim3 g((rows_e + 8 * RW - 1) / (8 * RW), groups);
        k_egemv<NT, RW, 32><<<g, 256, sh, s>>>(pbuf, P, n_exp, a.q, a.d, a.cols_pad, by_slot, cols, W, rb, rows_e, y);
    }
}

void egemv(const int32_t * pbuf, int P, int n_exp, const ActQ8 & a, bool by_slot, int cols, const uint8_t * W, size_t rb,
           int rows_e, float * y, int T, cudaStream_t s) {
    const int groups = std::min(P, n_exp);   // at most this many experts are used
    if (T == 1) egemv_nt<1>(pbuf, P, n_exp, a, by_slot, cols, W, rb, rows_e, y, groups, s);
    else if (T == 2) egemv_nt<2>(pbuf, P, n_exp, a, by_slot, cols, W, rb, rows_e, y, groups, s);
    else egemv_nt<4>(pbuf, P, n_exp, a, by_slot, cols, W, rb, rows_e, y, groups, s);
}

// h[slot][f] = relu2c(h[slot][f]) * wt[slot]
__global__ void k_relu2c_w(const int32_t * pbuf, int P, int n_exp, float * h, int F, float c) {
    const Plan pl = plan_of((int32_t *) pbuf, P, n_exp);
    const int sl = blockIdx.y;
    const float wt = pl.wt[sl];
    for (int f = blockIdx.x * blockDim.x + threadIdx.x; f < F; f += gridDim.x * blockDim.x) {
        float * p = h + (size_t) sl * F + f;
        *p = relu2c(*p, c) * wt;
    }
}

__global__ void k_sum(const int32_t * pbuf, int P, int n_exp, const float * src, int k, int L, float * out) {
    const Plan pl = plan_of((int32_t *) pbuf, P, n_exp);
    const int t = blockIdx.y;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < L; e += gridDim.x * blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < k; ++j) acc += src[(size_t) pl.pair_slot[t * k + j] * L + e];
        out[(size_t) t * L + e] = acc;
    }
}

}  // namespace

// ------------------------------------------------------------------------------------------------ host
void chonk_wide(float * S, int T, int E, const WideWr * ww, const float * u, const float * u2, const WideRd & rd1,
                const float * norm1, float * out1, const WideRd * rd2, const float * norm2, float * out2, float eps,
                cudaStream_t s) {
    if (T <= 0) return;
    const WideWr w0 = ww ? *ww : WideWr{};
    const WideRd r2 = rd2 ? *rd2 : WideRd{};
    k_wide<<<T, 256, 0, s>>>(S, E, w0, ww != nullptr, u, u2, rd1, norm1, out1, r2, rd2 != nullptr, norm2, out2, eps);
    check_launch("chonk_wide");
}

void chonk_wide_init(const float * x, float * S, int T, int E, cudaStream_t s) {
    k_wide_init<<<T, 256, 0, s>>>(x, S, E);
    check_launch("chonk_wide_init");
}

void chonk_conv_silu(const float * x, int64_t ldx, float * state, const float * w, float * y, int T, int C,
                     cudaStream_t s) {
    if (T <= 0) return;
    k_conv_silu<<<dim3((C + 255) / 256, T), 256, 0, s>>>(x, ldx, state, w, y, T, C);
    k_conv_advance<<<(C + 255) / 256, 256, 0, s>>>(x, ldx, state, T, C);
    check_launch("chonk_conv_silu");
}

void chonk_l2norm(float * x, int64_t ld, int T, int n_vec, int D, float eps, cudaStream_t s) {
    if (T <= 0) return;
    k_l2norm<<<T, 256, 0, s>>>(x, ld, n_vec, D, eps);
    check_launch("chonk_l2norm");
}

void chonk_gdp_gates(const float * db, int64_t ld, const float * a_log, const float * dt_bias, float * g, float * beta,
                     int T, int H, int NB, cudaStream_t s) {
    if (T <= 0) return;
    k_gdp_gates<<<T, 128, 0, s>>>(db, ld, a_log, dt_bias, g, beta, H, NB);
    check_launch("chonk_gdp_gates");
}

void chonk_gdp_rec(const float * qkv, int64_t ld, const float * g, const float * beta, float * state, float * out,
                   int T, int H, int K, int V, int NH, cudaStream_t s) {
    if (K != 128 || NH != 3 || V % 32) throw std::runtime_error("chonk_gdp_rec: K 128 and 3 Householder steps only");
    if (T <= 0) return;
    k_gdp_rec<128, 4, 3><<<dim3(H, V / 32), 128, 0, s>>>(qkv, ld, g, beta, state, out, T, H, V);
    check_launch("chonk_gdp_rec");
}

void chonk_gated_norm(const float * o, const float * z, int64_t ldz, const float * w, float * y, int T, int H, int V,
                      float eps, cudaStream_t s) {
    if (T <= 0) return;
    k_gated_norm<<<dim3(T, H), V, 0, s>>>(o, z, ldz, w, y, H, V, eps);
    check_launch("chonk_gated_norm");
}

void chonk_relu2c(float * x, int64_t ld, int T, int n, float c, cudaStream_t s) {
    if (T <= 0) return;
    k_relu2c<<<dim3(std::min((n + 255) / 256, 64), T), 256, 0, s>>>(x, ld, n, c);
    check_launch("chonk_relu2c");
}

void chonk_kv_store(const float * k, const float * v, int64_t ld, half * K, half * V, const int * pos0_dev, int pos0,
                    int T, int D, cudaStream_t s) {
    if (T <= 0) return;
    k_kv_store<<<T, 256, 0, s>>>(k, v, ld, K, V, pos0_dev, pos0, D);
    check_launch("chonk_kv_store");
}

size_t chonk_moe_plan_ints(int P, int n_exp) { return 1 + (size_t) n_exp * 3 + 1 + (size_t) P * 3; }

void chonk_moe(const ChonkMoe & a, cudaStream_t s) {
    const int P = a.T * a.k;
    if (a.T <= 0) return;
    if (a.n_exp > 512 || a.k > 32) throw std::runtime_error("chonk_moe: at most 512 experts, 32 per token");
    k_route<16><<<(a.T + 7) / 8, 256, 0, s>>>(a.logits, a.bias, a.T, a.n_exp, a.k, a.w_scale, a.ids, a.w);
    k_plan<<<1, 1024, 0, s>>>(a.ids, a.w, P, a.k, a.n_exp, a.plan);
    ActQ8 aq;
    aq.q = a.q;
    aq.d = a.qd;
    quantize_act(a.x, a.L, a.T, a.L, aq, s);
    egemv(a.plan, P, a.n_exp, aq, false, a.L, a.up, a.up_rb, a.F, a.h, a.T, s);
    k_relu2c_w<<<dim3((a.F + 255) / 256, P), 256, 0, s>>>(a.plan, P, a.n_exp, a.h, a.F, a.clamp);
    quantize_act(a.h, a.F, P, a.F, aq, s);
    egemv(a.plan, P, a.n_exp, aq, true, a.F, a.down, a.down_rb, a.L, a.y, a.T, s);
    k_sum<<<dim3((a.L + 255) / 256, a.T), 256, 0, s>>>(a.plan, P, a.n_exp, a.y, a.k, a.L, a.out);
    check_launch("chonk_moe");
}

void chonk_moe_routing(const ChonkMoe & a, int32_t * ids_host, float * w_host, cudaStream_t s) {
    cudaMemcpyAsync(ids_host, a.ids, (size_t) a.T * a.k * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(w_host, a.w, (size_t) a.T * a.k * 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
}

}  // namespace bnk
