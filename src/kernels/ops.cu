#include <algorithm>
#include <vector>
#include <cfloat>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>

#include "kernels/ops.h"
#include "kernels/kvq.cuh"
#include "kernels/route.cuh"
#include "kernels/actq.cuh"
#include "kernels/gemm.h"

namespace bnk {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
// Block-wide sum; `sh` needs 32 floats.
__device__ __forceinline__ float block_sum(float v, float * sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = threadIdx.x < nw ? sh[threadIdx.x] : 0.f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.f + __expf(-x)); }

static inline int nblk(int64_t n, int t) { return (int) ((n + t - 1) / t); }

// ------------------------------------------------------------------------------------------- HC
__global__ void hc_init_k(const float * x, float * res, int hc, int E) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hc * E; i += gridDim.x * blockDim.x)
        res[(int64_t) t * hc * E + i] = x[(int64_t) t * E + i % E];
}
void hc_init(const float * x, float * res, int T, int hc, int E, cudaStream_t s) {
    hc_init_k<<<dim3(nblk(hc * E, 256), T), 256, 0, s>>>(x, res, hc, E);
}

// one block per (t, stream)
__global__ void rmsnorm_rows_k(const float * x, const float * w, float * y, int n, int64_t ldx, int64_t ldy,
                               int64_t wstride_rows, float eps) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const float * xr = x + r * ldx;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / n + eps);
    const float * wr = w ? w + (r % wstride_rows) * n : nullptr;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[r * ldy + i] = xr[i] * inv * (wr ? wr[i] : 1.f);
}

// The same with the row held in registers (P float4 per thread, read once) and float4 loads: rows of a few
// thousand floats, few rows (a decode window), where the two scalar passes were latency (~9 us for 20 rows of 2,560)
// C (HC rows only, wstride_rows = hc): first x += out[t] * 2 sigmoid(inj[t][s] / hc), as hc_combine, written back to x
// (x is not const then)
template <int P, bool Q = false, bool C = false>
__global__ void rmsnorm_rows_v_k(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y,
                                 int n, int64_t ldx, int64_t ldy, int64_t wstride_rows, float eps, ActQ8 q = {},
                                 const float * __restrict__ cout = nullptr, const float * __restrict__ cinj = nullptr,
                                 half * __restrict__ yh = nullptr) {
    __shared__ float sh[32];
    const int r = blockIdx.x, n4 = n / 4;
    const float4 * xr = (const float4 *) (x + r * ldx);
    float cw = 0.f;
    if constexpr (C) cw = 2.f * sigmoidf_(cinj[r] / (float) wstride_rows);   // inj[t * hc + s], r = t * hc + s
    float4 v[P];
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        v[p] = i < n4 ? xr[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (C) {
            if (i < n4) {
                const float4 o = ((const float4 *) (cout + (int64_t) (r / wstride_rows) * n))[i];
                v[p].x += o.x * cw;
                v[p].y += o.y * cw;
                v[p].z += o.z * cw;
                v[p].w += o.w * cw;
                ((float4 *) (const_cast<float *>(x) + r * ldx))[i] = v[p];
            }
        }
        ss += v[p].x * v[p].x + v[p].y * v[p].y + v[p].z * v[p].z + v[p].w * v[p].w;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / n + eps);
    const float4 * wr = w ? (const float4 *) (w + (r % wstride_rows) * n) : nullptr;
    float4 * yr = (float4 *) (y + r * ldy);
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        const float4 g = wr && i < n4 ? wr[i] : make_float4(1.f, 1.f, 1.f, 1.f);
        const float4 o = make_float4(v[p].x * inv * g.x, v[p].y * inv * g.y, v[p].z * inv * g.z, v[p].w * inv * g.w);
        if (i < n4) yr[i] = o;
        if (yh && i < n4) {   // the fp16 copy (as f32_to_f16: __float2half), same index as y
            half * hp = yh + r * ldy + 4 * i;
            *(half2 *) hp = __halves2half2(__float2half(o.x), __float2half(o.y));
            *(half2 *) (hp + 2) = __halves2half2(__float2half(o.z), __float2half(o.w));
        }
        // rows are consecutive in q (row r at r * n): n % 32 == 0, and whole 8-lane groups are in or out of the row
        if constexpr (Q)
            if (i < n4) quant4_store(o, (int64_t) r * n + 4 * i, q);
    }
}

static void rmsnorm_launch(const float * x, const float * w, float * y, int rows, int n, int64_t ldx, int64_t ldy,
                           int64_t wstride_rows, float eps, cudaStream_t s) {
    static const bool scalar = getenv("BNK_RMSNORM_SCALAR") != nullptr;
    const bool vec = !scalar && n % 4 == 0 && ldx % 4 == 0 && ldy % 4 == 0 && n <= 4 * 1024 * 8 &&
                     ((uintptr_t) x | (uintptr_t) y | (uintptr_t) w) % 16 == 0;
    if (!vec) {
        rmsnorm_rows_k<<<rows, n >= 256 ? 256 : 128, 0, s>>>(x, w, y, n, ldx, ldy, wstride_rows, eps);
        return;
    }
    const int n4 = n / 4;
    int P = 1;
    while (P < 8 && (n4 + P - 1) / P > 512) P *= 2;   // at most 512 threads, at most 8 float4 each
    const int threads = ((n4 + P - 1) / P + 31) / 32 * 32;
    switch (P) {
        case 1: rmsnorm_rows_v_k<1><<<rows, threads, 0, s>>>(x, w, y, n, ldx, ldy, wstride_rows, eps); break;
        case 2: rmsnorm_rows_v_k<2><<<rows, threads, 0, s>>>(x, w, y, n, ldx, ldy, wstride_rows, eps); break;
        case 4: rmsnorm_rows_v_k<4><<<rows, threads, 0, s>>>(x, w, y, n, ldx, ldy, wstride_rows, eps); break;
        default: rmsnorm_rows_v_k<8><<<rows, threads, 0, s>>>(x, w, y, n, ldx, ldy, wstride_rows, eps);
    }
}

void hc_norm_q(float * res, const float * w, float * xn, int T, int hc, int E, float eps, ActQ8 & q, cudaStream_t s,
               const float * comb_out, const float * comb_inj) {
    const int n4 = E / 4;
    int P = 1;
    while (P < 8 && (n4 + P - 1) / P > 512) P *= 2;
    const int threads = (n4 + P - 1) / P;
    if (E % 128 || threads % 32 || getenv("BNK_RMSNORM_SCALAR")) {   // whole warps over whole quant blocks only
        if (comb_out) hc_combine(res, comb_out, comb_inj, T, hc, E, s);
        hc_norm(res, w, xn, T, hc, E, eps, s);
        quantize_act(xn, (int64_t) hc * E, T, (int64_t) hc * E, q, s);
        return;
    }
    q.T = T;
    q.cols = q.cols_pad = (int64_t) hc * E;
    auto L = [&]<int PP>() {
        if (comb_out)
            rmsnorm_rows_v_k<PP, true, true><<<T * hc, threads, 0, s>>>(res, w, xn, E, E, E, hc, eps, q, comb_out, comb_inj);
        else
            rmsnorm_rows_v_k<PP, true><<<T * hc, threads, 0, s>>>(res, w, xn, E, E, E, hc, eps, q);
    };
    switch (P) {
        case 1: L.template operator()<1>(); break;
        case 2: L.template operator()<2>(); break;
        case 4: L.template operator()<4>(); break;
        default: L.template operator()<8>();
    }
}

// the prompt path's hc norm: a pending hc_combine (comb_out, comb_inj) first, the normalized rows to xn and their
// fp16 copy to xh (the GEMMs' input) in one pass; the same arithmetic as hc_combine + hc_norm + f32_to_f16
void hc_norm_h(float * res, const float * w, float * xn, half * xh, int T, int hc, int E, float eps, cudaStream_t s,
               const float * comb_out, const float * comb_inj) {
    const int n4 = E / 4;
    int P = 1;
    while (P < 8 && (n4 + P - 1) / P > 512) P *= 2;
    const int threads = (n4 + P - 1) / P;
    if (E % 128 || threads % 32 || getenv("BNK_RMSNORM_SCALAR") || getenv("BNK_PF_HC_FUSE_OFF")) {
        if (comb_out) hc_combine(res, comb_out, comb_inj, T, hc, E, s);
        hc_norm(res, w, xn, T, hc, E, eps, s);
        f32_to_f16(xn, xh, (int64_t) T * hc * E, s);
        return;
    }
    auto L = [&]<int PP>() {
        if (comb_out)
            rmsnorm_rows_v_k<PP, false, true><<<T * hc, threads, 0, s>>>(res, w, xn, E, E, E, hc, eps, ActQ8{}, comb_out,
                                                                          comb_inj, xh);
        else
            rmsnorm_rows_v_k<PP><<<T * hc, threads, 0, s>>>(res, w, xn, E, E, E, hc, eps, ActQ8{}, nullptr, nullptr, xh);
    };
    switch (P) {
        case 1: L.template operator()<1>(); break;
        case 2: L.template operator()<2>(); break;
        case 4: L.template operator()<4>(); break;
        default: L.template operator()<8>();
    }
}

void hc_norm(const float * res, const float * w, float * xn, int T, int hc, int E, float eps, cudaStream_t s) {
    // rows are (t, s); weight row = s
    rmsnorm_launch(res, w, xn, T * hc, E, E, E, hc, eps, s);
}

void hc_norm_comb(float * res, const float * w, float * xn, int T, int hc, int E, float eps, cudaStream_t s,
                  const float * comb_out, const float * comb_inj) {
    if (!comb_out) { hc_norm(res, w, xn, T, hc, E, eps, s); return; }
    const int n4 = E / 4;
    int P = 1;
    while (P < 8 && (n4 + P - 1) / P > 512) P *= 2;
    const int threads = (n4 + P - 1) / P;
    if (E % 128 || threads % 32 || getenv("BNK_RMSNORM_SCALAR")) {
        hc_combine(res, comb_out, comb_inj, T, hc, E, s);
        hc_norm(res, w, xn, T, hc, E, eps, s);
        return;
    }
    auto L = [&]<int PP>() {
        rmsnorm_rows_v_k<PP, false, true><<<T * hc, threads, 0, s>>>(res, w, xn, E, E, E, hc, eps, ActQ8{}, comb_out,
                                                                      comb_inj, nullptr);
    };
    switch (P) {
        case 1: L.template operator()<1>(); break;
        case 2: L.template operator()<2>(); break;
        case 4: L.template operator()<4>(); break;
        default: L.template operator()<8>();
    }
}

void rmsnorm_rows(const float * x, const float * w, float * y, int rows, int n, int64_t ldx, int64_t ldy, float eps,
                  cudaStream_t s) {
    rmsnorm_launch(x, w, y, rows, n, ldx, ldy, 1, eps, s);
}

__global__ void silu_scale_k(float * x, int64_t n, float scale) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] = siluf_(x[i] * scale);
}
void silu_scale(float * x, int64_t n, float scale, cudaStream_t s) {
    silu_scale_k<<<nblk(n, 256), 256, 0, s>>>(x, n, scale);
}

__global__ void hc_mix_k(const float * xn, const float * g, float * mixed, int hc, int E, half * mh) {
    const int t = blockIdx.y;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    float acc = 0.f;
    for (int s = 0; s < hc; ++s) {
        const int64_t i = (int64_t) t * hc * E + s * E + e;
        acc += xn[i] * sigmoidf_(g[i]);
    }
    const float m = acc / hc;
    mixed[(int64_t) t * E + e] = m;
    if (mh) mh[(int64_t) t * E + e] = __float2half(m);   // as f32_to_f16
}
void hc_mix(const float * xn, const float * g, float * mixed, int T, int hc, int E, cudaStream_t s) {
    hc_mix_k<<<dim3(nblk(E, 256), T), 256, 0, s>>>(xn, g, mixed, hc, E, nullptr);
}
// hc_mix with the fp16 copy of mixed (the prompt path's GEMM input) in the same pass
void hc_mix_h(const float * xn, const float * g, float * mixed, half * mh, int T, int hc, int E, cudaStream_t s) {
    hc_mix_k<<<dim3(nblk(E, 256), T), 256, 0, s>>>(xn, g, mixed, hc, E, mh);
}

// hc_mix and quantize_act's work on its output in one pass: a warp is one 32-value block (E % 32 == 0)
__global__ void hc_mix_q_k(const float * xn, const float * g, float * mixed, int hc, int E, ActQ8 q) {
    const int t = blockIdx.y;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    if (e - lane >= E) return;   // whole warps
    float acc = 0.f;
    if (e < E) {
        for (int s = 0; s < hc; ++s) {
            const int64_t i = (int64_t) t * hc * E + s * E + e;
            acc += xn[i] * sigmoidf_(g[i]);
        }
        acc /= hc;
        mixed[(int64_t) t * E + e] = acc;
    }
    // as quantize_act_k (E is a multiple of 32: every lane of the warp holds a value)
    float amax = fabsf(acc);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    const float dd = amax / 127.f;
    const float id = dd > 0.f ? 1.f / dd : 0.f;
    const int qi = __float2int_rn(acc * id);
    const int64_t nb = E / 32, b = e / 32;
    q.q[(int64_t) t * E + e] = (int8_t) qi;
    if (lane == 0) q.d[t * nb + b] = dd;
    if (q.s) {
        int sm = qi;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, o);
        if ((lane & 15) == 0) q.s[(t * nb + b) * 2 + (lane >> 4)] = (int16_t) sm;
    }
    if (q.h) q.h[(int64_t) t * E + e] = __float2half_rn(fminf(fmaxf(acc, -65504.f), 65504.f));
}

void hc_mix_q(const float * xn, const float * g, float * mixed, int T, int hc, int E, ActQ8 & q, cudaStream_t s) {
    if (E % 32) {
        hc_mix(xn, g, mixed, T, hc, E, s);
        quantize_act(mixed, E, T, E, q, s);
        return;
    }
    q.T = T;
    q.cols = q.cols_pad = E;
    hc_mix_q_k<<<dim3(nblk(E, 256), T), 256, 0, s>>>(xn, g, mixed, hc, E, q);
}

__global__ void hc_combine_k(float * res, const float * out, const float * inj, int hc, int E) {
    const int t = blockIdx.y;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const float o = out[(int64_t) t * E + e];
    for (int s = 0; s < hc; ++s) {
        const float w = 2.f * sigmoidf_(inj[t * hc + s] / hc);
        res[(int64_t) t * hc * E + s * E + e] += o * w;
    }
}
void hc_combine(float * res, const float * out, const float * inj, int T, int hc, int E, cudaStream_t s) {
    hc_combine_k<<<dim3(nblk(E, 256), T), 256, 0, s>>>(res, out, inj, hc, E);
}

// ------------------------------------------------------------------------------------------- generic
__global__ void silu_mul_k(const float * g, const float * u, float * h, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        h[i] = siluf_(g[i]) * u[i];
}
void silu_mul(const float * g, const float * u, float * h, int64_t n, cudaStream_t s) {
    silu_mul_k<<<nblk(n, 256), 256, 0, s>>>(g, u, h, n);
}

__global__ void silu_mul_interleaved_k(const float * __restrict__ gu, float * __restrict__ h, int N, int F) {
    const int64_t total = (int64_t) N * F;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t t = i / F, f = i % F;
        const float * row = gu + t * 2 * F;
        h[i] = siluf_(row[f]) * row[F + f];
    }
}
void silu_mul_interleaved(const float * gu, float * h, int N, int F, cudaStream_t s) {
    silu_mul_interleaved_k<<<nblk((int64_t) N * F, 256), 256, 0, s>>>(gu, h, N, F);
}

__global__ void add_scaled_k(float * y, const float * x, const float * sc, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[(int64_t) t * n + i] += x[(int64_t) t * n + i] * (sc ? sc[t] : 1.f);
}
void add_scaled(float * y, const float * x, const float * sc, int T, int n, cudaStream_t s) {
    add_scaled_k<<<dim3(nblk(n, 256), T), 256, 0, s>>>(y, x, sc, n);
}

void copy_f32(float * dst, const float * src, int64_t n, cudaStream_t s) {
    cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

__global__ void shift_rows_k(float * buf, int64_t row_elems, int from, int n) {
    for (int64_t c = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; c < row_elems; c += (int64_t) gridDim.x * blockDim.x)
        for (int i = 0; i < n; ++i) buf[(int64_t) i * row_elems + c] = buf[(int64_t) (from + i) * row_elems + c];
}
__global__ void shift_rows_multi_k(float * const * bufs, int64_t row_elems, int from, int n) {
    float * buf = bufs[blockIdx.y];
    for (int64_t c = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; c < row_elems; c += (int64_t) gridDim.x * blockDim.x)
        for (int i = 0; i < n; ++i) buf[(int64_t) i * row_elems + c] = buf[(int64_t) (from + i) * row_elems + c];
}
void shift_rows_multi(float * const * bufs, int nbuf, int64_t row_elems, int from, int n, cudaStream_t s) {
    if (from == 0 || n <= 0 || nbuf <= 0) return;
    shift_rows_multi_k<<<dim3(nblk(row_elems, 256), nbuf), 256, 0, s>>>(bufs, row_elems, from, n);
}

void shift_rows(float * buf, int64_t row_elems, int from, int n, cudaStream_t s) {
    if (from == 0 || n <= 0) return;
    shift_rows_k<<<nblk(row_elems, 256), 256, 0, s>>>(buf, row_elems, from, n);
}

__global__ void sigmoid_k(float * x, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] = sigmoidf_(x[i]);
}
void sigmoid_inplace(float * x, int64_t n, cudaStream_t s) { sigmoid_k<<<nblk(n, 256), 256, 0, s>>>(x, n); }

// ------------------------------------------------------------------------------------------- GDN
__global__ void gdn_conv_k(const float * in, const float * w, float * out, int T, int C, int K) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += in[(int64_t) (t + k) * C + c] * w[c * K + k];
    out[(int64_t) t * C + c] = siluf_(acc);
}
void gdn_conv(const float * conv_in, const float * w, float * out, int T, int C, int K, cudaStream_t s) {
    gdn_conv_k<<<dim3(nblk(C, 256), T), 256, 0, s>>>(conv_in, w, out, T, C, K);
}

// grid (T, nk + nk) blocks for q/k heads (l2norm), plus a tail block per token for g/beta
__global__ void gdn_prep_k(float * co, int C, int nk, int nv, int S, float * alpha_g, float * beta, const float * dt,
                           const float * a, float eps) {
    __shared__ float sh[32];
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    if (h < 2 * nk) {
        float * x = co + (int64_t) t * C + h * S;  // q heads then k heads, contiguous
        float ss = 0.f;
        for (int i = threadIdx.x; i < S; i += blockDim.x) ss += x[i] * x[i];
        ss = block_sum(ss, sh);
        const float inv = rsqrtf(ss + eps);
        for (int i = threadIdx.x; i < S; i += blockDim.x) x[i] *= inv;
    } else {
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            const float b = beta[t * nv + i];
            beta[t * nv + i] = sigmoidf_(b);
            const float z = alpha_g[t * nv + i] + dt[i];
            const float sp = z > 20.f ? z : log1pf(__expf(z));
            alpha_g[t * nv + i] = sp * a[i];
        }
    }
}
void gdn_prep(float * conv_out, int T, int C, int nk, int nv, int S, float * alpha_g, float * beta, const float * dt,
              const float * a, float eps, cudaStream_t s) {
    gdn_prep_k<<<dim3(2 * nk + 1, T), 128, 0, s>>>(conv_out, C, nk, nv, S, alpha_g, beta, dt, a, eps);
}

// Fused gdn_conv + gdn_prep: one block per head (q, k, v) + 1 tail block for beta/alpha_g per token.
// Eliminates the intermediate HBM round-trip of q/k heads and saves 1 kernel launch per GDN layer.
__global__ void gdn_conv_prep_k(const float * __restrict__ in, const float * __restrict__ w, float * __restrict__ co,
                                int C, int K, int nk, int nv, int S, float * __restrict__ alpha_g,
                                float * __restrict__ beta, const float * __restrict__ dt, const float * __restrict__ a,
                                float eps) {
    __shared__ float sh[32];
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int n_qk = 2 * nk;
    if (h < n_qk) {
        const int c0 = h * S;
        const int i = threadIdx.x;
        float val = 0.f;
        if (i < S) {
            const int c = c0 + i;
            float acc = 0.f;
            for (int k = 0; k < K; ++k) acc += in[(int64_t) (t + k) * C + c] * w[c * K + k];
            val = siluf_(acc);
        }
        const float ss = block_sum(val * val, sh);
        if (i < S) co[(int64_t) t * C + c0 + i] = val * rsqrtf(ss + eps);
    } else if (h < n_qk + nv) {
        const int c = h * S + threadIdx.x;
        if (threadIdx.x < S) {
            float acc = 0.f;
            for (int k = 0; k < K; ++k) acc += in[(int64_t) (t + k) * C + c] * w[c * K + k];
            co[(int64_t) t * C + c] = siluf_(acc);
        }
    } else {
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            const float b = beta[t * nv + i];
            beta[t * nv + i] = sigmoidf_(b);
            const float z = alpha_g[t * nv + i] + dt[i];
            const float sp = z > 20.f ? z : log1pf(__expf(z));
            alpha_g[t * nv + i] = sp * a[i];
        }
    }
}
void gdn_conv_prep(const float * conv_in, const float * w, float * conv_out, int T, int C, int K, int nk, int nv, int S,
                   float * alpha_g, float * beta, const float * dt, const float * a, float eps, cudaStream_t s) {
    if (S <= 128 && C == (2 * nk + nv) * S) {
        gdn_conv_prep_k<<<dim3(2 * nk + nv + 1, T), 128, 0, s>>>(conv_in, w, conv_out, C, K, nk, nv, S, alpha_g, beta,
                                                                 dt, a, eps);
    } else {
        gdn_conv(conv_in, w, conv_out, T, C, K, s);
        gdn_prep(conv_out, T, C, nk, nv, S, alpha_g, beta, dt, a, eps, s);
    }
}

// grid (nv, S/32): each block owns 32 columns j of one head's S (S[:, j]) in registers.
// The state is stored row-major per head, state[h][i*S + j] = S[i][j], so the column loads coalesce.
template <int S>
__global__ void __launch_bounds__(32) gdn_rec_k(const float * __restrict__ co, int C, const float * __restrict__ g,
                                                const float * __restrict__ beta, float * __restrict__ state,
                                                float * __restrict__ out, int T, int nk, int nv, int commit) {
    const int h = blockIdx.x;
    const int j = blockIdx.y * 32 + threadIdx.x;
    const int hk = h % nk;
    __shared__ float qs[S], ks[S];
    float col[S];
    float * st = state + (int64_t) h * S * S + j;
#pragma unroll
    for (int i = 0; i < S; ++i) col[i] = st[(int64_t) i * S];
    const float scale = rsqrtf((float) S);
    for (int t = 0; t < T; ++t) {
        const float * row = co + (int64_t) t * C;
        __syncwarp();
        for (int i = threadIdx.x; i < S; i += 32) {
            qs[i] = row[hk * S + i];
            ks[i] = row[nk * S + hk * S + i];
        }
        __syncwarp();
        const float v = row[2 * nk * S + h * S + j];
        const float decay = __expf(g[t * nv + h]);
        const float b = beta[t * nv + h];
        float kv = 0.f;
#pragma unroll
        for (int i = 0; i < S; ++i) {
            col[i] *= decay;
            kv += col[i] * ks[i];
        }
        const float delta = (v - kv) * b;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < S; ++i) {
            col[i] += ks[i] * delta;
            o += col[i] * qs[i];
        }
        if (out) out[((int64_t) t * nv + h) * S + j] = o * scale;
        if (t + 1 == commit) {
#pragma unroll
            for (int i = 0; i < S; ++i) st[(int64_t) i * S] = col[i];
        }
    }
}
// The same with each column's S rows split over 4 warps (32 rows each): 4x the warps (one warp per block left the
// GPU at ~2 warps per SM) and 32-long dependent chains instead of 128; the partial dot products are added through
// shared memory in a fixed order. 19.4 -> 12.0 us per layer at ~5 rows (8 warps: no faster). BNK_GDN_REC1=1: the
// one-warp kernel.
template <int S, int NW, bool PF = false, bool OUT = true>
__global__ void __launch_bounds__(32 * NW) gdn_rec4_k(const float * __restrict__ co, int C, const float * __restrict__ g,
                                                  const float * __restrict__ beta, float * __restrict__ state,
                                                  float * __restrict__ out, int T, int nk, int nv, int commit) {
    constexpr int R = S / NW;   // rows per warp
    const int h = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int j = blockIdx.y * 32 + lane;
    const int hk = h % nk;
    __shared__ float qs[S], ks[S], red[NW][32];
    float col[R];
    float * st = state + (int64_t) h * S * S + (int64_t) (w * R) * S + j;
#pragma unroll
    for (int i = 0; i < R; ++i) col[i] = st[(int64_t) i * S];
    const float scale = rsqrtf((float) S);
    // PF: the next step's inputs (q, k, v, gate, beta) are loaded into registers while this step computes, so
    // their latency is off the per-token chain (same arithmetic: bit-identical). Needs blockDim >= S.
    float pq = 0.f, pk = 0.f, pv = 0.f, pg = 0.f, pb = 0.f;
    auto load = [&](int t) {
        const float * row = co + (int64_t) t * C;
        if (threadIdx.x < S) {
            if constexpr (OUT) pq = row[hk * S + threadIdx.x];
            pk = row[nk * S + hk * S + threadIdx.x];
        }
        pv = row[2 * nk * S + h * S + j];
        pg = g[t * nv + h];
        pb = beta[t * nv + h];
    };
    if (PF && T > 0) load(0);
    for (int t = 0; t < T; ++t) {
        const float * row = co + (int64_t) t * C;
        __syncthreads();   // the previous step is done with qs / ks / red
        float v, gt, b;
        if constexpr (PF) {
            if (threadIdx.x < S) {
                if constexpr (OUT) qs[threadIdx.x] = pq;
                ks[threadIdx.x] = pk;
            }
            v = pv;
            gt = pg;
            b = pb;
            if (t + 1 < T) load(t + 1);
        } else {
            for (int i = threadIdx.x; i < S; i += blockDim.x) {
                if constexpr (OUT) qs[i] = row[hk * S + i];
                ks[i] = row[nk * S + hk * S + i];
            }
            v = row[2 * nk * S + h * S + j];
            gt = g[t * nv + h];
            b = beta[t * nv + h];
        }
        __syncthreads();
        const float decay = __expf(gt);
        float kv = 0.f;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            col[i] *= decay;
            kv += col[i] * ks[w * R + i];
        }
        red[w][lane] = kv;
        __syncthreads();
        kv = 0.f;
#pragma unroll
        for (int q = 0; q < NW; ++q) kv += red[q][lane];
        const float delta = (v - kv) * b;
        if constexpr (OUT) {
            float o = 0.f;
#pragma unroll
            for (int i = 0; i < R; ++i) {
                col[i] += ks[w * R + i] * delta;
                o += col[i] * qs[w * R + i];
            }
            __syncthreads();   // every warp has read red (kv)
            red[w][lane] = o;
            __syncthreads();
            if (w == 0) {
                float os = 0.f;
#pragma unroll
                for (int q = 0; q < NW; ++q) os += red[q][lane];
                out[((int64_t) t * nv + h) * S + j] = os * scale;
            }
        } else {
#pragma unroll
            for (int i = 0; i < R; ++i) col[i] += ks[w * R + i] * delta;
            __syncthreads();   // every warp has finished reading ks[] and red[] before next t overwrites them
        }
        if (t + 1 == commit) {
#pragma unroll
            for (int i = 0; i < R; ++i) st[(int64_t) i * S] = col[i];
        }
    }
}

void gdn_recurrence(const float * conv_out, int C, const float * g, const float * beta, float * state, float * out,
                    int T, int nk, int nv, int S, int commit, cudaStream_t s) {
    if (S != 128) { fprintf(stderr, "gdn: unsupported state size %d\n", S); abort(); }
    static const bool one = getenv("BNK_GDN_REC1") != nullptr;
    if (one) {
        gdn_rec_k<128><<<dim3(nv, 128 / 32), 32, 0, s>>>(conv_out, C, g, beta, state, out, T, nk, nv, commit);
        return;
    }
    // BNK_GDN_PF=0: the inputs loaded at each step (the kernel before 2026-12-04)
    static const bool pf = !getenv("BNK_GDN_PF") || atoi(getenv("BNK_GDN_PF")) != 0;
    static const int nw = getenv("BNK_GDN_NW") ? atoi(getenv("BNK_GDN_NW")) : 4;
    if (out) {
        if (pf && nw == 8) gdn_rec4_k<128, 8, true, true><<<dim3(nv, 128 / 32), 256, 0, s>>>(conv_out, C, g, beta, state, out, T, nk, nv, commit);
        else if (nw == 2) gdn_rec4_k<128, 2, false, true><<<dim3(nv, 128 / 32), 64, 0, s>>>(conv_out, C, g, beta, state, out, T, nk, nv, commit);
        else if (pf) gdn_rec4_k<128, 4, true, true><<<dim3(nv, 128 / 32), 128, 0, s>>>(conv_out, C, g, beta, state, out, T, nk, nv, commit);
        else gdn_rec4_k<128, 4, false, true><<<dim3(nv, 128 / 32), 128, 0, s>>>(conv_out, C, g, beta, state, out, T, nk, nv, commit);
    } else {
        if (pf && nw == 8) gdn_rec4_k<128, 8, true, false><<<dim3(nv, 128 / 32), 256, 0, s>>>(conv_out, C, g, beta, state, out, T, nk, nv, commit);
        else if (nw == 2) gdn_rec4_k<128, 2, false, false><<<dim3(nv, 128 / 32), 64, 0, s>>>(conv_out, C, g, beta, state, out, T, nk, nv, commit);
        else if (pf) gdn_rec4_k<128, 4, true, false><<<dim3(nv, 128 / 32), 128, 0, s>>>(conv_out, C, g, beta, state, out, T, nk, nv, commit);
        else gdn_rec4_k<128, 4, false, false><<<dim3(nv, 128 / 32), 128, 0, s>>>(conv_out, C, g, beta, state, out, T, nk, nv, commit);
    }
}

template <bool SILU>
__global__ void gated_rmsnorm_k(const float * o, const float * z, const float * w, float * y, int S, float eps) {
    __shared__ float sh[32];
    const int64_t r = blockIdx.x;  // (t, h)
    const float * x = o + r * S;
    float ss = 0.f;
    for (int i = threadIdx.x; i < S; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / S + eps);
    for (int i = threadIdx.x; i < S; i += blockDim.x)
        y[r * S + i] = x[i] * inv * w[i] * (SILU ? siluf_(z[r * S + i]) : sigmoidf_(z[r * S + i]));
}
void gated_rmsnorm(const float * o, const float * z, const float * w, float * y, int T, int H, int S, float eps,
                   cudaStream_t s) {
    gated_rmsnorm_k<false><<<T * H, 128, 0, s>>>(o, z, w, y, S, eps);
}
void gated_rmsnorm_silu(const float * o, const float * z, const float * w, float * y, int T, int H, int S, float eps,
                        cudaStream_t s) {
    gated_rmsnorm_k<true><<<T * H, 128, 0, s>>>(o, z, w, y, S, eps);
}

// ------------------------------------------------------------------------------------------- attention
static int g_kv_mode = KV_F16;
void kv_set_mode(int mode) { g_kv_mode = mode; }
int kv_mode() { return g_kv_mode; }
const char * kv_mode_name(int mode) {
    return mode == KV_Q8 ? "8-bit" : mode == KV_FP8 ? "FP8" : mode == KV_NVFP4 ? "NVFP4"
         : mode == KV_BNKV ? "bnkv"
         : mode == KV_BNKV6 ? "bnkv6"
         : mode == KV_BNKV5 ? "bnkv5"
         : mode == KV_BNKV3 ? "bnkv3"
         : mode == KV_BNKO ? "bnko"
         : "fp16";
}
int kv_mode_parse(const char * s) {
    const std::string v = s ? s : "";
    if (v == "f16" || v == "fp16" || v == "0" || v.empty()) return KV_F16;
    if (v == "q8" || v == "q8_0" || v == "8" || v == "1") return KV_Q8;
    if (v == "fp8" || v == "e4m3" || v == "2") return KV_FP8;
    if (v == "nvfp4" || v == "fp4" || v == "3") return KV_NVFP4;
    if (v == "bnkv" || v == "bnkvu" || v == "bnkv-ultra" || v == "bnkv_ultra" || v == "prdrea" || v == "ultra" || v == "4") return KV_BNKV;
    if (v == "bnkv6" || v == "bnkv-q6" || v == "bnkv_q6" || v == "bnkv-zh" || v == "5") return KV_BNKV6;
    if (v == "bnkv5" || v == "bnkv-s7" || v == "bnkv_s7" || v == "s7" || v == "6") return KV_BNKV5;
    if (v == "bnkv3" || v == "bnkvu3" || v == "bnkv-ultra3" || v == "bnkv_ultra3" || v == "ultra3" || v == "7") return KV_BNKV3;
    if (v == "bnko" || v == "bnkv-orig" || v == "bnkv_orig" || v == "bnkv-v1" || v == "drea") return KV_BNKO;
    return -1;
}

// grid (T, H + Hkv), block D threads
template <int Q8>
__global__ void attn_prep_k(const float * qfull, const float * k, const float * v, const float * qn, const float * kn,
                            float * q, half * kc, half * vc, int H, int Hkv, int D, int n_rot, float base,
                            const int * pos0p, float eps, MRope mr) {
    const int pos0 = *pos0p;
    __shared__ float sh[32];
    __shared__ float buf[512];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    const bool isq = h < H;
    const int hk = h - H;
    const float x = isq ? qfull[((int64_t) t * H + h) * 2 * D + i] : k[((int64_t) t * Hkv + hk) * D + i];
    const float ss = block_sum(x * x, sh);
    const float y = x * rsqrtf(ss / D + eps) * (isq ? qn[i] : kn[i]);
    buf[i] = y;
    __syncthreads();
    float r = y;
    const int half_rot = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half_rot ? i : i - half_rot;
        const float theta = mrope_pos(mr, pos0 + t, p) * powf(base, -2.f * p / n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        r = i < half_rot ? buf[i] * cs - buf[i + half_rot] * sn : buf[i] * cs + buf[i - half_rot] * sn;
    }
    if (isq) {
        q[((int64_t) t * H + h) * D + i] = r;
    } else {
        const int64_t row = (int64_t) (pos0 + t) * Hkv + hk;
        kv_store<Q8>(kc, row, D, i, r);
        kv_store<Q8>(vc, row, D, i, v[((int64_t) t * Hkv + hk) * D + i]);
    }
}
void attn_prep(const float * qfull, const float * k, const float * v, const float * qn, const float * kn, float * q,
               half * kcache, half * vcache, int T, int H, int Hkv, int D, int n_rot, float base, const int * pos0,
               float eps, cudaStream_t s, const MRope & mr) {
    if (kv_mode() != KV_F16 && D % 32 != 0) { fprintf(stderr, "attn_prep: a quantized KV cache needs a head dim divisible by 32\n"); abort(); }
    kv_dispatch(kv_mode(), [&](auto m) {
        attn_prep_k<decltype(m)::value><<<dim3(T, H + Hkv), D, 0, s>>>(
            qfull, k, v, qn, kn, q, kcache, vcache, H, Hkv, D, n_rot, base, pos0, eps, mr);
    });
}

__global__ void attn_prep_bnkv_k(const float * qfull, float * k, const float * qn, const float * kn, float * q,
                                 int H, int Hkv, int D, int n_rot, float base, const int * pos0p, float eps,
                                 MRope mr) {
    const int pos0 = *pos0p;
    __shared__ float sh[32];
    __shared__ float buf[512];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    const bool isq = h < H;
    const int hk = h - H;
    const float x = isq ? qfull[((int64_t) t * H + h) * 2 * D + i] : k[((int64_t) t * Hkv + hk) * D + i];
    const float ss = block_sum(x * x, sh);
    const float y = x * rsqrtf(ss / D + eps) * (isq ? qn[i] : kn[i]);
    buf[i] = y;
    __syncthreads();
    float r = y;
    const int half_rot = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half_rot ? i : i - half_rot;
        const float theta = mrope_pos(mr, pos0 + t, p) * powf(base, -2.f * p / n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        r = i < half_rot ? buf[i] * cs - buf[i + half_rot] * sn : buf[i] * cs + buf[i - half_rot] * sn;
    }
    if (isq) q[((int64_t) t * H + h) * D + i] = r;
    else k[((int64_t) t * Hkv + hk) * D + i] = r;
}

void attn_prep_bnkv(const float * qfull, float * k, const float * qn, const float * kn, float * q, int T, int H,
                    int Hkv, int D, int n_rot, float base, const int * pos0, float eps, cudaStream_t s,
                    const MRope & mr) {
    attn_prep_bnkv_k<<<dim3(T, H + Hkv), D, 0, s>>>(qfull, k, qn, kn, q, H, Hkv, D, n_rot, base, pos0, eps, mr);
}

// Split-KV flash decoding. grid (T*H, nsplit), 256 threads = 8 warps; each warp takes keys in turn.
// lane holds dims [lane*8, lane*8+8) of D=256.
template <int Q8>
__global__ void attn_partial_k(const float * q, const half * kc, const half * vc, int H, int Hkv, int D,
                               const int * pos0p, float scale, float * part_o, float * part_ml, int nsplit) {
    const int th = blockIdx.x;
    const int t = th / H, h = th % H;
    const int hk = h / (H / Hkv);
    const int split = blockIdx.y;
    const int n_kv = *pos0p + t + 1;
    // fixed split count; small contexts leave the tail splits empty
    const int keys_per_split = max(64, (n_kv + nsplit - 1) / nsplit);
    const int k0 = split * keys_per_split;
    const int k1 = min(n_kv, k0 + keys_per_split);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float qv[8];
    const float * qp = q + ((int64_t) t * H + h) * D + lane * 8;
#pragma unroll
    for (int d = 0; d < 8; ++d) qv[d] = qp[d] * scale;
    float m = -FLT_MAX, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int key = k0 + w; key < k1; key += 8) {
        const uint4 kraw = kv_load8<Q8>(kc, (int64_t) key * Hkv + hk, D, lane * 8);
        const half2 * k2 = (const half2 *) &kraw;
        float sdot = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            float2 f = __half22float2(k2[d]);
            sdot += qv[2 * d] * f.x + qv[2 * d + 1] * f.y;
        }
        sdot = warp_sum(sdot);
        const float mn = fmaxf(m, sdot);
        const float corr = __expf(m - mn), p = __expf(sdot - mn);
        l = l * corr + p;
        const uint4 vraw = kv_load8<Q8>(vc, (int64_t) key * Hkv + hk, D, lane * 8);
        const half2 * v2 = (const half2 *) &vraw;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            float2 f = __half22float2(v2[d]);
            acc[2 * d] = acc[2 * d] * corr + p * f.x;
            acc[2 * d + 1] = acc[2 * d + 1] * corr + p * f.y;
        }
        m = mn;
    }
    // combine the 8 warps
    __shared__ float sm[8], sl[8], so[8][256];
    if (lane == 0) { sm[w] = m; sl[w] = l; }
#pragma unroll
    for (int d = 0; d < 8; ++d) so[w][lane * 8 + d] = acc[d];
    __syncthreads();
    if (w == 0) {
        float M = -FLT_MAX;
        for (int i = 0; i < 8; ++i) M = fmaxf(M, sm[i]);
        float L = 0.f, o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < 8; ++i) {
            if (sl[i] == 0.f) continue;
            const float c = __expf(sm[i] - M);
            L += sl[i] * c;
#pragma unroll
            for (int d = 0; d < 8; ++d) o[d] += so[i][lane * 8 + d] * c;
        }
        float * po = part_o + ((int64_t) th * nsplit + split) * D + lane * 8;
#pragma unroll
        for (int d = 0; d < 8; ++d) po[d] = o[d];
        if (lane == 0) {
            part_ml[((int64_t) th * nsplit + split) * 2 + 0] = M;
            part_ml[((int64_t) th * nsplit + split) * 2 + 1] = L;
        }
    }
}

__global__ void attn_combine_k(const float * part_o, const float * part_ml, const float * qfull, float * out, int H,
                               int D, int nsplit) {
    const int th = blockIdx.x;
    const int t = th / H, h = th % H;
    const int i = threadIdx.x;
    float M = -FLT_MAX;
    for (int s = 0; s < nsplit; ++s)
        if (part_ml[((int64_t) th * nsplit + s) * 2 + 1] > 0.f) M = fmaxf(M, part_ml[((int64_t) th * nsplit + s) * 2]);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float l = part_ml[((int64_t) th * nsplit + s) * 2 + 1];
        if (l == 0.f) continue;
        const float c = __expf(part_ml[((int64_t) th * nsplit + s) * 2] - M);
        L += l * c;
        o += part_o[((int64_t) th * nsplit + s) * D + i] * c;
    }
    const float gate = qfull[((int64_t) t * H + h) * 2 * D + D + i];
    out[((int64_t) t * H + h) * D + i] = (o / L) * sigmoidf_(gate);
}

constexpr int kAttnSplits = 64;

size_t attention_scratch_floats(int T, int H, int D, int) { return (size_t) T * H * kAttnSplits * (D + 2); }

void attention(const float * q, const half * kcache, const half * vcache, const float * qfull_gate, float * out, int T,
               int H, int Hkv, int D, const int * pos0, float scale, float * scratch, cudaStream_t s) {
    const int ns = kAttnSplits;
    float * part_o = scratch;
    float * part_ml = scratch + (size_t) T * H * ns * D;
    kv_dispatch(kv_mode(), [&](auto m) {
        attn_partial_k<decltype(m)::value><<<dim3(T * H, ns), 256, 0, s>>>(q, kcache, vcache, H, Hkv, D, pos0, scale, part_o, part_ml, ns);
    });
    attn_combine_k<<<T * H, D, 0, s>>>(part_o, part_ml, qfull_gate, out, H, D, ns);
}

// One warp per (t, h); D = 256 (8 dims per lane). Online softmax over the causal keys, then the output gate.
template <int Q8>
__global__ void attn_prefill_k(const float * q, const half * kc, const half * vc, const float * qfull, float * out,
                               int T, int H, int Hkv, int D, int pos0, float scale) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= T * H) return;
    const int t = w / H, h = w % H, hk = h / (H / Hkv);
    float qv[8];
    const float * qp = q + ((int64_t) t * H + h) * D + lane * 8;
#pragma unroll
    for (int d = 0; d < 8; ++d) qv[d] = qp[d] * scale;
    float m = -FLT_MAX, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int n_kv = pos0 + t + 1;
    for (int key = 0; key < n_kv; ++key) {
        const uint4 kraw = kv_load8<Q8>(kc, (int64_t) key * Hkv + hk, D, lane * 8);
        const half2 * k2 = (const half2 *) &kraw;
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float2 f = __half22float2(k2[d]);
            s += qv[2 * d] * f.x + qv[2 * d + 1] * f.y;
        }
        s = warp_sum(s);
        const float mn = fmaxf(m, s);
        const float corr = __expf(m - mn), p = __expf(s - mn);
        l = l * corr + p;
        const uint4 vraw = kv_load8<Q8>(vc, (int64_t) key * Hkv + hk, D, lane * 8);
        const half2 * v2 = (const half2 *) &vraw;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float2 f = __half22float2(v2[d]);
            acc[2 * d] = acc[2 * d] * corr + p * f.x;
            acc[2 * d + 1] = acc[2 * d + 1] * corr + p * f.y;
        }
        m = mn;
    }
    const float * gate = qfull + ((int64_t) t * H + h) * 2 * D + D + lane * 8;
    float * o = out + ((int64_t) t * H + h) * D + lane * 8;
#pragma unroll
    for (int d = 0; d < 8; ++d) o[d] = acc[d] / l * sigmoidf_(gate[d]);
}
void attention_prefill(const float * q, const half * kcache, const half * vcache, const float * qfull_gate,
                       float * out, int T, int H, int Hkv, int D, int pos0, float scale, cudaStream_t s) {
    if (D != 256) { fprintf(stderr, "attention_prefill: head dim %d unsupported\n", D); abort(); }
    const int warps = T * H;
    kv_dispatch(kv_mode(), [&](auto m) {
        attn_prefill_k<decltype(m)::value><<<(warps + 7) / 8, 256, 0, s>>>(q, kcache, vcache, qfull_gate, out, T, H, Hkv, D, pos0, scale);
    });
}

// ------------------------------------------------------------------------------------------- routing
// one warp per token, n_exp <= 1024: softmax over all experts, top-k by repeated warp argmax
template <int PER>
__global__ void route_topk_k(const float * logits, int n_exp, int k, int32_t * ids, float * w, float w_scale) {
    route_topk_warp<PER>(logits, n_exp, k, ids, w, w_scale, blockIdx.x, threadIdx.x);
}
void route_topk(const float * logits, int T, int n_exp, int k, int32_t * ids, float * w, float w_scale,
                cudaStream_t s) {
    if (n_exp > 1024 || k > 32) { fprintf(stderr, "route_topk: unsupported shape\n"); abort(); }
    if (n_exp <= 256) route_topk_k<8><<<T, 32, 0, s>>>(logits, n_exp, k, ids, w, w_scale);
    else if (n_exp <= 512) route_topk_k<16><<<T, 32, 0, s>>>(logits, n_exp, k, ids, w, w_scale);
    else route_topk_k<32><<<T, 32, 0, s>>>(logits, n_exp, k, ids, w, w_scale);
}

// ------------------------------------------------------------------------------------------- PLE
// one block per (t, stream)
__global__ void ple_gate_k(const float * key, const float * res, const float * value, const float * wk,
                           const float * wq, const float * wc, float * gated, float * normalized, int hc, int E,
                           float eps) {
    __shared__ float sh[32];
    const int t = blockIdx.x / hc, s = blockIdx.x % hc;
    const float * kr = key + ((int64_t) t * hc + s) * E;
    const float * qr = res + ((int64_t) t * hc + s) * E;
    float sk = 0.f, sq = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) { sk += kr[i] * kr[i]; sq += qr[i] * qr[i]; }
    sk = block_sum(sk, sh);
    sq = block_sum(sq, sh);
    const float ik = rsqrtf(sk / E + eps), iq = rsqrtf(sq / E + eps);
    float dot = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) dot += (kr[i] * ik * wk[s * E + i]) * (qr[i] * iq * wq[s * E + i]);
    dot = block_sum(dot, sh) / sqrtf((float) E);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float sg = dot > 0.f ? 1.f : (dot < 0.f ? -1.f : 0.f);
    const float gate = sigmoidf_(sg * mag);
    float * gr = gated + ((int64_t) t * hc + s) * E;
    float sg2 = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = value[(int64_t) t * E + i] * gate;
        gr[i] = v;
        sg2 += v * v;
    }
    sg2 = block_sum(sg2, sh);
    const float ig = rsqrtf(sg2 / E + eps);
    float * nr = normalized + ((int64_t) t * hc + s) * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) nr[i] = gr[i] * ig * wc[s * E + i];
}
void ple_gate(const float * key, const float * res, const float * value, const float * w_key, const float * w_query,
              const float * w_conv, float * gated, float * normalized, int T, int hc, int E, float eps,
              cudaStream_t s) {
    ple_gate_k<<<T * hc, 256, 0, s>>>(key, res, value, w_key, w_query, w_conv, gated, normalized, hc, E, eps);
}

__global__ void ple_conv_add_k(float * res, const float * gated, const float * hn, const half * w, int C, int K,
                               int dil) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int hist = (K - 1) * dil;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += __half2float(w[c * K + k]) * hn[(int64_t) (hist + t - (K - 1 - k) * dil) * C + c];
    const int64_t i = (int64_t) t * C + c;
    res[i] += gated[i] + siluf_(acc);
}
void ple_conv_add(float * res, const float * gated, const float * hist_new, const half * w, int T, int C, int K,
                  int dil, cudaStream_t s) {
    ple_conv_add_k<<<dim3(nblk(C, 256), T), 256, 0, s>>>(res, gated, hist_new, w, C, K, dil);
}

// ------------------------------------------------------------------------------------------- head
__global__ void argmax_k(const float * lg, int n, int32_t * out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float * x = lg + (int64_t) blockIdx.x * n;
    float best = -FLT_MAX;
    int idx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (x[i] > best) { best = x[i]; idx = i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, best, o);
        const int oi = __shfl_xor_sync(0xffffffff, idx, o);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { bv[wid] = best; bi[wid] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int q = 1; q < (int) (blockDim.x >> 5); ++q)
            if (bv[q] > bv[0] || (bv[q] == bv[0] && bi[q] < bi[0])) { bv[0] = bv[q]; bi[0] = bi[q]; }
        out[blockIdx.x] = bi[0];
    }
}
// float -> unsigned with the same order (negative values flipped entirely, positive ones get the top bit)
__device__ __forceinline__ unsigned order_key(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One block (1024 threads) per row: radix select of the K-th largest key (8 bits at a time from the top), then
// everything above it and the lowest-index equal ones (each thread scans a contiguous range; block scans place
// the picks). The same selection as qsa_topk_k, on order-preserving keys.
// the selection of one row (one block of 1024): ids are positions in `row` + id_off, or idmap[position] when given
__device__ void topk_select(const float * row, int n, int K, int32_t * oid, float * ov, const int32_t * idmap, int id_off) {
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0, mask = 0, want = K;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned v = order_key(row[i]);
            if ((v & mask) == prefix) atomicAdd(&hist[(v >> shift) & 255], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {   // the digit whose bin holds the want-th largest (256 bins: serial is fine)
            unsigned acc = 0;
            int d = 255;
            for (; d > 0; --d) {
                if (acc + hist[d] >= want) break;
                acc += hist[d];
            }
            prefix_s = prefix | ((unsigned) d << shift);
            want_s = want - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    __shared__ int sa[1024], se[1024];
    __shared__ int wa[32], we[32];
    const int per = (n + blockDim.x - 1) / blockDim.x;
    const int b0 = threadIdx.x * per, b1 = min(n, b0 + per);
    int na = 0, ne = 0;
    for (int b = b0; b < b1; ++b) {
        const unsigned v = order_key(row[b]);
        na += v > prefix;
        ne += v == prefix;
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int a = na, e = ne;
    for (int o = 1; o < 32; o <<= 1) {
        const int va = __shfl_up_sync(0xffffffff, a, o), ve = __shfl_up_sync(0xffffffff, e, o);
        if (lane >= o) { a += va; e += ve; }
    }
    if (lane == 31) { wa[wid] = a; we[wid] = e; }
    __syncthreads();
    if (wid == 0) {
        const int nw = blockDim.x >> 5;
        int p = lane < nw ? wa[lane] : 0, q = lane < nw ? we[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            const int vp = __shfl_up_sync(0xffffffff, p, o), vq = __shfl_up_sync(0xffffffff, q, o);
            if (lane >= o) { p += vp; q += vq; }
        }
        if (lane < nw) { wa[lane] = p; we[lane] = q; }
    }
    __syncthreads();
    int ia = (wid ? wa[wid - 1] : 0) + a - na, ie = (wid ? we[wid - 1] : 0) + e - ne;
    for (int b = b0; b < b1; ++b) {
        const float f = row[b];
        const unsigned v = order_key(f);
        if (v > prefix) {
            const int slot = ia + min(ie, (int) want);
            oid[slot] = idmap ? idmap[b] : b + id_off;
            ov[slot] = f;
            ++ia;
        } else if (v == prefix) {
            if (ie < (int) want) {
                oid[ia + ie] = idmap ? idmap[b] : b + id_off;
                ov[ia + ie] = f;
            }
            ++ie;
        }
    }
}


__global__ void __launch_bounds__(1024) topk_rows_k(const float * x, int n, int K, int32_t * ids, float * vals) {
    const int t = blockIdx.x;
    topk_select(x + (int64_t) t * n, n, K, ids + (int64_t) t * K, vals + (int64_t) t * K, nullptr, 0);
}

// two stages for long rows: G blocks a row each select their chunk's top K (fewer than K: all of it, padded with
// -inf), then one block selects the row's top K from the G K candidates
namespace cutlass_opt {
__global__ void __launch_bounds__(1024) topk_part_k(const float * x, int n, int K, int chunk, int G, int32_t * cid,
                                                     float * cv) {
    const int t = blockIdx.y, g = blockIdx.x;
    const int c0 = g * chunk, len = max(0, min(chunk, n - c0));
    int32_t * oid = cid + ((int64_t) t * G + g) * K;
    float * ov = cv + ((int64_t) t * G + g) * K;
    if (len <= K) {
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            oid[i] = i < len ? c0 + i : 0;
            ov[i] = i < len ? x[(int64_t) t * n + c0 + i] : -FLT_MAX;
        }
        return;
    }
    topk_select(x + (int64_t) t * n + c0, len, K, oid, ov, nullptr, c0);
}
}  // namespace cutlass_opt
using cutlass_opt::topk_part_k;
__global__ void __launch_bounds__(1024) topk_merge_k(const int32_t * cid, const float * cv, int GK, int K, int32_t * ids,
                                                      float * vals) {
    const int t = blockIdx.x;
    topk_select(cv + (int64_t) t * GK, GK, K, ids + (int64_t) t * K, vals + (int64_t) t * K, cid + (int64_t) t * GK, 0);
}

void topk_rows(const float * x, int T, int n, int K, int32_t * ids, float * vals, cudaStream_t s) {
    if (T <= 0 || K <= 0) return;
    // one block a row reads a long row 6 times from one SM (a 200K vocabulary: ~530 us); split it over G blocks
    const int G = std::max(1, std::min(64, n / (4 * K)));
    if (G < 4 || getenv("BNK_TOPK_1BLOCK")) {
        topk_rows_k<<<T, 1024, 0, s>>>(x, n, K, ids, vals);
        return;
    }
    const int chunk = (n + G - 1) / G;
    // the candidates' scratch, per device: 8 MiB at first (16 rows of K = 1,024), grown when a call needs more, never
    // inside a capture (the callers' first call of a size runs eagerly). A buffer outgrown is NOT freed: a captured
    // graph (the Inkling drafter's) holds its address, and the engine's larger sampling top-k on the same GPU after
    // the capture freed it under the graph (an illegal access on the next replay)
    static thread_local std::vector<std::pair<void *, size_t>> scratch(16, {nullptr, 0});
    int dev = 0;
    cudaGetDevice(&dev);
    auto & sc = scratch[dev & 15];
    const size_t need = (size_t) T * G * K * 8;
    if (need > sc.second) {
        // the scratch is per thread and device, so a thread's first call on a device can come inside a capture (the
        // 27B's DFlash2 head on the peer GPU: every request failed with "topk_rows: scratch" and lost the context).
        // cudaMalloc is not a stream operation: relaxed capture mode lets it run there (never freed, see above)
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        cudaThreadExchangeStreamCaptureMode(&mode);
        const size_t bytes = std::max(need, (size_t) 8 << 20);
        const cudaError_t e = cudaMalloc(&sc.first, bytes);
        cudaThreadExchangeStreamCaptureMode(&mode);
        if (e != cudaSuccess) throw std::runtime_error(std::string("topk_rows: scratch (") + cudaGetErrorString(e) + ")");
        sc.second = bytes;
    }
    int32_t * cid = (int32_t *) sc.first;
    float * cv = (float *) ((char *) sc.first + (size_t) T * G * K * 4);
    topk_part_k<<<dim3(G, T), 1024, 0, s>>>(x, n, K, chunk, G, cid, cv);
    topk_merge_k<<<T, 1024, 0, s>>>(cid, cv, G * K, K, ids, vals);
}

// z[t] = sum of exp((x - max) / temp) over row t's values within 30 nats of its max, as the host sampler sums them:
// the division rounded as on the host, exp and the sum in double (fast-math's expf would differ)
namespace cutlass_opt {
__global__ void row_expsum_k(const float * x, int n, float temp, double * z) {
    __shared__ float bm[32];
    __shared__ double bs[32];
    const float * row = x + (size_t) blockIdx.x * n;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float m = -FLT_MAX;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) bm[wid] = m;
    __syncthreads();
    m = bm[0];
    for (int q = 1; q < nw; ++q) m = fmaxf(m, bm[q]);
    double sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = __fdiv_rn(__fsub_rn(row[i], m), temp);
        if (d > -30.f) sum += exp((double) d);
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    if (lane == 0) bs[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int q = 1; q < nw; ++q) sum += bs[q];
        z[blockIdx.x] = sum;
    }
}
}  // namespace cutlass_opt
using cutlass_opt::row_expsum_k;

void row_expsum(const float * x, int T, int n, float temp, double * z, cudaStream_t s) {
    if (T <= 0) return;
    row_expsum_k<<<T, 1024, 0, s>>>(x, n, temp, z);
}

__device__ float g_ar_m[8][96];
__device__ int g_ar_i[8][96];
__global__ void argmax_rows_part_k(const float * __restrict__ lg, int n) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int row = blockIdx.y;
    const float * x = lg + (int64_t) row * n;
    float best = -FLT_MAX;
    int idx = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (x[i] > best) { best = x[i]; idx = i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, best, o);
        const int oi = __shfl_xor_sync(0xffffffff, idx, o);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { bv[wid] = best; bi[wid] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int q = 1; q < (int) (blockDim.x >> 5); ++q)
            if (bv[q] > bv[0] || (bv[q] == bv[0] && bi[q] < bi[0])) { bv[0] = bv[q]; bi[0] = bi[q]; }
        g_ar_m[row][blockIdx.x] = bv[0];
        g_ar_i[row][blockIdx.x] = bi[0];
    }
}
__global__ void argmax_rows_fin_k(int nb, int T, int32_t * out) {
    const int row = threadIdx.x;
    if (row >= T) return;
    float M = g_ar_m[row][0];
    int I = g_ar_i[row][0];
    for (int b = 1; b < nb; ++b)
        if (g_ar_m[row][b] > M || (g_ar_m[row][b] == M && g_ar_i[row][b] < I)) { M = g_ar_m[row][b]; I = g_ar_i[row][b]; }
    out[row] = I;
}
void argmax_rows(const float * logits, int T, int n, int32_t * out, cudaStream_t s) {
    if (n >= 32768 && T >= 1 && T <= 8) {
        const int nb = std::min(96, (n + 255) / 256);
        argmax_rows_part_k<<<dim3(nb, T), 256, 0, s>>>(logits, n);
        argmax_rows_fin_k<<<1, 32, 0, s>>>(nb, T, out);
        return;
    }
    argmax_k<<<T, 1024, 0, s>>>(logits, n, out);
}

__global__ void argmax_prob_k(const float * x, int n, int32_t * out, float * prob) {
    __shared__ float bv[32], sh[32];
    __shared__ int bi[32];
    float best = -FLT_MAX;
    int idx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (x[i] > best) { best = x[i]; idx = i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, best, o);
        const int oi = __shfl_xor_sync(0xffffffff, idx, o);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { bv[wid] = best; bi[wid] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int q = 1; q < (int) (blockDim.x >> 5); ++q)
            if (bv[q] > bv[0] || (bv[q] == bv[0] && bi[q] < bi[0])) { bv[0] = bv[q]; bi[0] = bi[q]; }
    }
    __syncthreads();
    const float mx = bv[0];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += __expf(x[i] - mx);
    s = block_sum(s, sh);
    if (threadIdx.x == 0) {
        out[0] = bi[0];
        prob[0] = 1.f / s;
    }
}
// Many-block version: each block its local max (lowest index on ties) and sum of exp relative to it; one small
// block combines them (sum_b s_b * exp(m_b - M)). Partials live in fixed device memory: graph-capture safe, and
// only the drafter (one stream) calls this.
constexpr int kAmaxBlocks = 96;
__device__ float g_amax_m[kAmaxBlocks], g_amax_s[kAmaxBlocks];
__device__ int g_amax_i[kAmaxBlocks];
__global__ void argmax_prob_part_k(const float * x, int n) {
    __shared__ float bv[32], sh[32];
    __shared__ int bi[32];
    float best = -FLT_MAX;
    int idx = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (x[i] > best) { best = x[i]; idx = i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, best, o);
        const int oi = __shfl_xor_sync(0xffffffff, idx, o);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { bv[wid] = best; bi[wid] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int q = 1; q < (int) (blockDim.x >> 5); ++q)
            if (bv[q] > bv[0] || (bv[q] == bv[0] && bi[q] < bi[0])) { bv[0] = bv[q]; bi[0] = bi[q]; }
    }
    __syncthreads();
    const float mx = bv[0];
    float s = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) s += __expf(x[i] - mx);
    s = block_sum(s, sh);
    if (threadIdx.x == 0) {
        g_amax_m[blockIdx.x] = mx;
        g_amax_i[blockIdx.x] = bi[0];
        g_amax_s[blockIdx.x] = s;
    }
}
__global__ void argmax_prob_fin_k(int nb, int32_t * out, float * prob) {
    if (threadIdx.x != 0) return;
    float M = g_amax_m[0];
    int I = g_amax_i[0];
    for (int b = 1; b < nb; ++b)
        if (g_amax_m[b] > M || (g_amax_m[b] == M && g_amax_i[b] < I)) { M = g_amax_m[b]; I = g_amax_i[b]; }
    float s = 0.f;
    for (int b = 0; b < nb; ++b) s += g_amax_s[b] * __expf(g_amax_m[b] - M);
    out[0] = I;
    prob[0] = 1.f / s;
}
// T rows at once: partials [row][block] in fixed device memory (the drafter's batched rounds; one stream)
constexpr int kAmaxRows = 8;
__device__ float g_amr_m[kAmaxRows][kAmaxBlocks], g_amr_s[kAmaxRows][kAmaxBlocks];
__device__ int g_amr_i[kAmaxRows][kAmaxBlocks];
__global__ void argmax_prob_rows_part_k(const float * logits, int n) {
    __shared__ float bv[32], sh[32];
    __shared__ int bi[32];
    const int row = blockIdx.y;
    const float * x = logits + (int64_t) row * n;
    float best = -FLT_MAX;
    int idx = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (x[i] > best) { best = x[i]; idx = i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, best, o);
        const int oi = __shfl_xor_sync(0xffffffff, idx, o);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { bv[wid] = best; bi[wid] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int q = 1; q < (int) (blockDim.x >> 5); ++q)
            if (bv[q] > bv[0] || (bv[q] == bv[0] && bi[q] < bi[0])) { bv[0] = bv[q]; bi[0] = bi[q]; }
    }
    __syncthreads();
    const float mx = bv[0];
    float s = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) s += __expf(x[i] - mx);
    s = block_sum(s, sh);
    if (threadIdx.x == 0) {
        g_amr_m[row][blockIdx.x] = mx;
        g_amr_i[row][blockIdx.x] = bi[0];
        g_amr_s[row][blockIdx.x] = s;
    }
}
__global__ void argmax_prob_rows_fin_k(int nb, int T, int32_t * out, float * prob) {
    const int row = threadIdx.x;
    if (row >= T) return;
    float M = g_amr_m[row][0];
    int I = g_amr_i[row][0];
    for (int b = 1; b < nb; ++b)
        if (g_amr_m[row][b] > M || (g_amr_m[row][b] == M && g_amr_i[row][b] < I)) { M = g_amr_m[row][b]; I = g_amr_i[row][b]; }
    float s = 0.f;
    for (int b = 0; b < nb; ++b) s += g_amr_s[row][b] * __expf(g_amr_m[row][b] - M);
    out[row] = I;
    prob[row] = 1.f / s;
}
void argmax_prob_rows(const float * logits, int n, int T, int32_t * id, float * prob, cudaStream_t s) {
    if (T < 1 || T > kAmaxRows) throw std::runtime_error("argmax_prob_rows: 1..8 rows");
    const int nb = std::min(kAmaxBlocks, std::max(1, (n + 2047) / 2048));
    argmax_prob_rows_part_k<<<dim3(nb, T), 256, 0, s>>>(logits, n);
    argmax_prob_rows_fin_k<<<1, 32, 0, s>>>(nb, T, id, prob);
}

__global__ void map_ids_k(int32_t * ids, const int32_t * map, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T) ids[i] = map[ids[i]];
}
void map_ids(int32_t * ids, const int32_t * map, int T, cudaStream_t s) {
    if (T <= 0) return;
    map_ids_k<<<(T + 255) / 256, 256, 0, s>>>(ids, map, T);
}

void argmax_prob(const float * logits, int n, int32_t * id, float * prob, cudaStream_t s) {
    static const bool one = getenv("BNK_ARGMAX_ONE") != nullptr;
    if (one) {
        argmax_prob_k<<<1, 1024, 0, s>>>(logits, n, id, prob);
        return;
    }
    const int nb = std::min(kAmaxBlocks, std::max(1, (n + 2047) / 2048));
    argmax_prob_part_k<<<nb, 256, 0, s>>>(logits, n);
    argmax_prob_fin_k<<<1, 32, 0, s>>>(nb, id, prob);
}

__global__ void add_bcast_k(float * R, const float * e, int hc, int E) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hc * E; i += gridDim.x * blockDim.x)
        R[(int64_t) t * hc * E + i] += e[(int64_t) t * E + i % E];
}
void add_bcast_streams(float * R, const float * e, int T, int hc, int E, cudaStream_t s) {
    add_bcast_k<<<dim3(nblk(hc * E, 256), T), 256, 0, s>>>(R, e, hc, E);
}

__global__ void gather_bytes_rows_k(const uint8_t * src, size_t rb, const int32_t * ids, int n, uint8_t * dst) {
    const uint4 * sp = (const uint4 *) (src + (size_t) ids[blockIdx.x] * rb);
    uint4 * dp = (uint4 *) (dst + (size_t) blockIdx.x * rb);
    for (size_t k = threadIdx.x; k < rb / 16; k += blockDim.x) dp[k] = sp[k];
}
void gather_bytes_rows(const uint8_t * src, size_t row_bytes, const int32_t * ids, int n, uint8_t * dst, cudaStream_t s) {
    if (n > 0) gather_bytes_rows_k<<<n, 256, 0, s>>>(src, row_bytes, ids, n, dst);
}

__global__ void map_id_k(int32_t * id, const int32_t * table) { id[0] = table[id[0]]; }
void map_id(int32_t * id, const int32_t * table, cudaStream_t s) { map_id_k<<<1, 1, 0, s>>>(id, table); }

// ---- hot-loadable rank-1 output projection (abliteration)
template <bool PerRow>
__global__ void project_out_rows_k(float * __restrict__ y, const float * __restrict__ u,
                                   const float * __restrict__ alphas, int E, float alpha_scalar) {
    const int t = blockIdx.x;
    const float alpha = PerRow ? alphas[t] : alpha_scalar;
    if (alpha == 0.f) return;
    __shared__ float sh[32];
    float * row = y + (int64_t) t * E;
    float acc = 0.f;
    if ((E & 3) == 0 && (((uintptr_t) row | (uintptr_t) u) & 15) == 0) {
        const int E4 = E >> 2;
        const float4 * r4 = (const float4 *) row;
        const float4 * u4 = (const float4 *) u;
        for (int i = threadIdx.x; i < E4; i += blockDim.x) {
            const float4 rv = r4[i], uv = u4[i];
            acc += rv.x * uv.x + rv.y * uv.y + rv.z * uv.z + rv.w * uv.w;
        }
        const float scale = alpha * block_sum(acc, sh);
        float4 * rw4 = (float4 *) row;
        for (int i = threadIdx.x; i < E4; i += blockDim.x) {
            float4 rv = rw4[i];
            const float4 uv = u4[i];
            rv.x -= scale * uv.x;
            rv.y -= scale * uv.y;
            rv.z -= scale * uv.z;
            rv.w -= scale * uv.w;
            rw4[i] = rv;
        }
    } else {
        for (int i = threadIdx.x; i < E; i += blockDim.x) acc += row[i] * u[i];
        const float scale = alpha * block_sum(acc, sh);
        for (int i = threadIdx.x; i < E; i += blockDim.x) row[i] -= scale * u[i];
    }
}
void project_out_rows(float * y, const float * u, int T, int E, float alpha, cudaStream_t s) {
    if (T <= 0 || alpha == 0.f) return;
    project_out_rows_k<false><<<T, 256, 0, s>>>(y, u, nullptr, E, alpha);
}
void project_out_rows_per_row(float * y, const float * u, const float * alphas, int T, int E, cudaStream_t s) {
    if (T <= 0) return;
    project_out_rows_k<true><<<T, 256, 0, s>>>(y, u, alphas, E, 0.f);
}

}  // namespace bnk
