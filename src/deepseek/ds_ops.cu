#include "kernels/gemm.h"
#include "deepseek/ds_ops.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <mma.h>

#include "core/util.h"
#include "kernels/actq.cuh"
#include "kernels/bnkv.cuh"
#include "kernels/bnkv.h"
#include "kernels/cutlass_opt.cuh"
#include "kernels/route.cuh"
#include "kernels/ops.h"

namespace bnk {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// every thread gets the block's total; sh: 32 floats; blockDim.x a multiple of 32
__device__ __forceinline__ float block_sum(float v, float * sh) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = l < nw ? sh[l] : 0.f;
    return warp_sum(r);
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + __expf(-x)); }

// the rotation angle of pair i at `pos`: reduced in double (positions reach a million, fp32 would lose the angle)
__device__ __forceinline__ void rot_sc(int pos, const float * inv_freq, int i, float & sn, float & cs) {
    const double th = fmod((double) pos * (double) inv_freq[i], 6.283185307179586);
    sincosf((float) th, &sn, &cs);
}

}  // namespace

std::vector<float> ds_rope_inv_freq(int n_rot, float base, float factor, int yarn_orig, float beta_fast, float beta_slow) {
    const int half = n_rot / 2;
    std::vector<double> f(half);
    for (int i = 0; i < half; ++i) f[i] = pow((double) base, -2.0 * i / n_rot);
    if (yarn_orig > 0 && factor != 1.f) {
        auto cd = [&](double rot) { return n_rot * log(yarn_orig / (rot * 2 * M_PI)) / (2 * log((double) base)); };
        const int low = std::max((int) floor(cd(beta_fast)), 0), high = std::min((int) ceil(cd(beta_slow)), n_rot - 1);
        for (int i = 0; i < half; ++i) {
            double ramp = ((double) i - low) / std::max((double) (high - low), 1e-3);
            ramp = std::min(1.0, std::max(0.0, ramp));
            const double smooth = 1.0 - ramp;
            f[i] = f[i] / factor * (1.0 - smooth) + f[i] * smooth;
        }
    }
    std::vector<float> out(half);
    for (int i = 0; i < half; ++i) out[i] = (float) f[i];
    return out;
}

// ------------------------------------------------------------------------------------------ hyper-connections
// block per token, 1024 threads: warp j < MIX takes mixer row j, the warps after it the sum of squares
template <int HC>
__global__ void __launch_bounds__(1024) hc_mixes_k(const float * __restrict__ res, const float * __restrict__ fn,
                                                   const float * __restrict__ scale, const float * __restrict__ base,
                                                   float * pre, float * post, float * comb, int E, float eps, float hc_eps,
                                                   int iters) {
    constexpr int MIX = (2 + HC) * HC;
    __shared__ float m[MIX];
    __shared__ float ssh[32];
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int64_t D = (int64_t) HC * E;
    const float * x = res + (int64_t) t * D;
    if (w < MIX) {
        const float * row = fn + (int64_t) w * D;
        float acc = 0.f;
        for (int64_t i = lane; i < D; i += 32) acc += row[i] * x[i];
        acc = warp_sum(acc);
        if (lane == 0) m[w] = acc;
    } else {
        float ss = 0.f;
        for (int64_t i = (int64_t) (w - MIX) * 32 + lane; i < D; i += (int64_t) (nw - MIX) * 32) ss += x[i] * x[i];
        ss = warp_sum(ss);
        if (lane == 0) ssh[w - MIX] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ss = 0.f;
        for (int i = 0; i < nw - MIX; ++i) ss += ssh[i];
        const float r = rsqrtf(ss / (float) D + eps);
        float c[HC][HC];
        for (int s = 0; s < HC; ++s) {
            pre[t * HC + s] = sigmoidf_(m[s] * r * scale[0] + base[s]) + hc_eps;
            post[t * HC + s] = 2.f * sigmoidf_(m[HC + s] * r * scale[1] + base[HC + s]);
        }
        for (int j = 0; j < HC; ++j) {
            float mx = -FLT_MAX;
            for (int k = 0; k < HC; ++k) {
                c[j][k] = m[2 * HC + j * HC + k] * r * scale[2] + base[2 * HC + j * HC + k];
                mx = fmaxf(mx, c[j][k]);
            }
            float sum = 0.f;
            for (int k = 0; k < HC; ++k) { c[j][k] = __expf(c[j][k] - mx); sum += c[j][k]; }
            for (int k = 0; k < HC; ++k) c[j][k] = c[j][k] / sum + hc_eps;
        }
        for (int it = 0; it < iters; ++it) {
            if (it > 0)
                for (int j = 0; j < HC; ++j) {
                    float s = 0.f;
                    for (int k = 0; k < HC; ++k) s += c[j][k];
                    for (int k = 0; k < HC; ++k) c[j][k] /= (s + hc_eps);
                }
            for (int k = 0; k < HC; ++k) {
                float s = 0.f;
                for (int j = 0; j < HC; ++j) s += c[j][k];
                for (int j = 0; j < HC; ++j) c[j][k] /= (s + hc_eps);
            }
        }
        for (int j = 0; j < HC; ++j)
            for (int k = 0; k < HC; ++k) comb[(t * HC + j) * HC + k] = c[j][k];
    }
}

// Small windows: one block per token reads the 2 MB mixer matrix alone (85 us on one SM). Instead block (t, j) takes
// mixer row j (j = MIX: the sum of squares) into a scratch of MIX + 1 floats per token, and a second kernel does the
// sigmoids and the Sinkhorn iterations from it.
// the finish from the scratch's MIX + 1 dots of token t (one thread)
template <int HC>
__device__ __forceinline__ void hc_mix_finish(const float * __restrict__ m, const float * __restrict__ scale,
                                              const float * __restrict__ base, float * pre, float * post, float * comb, int t,
                                              int E, float eps, float hc_eps, int iters) {
    constexpr int MIX = (2 + HC) * HC;
    const float r = rsqrtf(__ldcg(m + MIX) / (float) ((int64_t) HC * E) + eps);
    float c[HC][HC];
    for (int s = 0; s < HC; ++s) {
        pre[t * HC + s] = sigmoidf_(__ldcg(m + s) * r * scale[0] + base[s]) + hc_eps;
        post[t * HC + s] = 2.f * sigmoidf_(__ldcg(m + HC + s) * r * scale[1] + base[HC + s]);
    }
    for (int j = 0; j < HC; ++j) {
        float mx = -FLT_MAX;
        for (int k = 0; k < HC; ++k) {
            c[j][k] = __ldcg(m + 2 * HC + j * HC + k) * r * scale[2] + base[2 * HC + j * HC + k];
            mx = fmaxf(mx, c[j][k]);
        }
        float sum = 0.f;
        for (int k = 0; k < HC; ++k) { c[j][k] = __expf(c[j][k] - mx); sum += c[j][k]; }
        for (int k = 0; k < HC; ++k) c[j][k] = c[j][k] / sum + hc_eps;
    }
    for (int it = 0; it < iters; ++it) {
        if (it > 0)
            for (int j = 0; j < HC; ++j) {
                float s = 0.f;
                for (int k = 0; k < HC; ++k) s += c[j][k];
                for (int k = 0; k < HC; ++k) c[j][k] /= (s + hc_eps);
            }
        for (int k = 0; k < HC; ++k) {
            float s = 0.f;
            for (int j = 0; j < HC; ++j) s += c[j][k];
            for (int j = 0; j < HC; ++j) c[j][k] /= (s + hc_eps);
        }
    }
    for (int j = 0; j < HC; ++j)
        for (int k = 0; k < HC; ++k) comb[(t * HC + j) * HC + k] = c[j][k];
}
// cnt: a counter per token (zero between calls): the last of a token's MIX + 1 blocks runs the finish, so the two
// launches became one (the counter's reset is its own)
template <int HC>
__global__ void __launch_bounds__(256) hc_mix_dots_k(const float * __restrict__ res, const float * __restrict__ fn, float * scratch,
                                                     unsigned * cnt, const float * __restrict__ scale, const float * __restrict__ base,
                                                     float * pre, float * post, float * comb, int E, float eps, float hc_eps, int iters) {
    constexpr int MIX = (2 + HC) * HC;
    __shared__ float part[8];
    __shared__ int s_last;
    const int t = blockIdx.x, j = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t D = (int64_t) HC * E;
    const float4 * x = (const float4 *) (res + (int64_t) t * D);
    float acc = 0.f;
    if (j < MIX) {
        const float4 * row = (const float4 *) (fn + (int64_t) j * D);
        for (int64_t i = threadIdx.x; i < D / 4; i += 256) {
            const float4 a = row[i], b = x[i];
            acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int64_t i = threadIdx.x; i < D / 4; i += 256) {
            const float4 b = x[i];
            acc += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) part[w] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < 8; ++i) s += part[i];
        scratch[t * (MIX + 1) + j] = s;
        __threadfence();
        s_last = atomicAdd(&cnt[t], 1u) == (unsigned) MIX;
    }
    __syncthreads();
    if (s_last && threadIdx.x == 0) {
        __threadfence();
        hc_mix_finish<HC>(scratch + t * (MIX + 1), scale, base, pre, post, comb, t, E, eps, hc_eps, iters);
        cnt[t] = 0;
    }
}

void ds_hc_mixes(const float * res, const float * fn, const float * scale, const float * base, float * pre, float * post,
                 float * comb, int T, int hc, int E, float eps, float hc_eps, int iters, cudaStream_t s, float * scratch) {
    if (hc != 4) throw std::runtime_error("ds_hc_mixes: hc must be 4");
    if (scratch && T <= kDsMixSlots && (hc * E) % 4 == 0) {
        unsigned * cnt = (unsigned *) (scratch + kDsMixSlots * 25);
        hc_mix_dots_k<4><<<dim3(T, 25), 256, 0, s>>>(res, fn, scratch, cnt, scale, base, pre, post, comb, E, eps, hc_eps, iters);
        return;
    }
    hc_mixes_k<4><<<T, 1024, 0, s>>>(res, fn, scale, base, pre, post, comb, E, eps, hc_eps, iters);
}

__global__ void hc_pre_k(const float * res, const float * pre, float * out, int hc, int E) {
    const int t = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    float acc = 0.f;
    for (int s = 0; s < hc; ++s) acc += pre[t * hc + s] * res[((int64_t) t * hc + s) * E + e];
    out[(int64_t) t * E + e] = acc;
}
void ds_hc_pre(const float * res, const float * pre, float * out, int T, int hc, int E, cudaStream_t s) {
    hc_pre_k<<<dim3((E + 255) / 256, T), 256, 0, s>>>(res, pre, out, hc, E);
}

// block per token: mixed = sum_s pre[s] res[s] (P float4 a thread, in registers), xn = rmsnorm(mixed) * w, and xn
// quantized (quant4_store: what quantize_act writes, bit for bit). Three launches were one each.
template <int HC, int P>
__global__ void hc_pre_norm_q_k(const float * __restrict__ res, const float * __restrict__ pre, const float * __restrict__ w,
                                float * mixed, float * xn, int E, float eps, ActQ8 q) {
    __shared__ float sh[32];
    const int t = blockIdx.x, n4 = E / 4;
    float pw[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) pw[s] = pre[t * HC + s];
    float4 v[P];
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        v[p] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < n4) {
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const float4 r = ((const float4 *) (res + ((int64_t) t * HC + s) * E))[i];
                v[p].x += pw[s] * r.x; v[p].y += pw[s] * r.y; v[p].z += pw[s] * r.z; v[p].w += pw[s] * r.w;
            }
            if (mixed) ((float4 *) (mixed + (int64_t) t * E))[i] = v[p];
        }
        ss += v[p].x * v[p].x + v[p].y * v[p].y + v[p].z * v[p].z + v[p].w * v[p].w;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / E + eps);
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        if (i < n4) {
            const float4 g = ((const float4 *) w)[i];
            const float4 o = make_float4(v[p].x * inv * g.x, v[p].y * inv * g.y, v[p].z * inv * g.z, v[p].w * inv * g.w);
            ((float4 *) (xn + (int64_t) t * E))[i] = o;
            quant4_store(o, (int64_t) t * E + 4 * i, q);
        }
    }
}
void ds_hc_pre_norm_q(const float * res, const float * pre, const float * w, float * mixed, float * xn, int T, int hc, int E,
                      float eps, ActQ8 & q, cudaStream_t s) {
    const int n4 = E / 4;
    int P = 1;
    while (P < 8 && (n4 + P - 1) / P > 512) P *= 2;
    const int threads = (n4 + P - 1) / P;
    // whole warps over whole quant blocks (every 8-lane group in or out of the row together), else the three launches
    if (hc != 4 || E % 128 || threads % 32 || threads * P != n4) {
        ds_hc_pre(res, pre, mixed, T, hc, E, s);
        rmsnorm_rows(mixed, w, xn, T, E, E, E, eps, s);
        quantize_act(xn, E, T, E, q, s);
        return;
    }
    q.T = T;
    q.cols = q.cols_pad = E;
    switch (P) {
        case 1: hc_pre_norm_q_k<4, 1><<<T, threads, 0, s>>>(res, pre, w, mixed, xn, E, eps, q); break;
        case 2: hc_pre_norm_q_k<4, 2><<<T, threads, 0, s>>>(res, pre, w, mixed, xn, E, eps, q); break;
        case 4: hc_pre_norm_q_k<4, 4><<<T, threads, 0, s>>>(res, pre, w, mixed, xn, E, eps, q); break;
        default: hc_pre_norm_q_k<4, 8><<<T, threads, 0, s>>>(res, pre, w, mixed, xn, E, eps, q);
    }
}

template <int HC>
__global__ void hc_post_k(const float * __restrict__ x, float * __restrict__ res, const float * __restrict__ post,
                          const float * __restrict__ comb, int E) {
    const int t = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    float old[HC];
#pragma unroll
    for (int j = 0; j < HC; ++j) old[j] = res[((int64_t) t * HC + j) * E + e];
    const float xv = x[(int64_t) t * E + e];
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        float v = post[t * HC + k] * xv;
#pragma unroll
        for (int j = 0; j < HC; ++j) v += comb[(t * HC + j) * HC + k] * old[j];
        res[((int64_t) t * HC + k) * E + e] = v;
    }
}
template <int HC>
__global__ void hc_post_vec4_k(const float * __restrict__ x, float * __restrict__ res, const float * __restrict__ post,
                               const float * __restrict__ comb, int E4) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E4) return;
    float4 old[HC];
#pragma unroll
    for (int j = 0; j < HC; ++j) old[j] = ((const float4 *) (res + ((int64_t) t * HC + j) * (E4 * 4)))[i];
    const float4 xv = ((const float4 *) (x + (int64_t) t * (E4 * 4)))[i];
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        const float pk = post[t * HC + k];
        float4 v = make_float4(pk * xv.x, pk * xv.y, pk * xv.z, pk * xv.w);
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float cjk = comb[(t * HC + j) * HC + k];
            v.x += cjk * old[j].x; v.y += cjk * old[j].y; v.z += cjk * old[j].z; v.w += cjk * old[j].w;
        }
        ((float4 *) (res + ((int64_t) t * HC + k) * (E4 * 4)))[i] = v;
    }
}
void ds_hc_post(const float * x, float * res, const float * post, const float * comb, int T, int hc, int E, cudaStream_t s) {
    if (hc != 4) throw std::runtime_error("ds_hc_post: hc must be 4");
    if ((E & 3) == 0) hc_post_vec4_k<4><<<dim3((E / 4 + 255) / 256, T), 256, 0, s>>>(x, res, post, comb, E / 4);
    else hc_post_k<4><<<dim3((E + 255) / 256, T), 256, 0, s>>>(x, res, post, comb, E);
}

// Fused decode mHC: updates res[t] in-place via (post, comb) + mixes into next_pre + rmsnorm + ActQ8 quant in ONE pass!
template <int HC, int P>
__global__ void hc_post_pre_norm_q_k(const float * __restrict__ x, float * __restrict__ res,
                                     const float * __restrict__ post, const float * __restrict__ comb,
                                     const float * __restrict__ next_pre, const float * __restrict__ w,
                                     float * mixed, float * xn, int E, float eps, ActQ8 q) {
    __shared__ float sh[32];
    const int t = blockIdx.x, n4 = E / 4;
    float po[HC], cb[HC][HC], np[HC];
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        po[k] = post[t * HC + k];
        np[k] = next_pre[t * HC + k];
#pragma unroll
        for (int j = 0; j < HC; ++j) cb[j][k] = comb[(t * HC + j) * HC + k];
    }
    float4 v[P];
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        v[p] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < n4) {
            float4 old[HC];
#pragma unroll
            for (int j = 0; j < HC; ++j) old[j] = ((const float4 *) (res + ((int64_t) t * HC + j) * E))[i];
            const float4 xv = ((const float4 *) (x + (int64_t) t * E))[i];
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                float4 nw = make_float4(po[k] * xv.x, po[k] * xv.y, po[k] * xv.z, po[k] * xv.w);
#pragma unroll
                for (int j = 0; j < HC; ++j) {
                    const float cjk = cb[j][k];
                    nw.x += cjk * old[j].x; nw.y += cjk * old[j].y; nw.z += cjk * old[j].z; nw.w += cjk * old[j].w;
                }
                ((float4 *) (res + ((int64_t) t * HC + k) * E))[i] = nw;
                const float nk = np[k];
                v[p].x += nk * nw.x; v[p].y += nk * nw.y; v[p].z += nk * nw.z; v[p].w += nk * nw.w;
            }
            if (mixed) ((float4 *) (mixed + (int64_t) t * E))[i] = v[p];
        }
        ss += v[p].x * v[p].x + v[p].y * v[p].y + v[p].z * v[p].z + v[p].w * v[p].w;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / E + eps);
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        if (i < n4) {
            const float4 g = ((const float4 *) w)[i];
            const float4 o = make_float4(v[p].x * inv * g.x, v[p].y * inv * g.y, v[p].z * inv * g.z, v[p].w * inv * g.w);
            ((float4 *) (xn + (int64_t) t * E))[i] = o;
            quant4_store(o, (int64_t) t * E + 4 * i, q);
        }
    }
}

void ds_hc_post_pre_norm_q(const float * x, float * res, const float * post, const float * comb, const float * next_pre,
                           const float * w, float * mixed, float * xn, int T, int hc, int E, float eps, ActQ8 & q,
                           cudaStream_t s) {
    const int n4 = E / 4;
    int P = 1;
    while (P < 8 && (n4 + P - 1) / P > 512) P *= 2;
    const int threads = (n4 + P - 1) / P;
    if (hc != 4 || E % 128 || threads % 32 || threads * P != n4) {
        ds_hc_post(x, res, post, comb, T, hc, E, s);
        ds_hc_pre_norm_q(res, next_pre, w, mixed, xn, T, hc, E, eps, q, s);
        return;
    }
    q.T = T;
    q.cols = q.cols_pad = E;
    switch (P) {
        case 1: hc_post_pre_norm_q_k<4, 1><<<T, threads, 0, s>>>(x, res, post, comb, next_pre, w, mixed, xn, E, eps, q); break;
        case 2: hc_post_pre_norm_q_k<4, 2><<<T, threads, 0, s>>>(x, res, post, comb, next_pre, w, mixed, xn, E, eps, q); break;
        case 4: hc_post_pre_norm_q_k<4, 4><<<T, threads, 0, s>>>(x, res, post, comb, next_pre, w, mixed, xn, E, eps, q); break;
        default: hc_post_pre_norm_q_k<4, 8><<<T, threads, 0, s>>>(x, res, post, comb, next_pre, w, mixed, xn, E, eps, q);
    }
}

// Fused prefill mHC: optional hc_post + hc_pre + rmsnorm + optional fp16 output + optional per-token res sum-of-squares!
template <int HC, int P, bool DoPost>
__global__ void hc_pre_norm_f16_k(const float * __restrict__ x, float * __restrict__ res,
                                  const float * __restrict__ post, const float * __restrict__ comb,
                                  const float * __restrict__ next_pre, const float * __restrict__ w,
                                  float * xn, half * x16, float * res_ss, int E, float eps) {
    __shared__ float sh[32];
    const int t = blockIdx.x, n4 = E / 4;
    float po[HC], cb[HC][HC], np[HC];
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        np[k] = next_pre[t * HC + k];
        if constexpr (DoPost) {
            po[k] = post[t * HC + k];
#pragma unroll
            for (int j = 0; j < HC; ++j) cb[j][k] = comb[(t * HC + j) * HC + k];
        }
    }
    float4 v[P];
    float ss = 0.f, rss = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        v[p] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < n4) {
            if constexpr (DoPost) {
                float4 old[HC];
#pragma unroll
                for (int j = 0; j < HC; ++j) old[j] = ((const float4 *) (res + ((int64_t) t * HC + j) * E))[i];
                const float4 xv = ((const float4 *) (x + (int64_t) t * E))[i];
#pragma unroll
                for (int k = 0; k < HC; ++k) {
                    float4 nw = make_float4(po[k] * xv.x, po[k] * xv.y, po[k] * xv.z, po[k] * xv.w);
#pragma unroll
                    for (int j = 0; j < HC; ++j) {
                        const float cjk = cb[j][k];
                        nw.x += cjk * old[j].x; nw.y += cjk * old[j].y; nw.z += cjk * old[j].z; nw.w += cjk * old[j].w;
                    }
                    ((float4 *) (res + ((int64_t) t * HC + k) * E))[i] = nw;
                    if (res_ss) rss += nw.x * nw.x + nw.y * nw.y + nw.z * nw.z + nw.w * nw.w;
                    const float nk = np[k];
                    v[p].x += nk * nw.x; v[p].y += nk * nw.y; v[p].z += nk * nw.z; v[p].w += nk * nw.w;
                }
            } else {
#pragma unroll
                for (int k = 0; k < HC; ++k) {
                    const float4 nw = ((const float4 *) (res + ((int64_t) t * HC + k) * E))[i];
                    if (res_ss) rss += nw.x * nw.x + nw.y * nw.y + nw.z * nw.z + nw.w * nw.w;
                    const float nk = np[k];
                    v[p].x += nk * nw.x; v[p].y += nk * nw.y; v[p].z += nk * nw.z; v[p].w += nk * nw.w;
                }
            }
        }
        ss += v[p].x * v[p].x + v[p].y * v[p].y + v[p].z * v[p].z + v[p].w * v[p].w;
    }
    ss = block_sum(ss, sh);
    if (res_ss) {
        rss = block_sum(rss, sh);
        if (threadIdx.x == 0) res_ss[t] = rss;
    }
    const float inv = rsqrtf(ss / E + eps);
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        if (i < n4) {
            const float4 g = ((const float4 *) w)[i];
            const float4 o = make_float4(v[p].x * inv * g.x, v[p].y * inv * g.y, v[p].z * inv * g.z, v[p].w * inv * g.w);
            if (xn) ((float4 *) (xn + (int64_t) t * E))[i] = o;
            if (x16) {
                half * dst = x16 + (int64_t) t * E + 4 * i;
                *(half2 *) (dst) = __floats2half2_rn(o.x, o.y);
                *(half2 *) (dst + 2) = __floats2half2_rn(o.z, o.w);
            }
        }
    }
}

void ds_hc_post_pre_norm_f16(const float * x, float * res, const float * post, const float * comb, const float * next_pre,
                             const float * w, float * xn, half * x16, float * res_ss, int T, int hc, int E, float eps,
                             cudaStream_t s) {
    const int n4 = E / 4;
    int P = 1;
    while (P < 8 && (n4 + P - 1) / P > 512) P *= 2;
    const int threads = (n4 + P - 1) / P;
    if (hc != 4 || (E & 3) || threads % 32 || threads * P != n4) {
        ds_hc_post(x, res, post, comb, T, hc, E, s);
        if (xn) {
            ds_hc_pre(res, next_pre, xn, T, hc, E, s);
            rmsnorm_rows(xn, w, xn, T, E, E, E, eps, s);
            if (x16) f32_to_f16(xn, x16, (int64_t) T * E, s);
        }
        return;
    }
    switch (P) {
        case 1: hc_pre_norm_f16_k<4, 1, true><<<T, threads, 0, s>>>(x, res, post, comb, next_pre, w, xn, x16, res_ss, E, eps); break;
        case 2: hc_pre_norm_f16_k<4, 2, true><<<T, threads, 0, s>>>(x, res, post, comb, next_pre, w, xn, x16, res_ss, E, eps); break;
        case 4: hc_pre_norm_f16_k<4, 4, true><<<T, threads, 0, s>>>(x, res, post, comb, next_pre, w, xn, x16, res_ss, E, eps); break;
        default: hc_pre_norm_f16_k<4, 8, true><<<T, threads, 0, s>>>(x, res, post, comb, next_pre, w, xn, x16, res_ss, E, eps);
    }
}

void ds_hc_pre_norm_f16(const float * res, const float * pre, const float * w, float * xn, half * x16, float * res_ss,
                        int T, int hc, int E, float eps, cudaStream_t s) {
    const int n4 = E / 4;
    int P = 1;
    while (P < 8 && (n4 + P - 1) / P > 512) P *= 2;
    const int threads = (n4 + P - 1) / P;
    if (hc != 4 || (E & 3) || threads % 32 || threads * P != n4) {
        if (xn) {
            ds_hc_pre(res, pre, xn, T, hc, E, s);
            rmsnorm_rows(xn, w, xn, T, E, E, E, eps, s);
            if (x16) f32_to_f16(xn, x16, (int64_t) T * E, s);
        }
        return;
    }
    switch (P) {
        case 1: hc_pre_norm_f16_k<4, 1, false><<<T, threads, 0, s>>>(nullptr, const_cast<float *>(res), nullptr, nullptr, pre, w, xn, x16, res_ss, E, eps); break;
        case 2: hc_pre_norm_f16_k<4, 2, false><<<T, threads, 0, s>>>(nullptr, const_cast<float *>(res), nullptr, nullptr, pre, w, xn, x16, res_ss, E, eps); break;
        case 4: hc_pre_norm_f16_k<4, 4, false><<<T, threads, 0, s>>>(nullptr, const_cast<float *>(res), nullptr, nullptr, pre, w, xn, x16, res_ss, E, eps); break;
        default: hc_pre_norm_f16_k<4, 8, false><<<T, threads, 0, s>>>(nullptr, const_cast<float *>(res), nullptr, nullptr, pre, w, xn, x16, res_ss, E, eps);
    }
}

// Sinkhorn finish from precomputed dots[T][MIX] (and optional res_ss[T] or computed on-the-fly from res[T][HC*E]).
template <int HC>
__device__ __forceinline__ void hc_finish_from_dots(const float * __restrict__ m, float ss,
                                                    const float * __restrict__ scale, const float * __restrict__ base,
                                                    float * pre, float * post, float * comb, int t, int E, float eps,
                                                    float hc_eps, int iters) {
    const float r = rsqrtf(ss / (float) ((int64_t) HC * E) + eps);
    float c[HC][HC];
    for (int s = 0; s < HC; ++s) {
        pre[t * HC + s] = sigmoidf_(m[s] * r * scale[0] + base[s]) + hc_eps;
        post[t * HC + s] = 2.f * sigmoidf_(m[HC + s] * r * scale[1] + base[HC + s]);
    }
    for (int j = 0; j < HC; ++j) {
        float mx = -FLT_MAX;
        for (int k = 0; k < HC; ++k) {
            c[j][k] = m[2 * HC + j * HC + k] * r * scale[2] + base[2 * HC + j * HC + k];
            mx = fmaxf(mx, c[j][k]);
        }
        float sum = 0.f;
        for (int k = 0; k < HC; ++k) { c[j][k] = __expf(c[j][k] - mx); sum += c[j][k]; }
        for (int k = 0; k < HC; ++k) c[j][k] = c[j][k] / sum + hc_eps;
    }
    for (int it = 0; it < iters; ++it) {
        if (it > 0)
            for (int j = 0; j < HC; ++j) {
                float s = 0.f;
                for (int k = 0; k < HC; ++k) s += c[j][k];
                for (int k = 0; k < HC; ++k) c[j][k] /= (s + hc_eps);
            }
        for (int k = 0; k < HC; ++k) {
            float s = 0.f;
            for (int j = 0; j < HC; ++j) s += c[j][k];
            for (int j = 0; j < HC; ++j) c[j][k] /= (s + hc_eps);
        }
    }
    for (int j = 0; j < HC; ++j)
        for (int k = 0; k < HC; ++k) comb[(t * HC + j) * HC + k] = c[j][k];
}

template <int HC>
__global__ void hc_mix_finish_ss_k(const float * __restrict__ dots, const float * __restrict__ res_ss,
                                   const float * __restrict__ scale, const float * __restrict__ base,
                                   float * pre, float * post, float * comb, int T, int E, float eps, float hc_eps,
                                   int iters) {
    constexpr int MIX = (2 + HC) * HC;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    hc_finish_from_dots<HC>(dots + (int64_t) t * MIX, res_ss[t], scale, base, pre, post, comb, t, E, eps, hc_eps, iters);
}

template <int HC>
__global__ void __launch_bounds__(256) hc_mix_ss_and_finish_k(const float * __restrict__ res,
                                                              const float * __restrict__ dots,
                                                              const float * __restrict__ scale,
                                                              const float * __restrict__ base,
                                                              float * pre, float * post, float * comb, int E, float eps,
                                                              float hc_eps, int iters) {
    constexpr int MIX = (2 + HC) * HC;
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int64_t D4 = ((int64_t) HC * E) / 4;
    const float4 * x = (const float4 *) (res + (int64_t) t * HC * E);
    float ss = 0.f;
    for (int64_t i = threadIdx.x; i < D4; i += blockDim.x) {
        const float4 b = x[i];
        ss += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    }
    ss = block_sum(ss, sh);
    if (threadIdx.x == 0)
        hc_finish_from_dots<HC>(dots + (int64_t) t * MIX, ss, scale, base, pre, post, comb, t, E, eps, hc_eps, iters);
}

void ds_hc_mixes_gemm(Gemm & gemm, const float * res, const float * fn, const float * scale, const float * base,
                      float * pre, float * post, float * comb, int T, int hc, int E, float eps, float hc_eps, int iters,
                      float * dots_scratch, const float * res_ss, cudaStream_t s) {
    if (hc != 4) throw std::runtime_error("ds_hc_mixes_gemm: hc must be 4");
    if (T <= 0) return;
    if (T < 16 || ((hc * E) & 3) || !dots_scratch) {
        ds_hc_mixes(res, fn, scale, base, pre, post, comb, T, hc, E, eps, hc_eps, iters, s, nullptr);
        return;
    }
    constexpr int MIX = 24;
    const int D = hc * E;
    const float alpha = 1.f, beta = 0.f;
    // Row-major dots[T, 24] = res[T, D] @ fn[24, D]^T  <==>  Col-major dots[24, T] = fn^T * res.
    // MUST use CUBLAS_COMPUTE_32F_PEDANTIC + CUBLAS_GEMM_DEFAULT (not cublasSgemm): gemm.handle() enables
    // CUBLAS_TENSOR_OP_MATH for FP16 GEMMs, which causes Volta cuBLAS cublasSgemm to downcast FP32 inputs to FP16
    // on large chunks — overflowing unnormalized BOS residual activations (|res| > 65,504) to Inf/NaN!
    cublasStatus_t st = cublasGemmEx(gemm.handle(), CUBLAS_OP_T, CUBLAS_OP_N, MIX, T, D,
                                     &alpha, fn, CUDA_R_32F, D, res, CUDA_R_32F, D,
                                     &beta, dots_scratch, CUDA_R_32F, MIX,
                                     CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("ds_hc_mixes_gemm: cublasGemmEx failed (" + std::to_string((int) st) + ")");
    if (res_ss)
        hc_mix_finish_ss_k<4><<<(T + 31) / 32, 32, 0, s>>>(dots_scratch, res_ss, scale, base, pre, post, comb, T, E, eps, hc_eps, iters);
    else
        hc_mix_ss_and_finish_k<4><<<T, 256, 0, s>>>(res, dots_scratch, scale, base, pre, post, comb, E, eps, hc_eps, iters);
}

__global__ void onehot_k(float * pre, int hc) { pre[blockIdx.x * hc + threadIdx.x] = threadIdx.x == 0 ? 1.f : 0.f; }
void ds_onehot(float * pre, int T, int hc, cudaStream_t s) { onehot_k<<<T, hc, 0, s>>>(pre, hc); }

// ------------------------------------------------------------------------------------------ attention
// grid (T, H), block n_rot/2: pair i of the head's last n_rot dims
__global__ void rope_heads_k(float * q, int H, int D, int n_rot, const int * pos0p, const float * inv_freq) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float * v = q + ((int64_t) t * H + h) * D + (D - n_rot) + 2 * i;
    float sn, cs;
    rot_sc(*pos0p + t, inv_freq, i, sn, cs);
    const float a = v[0], b = v[1];
    v[0] = a * cs - b * sn;
    v[1] = a * sn + b * cs;
}
void ds_rope_heads(float * q, int T, int H, int D, int n_rot, const int * pos0, const float * inv_freq, cudaStream_t s) {
    rope_heads_k<<<dim3(T, H), n_rot / 2, 0, s>>>(q, H, D, n_rot, pos0, inv_freq);
}

// grid T, block D
__global__ void kv_prep_k(const float * kv, const float * w, half * ring, int D, int n_rot, const int * pos0p,
                          const float * inv_freq, float eps, int origin) {
    __shared__ float sh[32];
    __shared__ float buf[512];
    const int t = blockIdx.x, d = threadIdx.x, pos = *pos0p + t;
    const float x = kv[(int64_t) t * D + d];
    const float ss = block_sum(x * x, sh);
    buf[d] = x * rsqrtf(ss / D + eps) * w[d];
    __syncthreads();
    float out = buf[d];
    const int r0 = D - n_rot;
    if (d >= r0) {
        const int j = d - r0, i = j >> 1;
        float sn, cs;
        rot_sc(pos, inv_freq, i, sn, cs);
        const float a = buf[r0 + 2 * i], b = buf[r0 + 2 * i + 1];
        out = (j & 1) ? a * sn + b * cs : a * cs - b * sn;
    }
    ring[(int64_t) (origin >= 0 ? pos - origin : pos % kDsRing) * D + d] = __float2half(out);
}
void ds_kv_prep(const float * kv, const float * w, half * ring, int T, int D, int n_rot, const int * pos0,
                const float * inv_freq, float eps, cudaStream_t s, int origin) {
    if (D != 512) throw std::runtime_error("ds_kv_prep: D must be 512");
    kv_prep_k<<<T, D, 0, s>>>(kv, w, ring, D, n_rot, pos0, inv_freq, eps, origin);
}

// grid T, block 512: the token's query heads rotated (H * n_rot / 2 pairs over the block), then kv_prep_k's work
__global__ void __launch_bounds__(512) rope_kv_prep_k(float * q, int H, int D, int n_rot, const float * kv, const float * w,
                                                      half * ring, const int * pos0p, const float * inv_freq, float eps, int origin) {
    __shared__ float sh[32];
    __shared__ float buf[512];
    const int t = blockIdx.x, d = threadIdx.x, pos = *pos0p + t;
    const int np = n_rot / 2;
    for (int i = d; i < H * np; i += 512) {
        const int h = i / np, pr = i - h * np;
        float * v = q + ((int64_t) t * H + h) * D + (D - n_rot) + 2 * pr;
        float sn, cs;
        rot_sc(pos, inv_freq, pr, sn, cs);
        const float a = v[0], b = v[1];
        v[0] = a * cs - b * sn;
        v[1] = a * sn + b * cs;
    }
    const float x = kv[(int64_t) t * D + d];
    const float ss = block_sum(x * x, sh);
    buf[d] = x * rsqrtf(ss / D + eps) * w[d];
    __syncthreads();
    float out = buf[d];
    const int r0 = D - n_rot;
    if (d >= r0) {
        const int j = d - r0, i = j >> 1;
        float sn, cs;
        rot_sc(pos, inv_freq, i, sn, cs);
        const float a = buf[r0 + 2 * i], b = buf[r0 + 2 * i + 1];
        out = (j & 1) ? a * sn + b * cs : a * cs - b * sn;
    }
    ring[(int64_t) (origin >= 0 ? pos - origin : pos % kDsRing) * D + d] = __float2half(out);
}
void ds_rope_kv_prep(float * q, int H, const float * kv, const float * w, half * ring, int T, int D, int n_rot, const int * pos0,
                     const float * inv_freq, float eps, cudaStream_t s, int origin) {
    if (D != 512) throw std::runtime_error("ds_rope_kv_prep: D must be 512");
    rope_kv_prep_k<<<T, D, 0, s>>>(q, H, D, n_rot, kv, w, ring, pos0, inv_freq, eps, origin);
}

__global__ void ring_fill_k(const half * win, int origin, half * ring, int p_from, int D) {
    const int p = p_from + blockIdx.x;
    ring[(int64_t) (p % kDsRing) * D + threadIdx.x] = win[(int64_t) (p - origin) * D + threadIdx.x];
}
void ds_ring_fill(const half * win, int origin, half * ring, int p_from, int p_to, int D, cudaStream_t s) {
    if (p_to <= p_from) return;
    ring_fill_k<<<p_to - p_from, D, 0, s>>>(win, origin, ring, p_from, D);
}

__global__ void silu_mul_clamp_k(const float * gu, float * h, int F, float limit) {
    const int n = blockIdx.y;
    for (int f = blockIdx.x * blockDim.x + threadIdx.x; f < F; f += gridDim.x * blockDim.x) {
        float g = gu[(int64_t) n * 2 * F + f], u = gu[(int64_t) n * 2 * F + F + f];
        if (limit > 0.f) { g = fminf(g, limit); u = fminf(fmaxf(u, -limit), limit); }
        h[(int64_t) n * F + f] = g / (1.f + __expf(-g)) * u;
    }
}
void ds_silu_mul_clamp(const float * gu, float * h, int N, int F, float limit, cudaStream_t s) {
    silu_mul_clamp_k<<<dim3((F + 255) / 256, N), 256, 0, s>>>(gu, h, F, limit);
}

// grid (T, H/8), 256 threads: warp = head; lane holds dims [lane*16, lane*16+16) of D = 512
__global__ void __launch_bounds__(256) attention_k(const float * __restrict__ q, const half * __restrict__ ring,
                                                   const half * __restrict__ comp, const int32_t * __restrict__ idx,
                                                   int k_sel, const float * __restrict__ sinks, float * out, int H, int W,
                                                   int n_rot, const int * pos0p, const float * inv_freq, float scale,
                                                   int origin, int p_lo = 0) {
    constexpr int D = 512;
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.y * 8 + w;
    const int pos = *pos0p + t;
    float qv[16], acc[16];
    const float * qp = q + ((int64_t) t * H + h) * D + lane * 16;
#pragma unroll
    for (int d = 0; d < 16; ++d) { qv[d] = qp[d] * scale; acc[d] = 0.f; }
    float m = -1e30f, l = 0.f;
    const int p_first = max(p_lo, pos - W + 1);
    const int n_win = max(0, pos - p_first + 1);
    const int n_keys = n_win + (idx ? k_sel : 0);
    // keys in batches of KB: their rows loaded together (memory parallelism), their dots reduced together (the warp
    // shuffles of independent chains overlap), one online-softmax step per batch. One key at a time ran at 30 ms per
    // 2,048-token layer: the per-key reduction and exponentials serialized.
    constexpr int KB = 8;
    for (int key0 = 0; key0 < n_keys; key0 += KB) {
        uint4 r0[KB], r1[KB];
        bool ok[KB];
        float sd[KB];
#pragma unroll
        for (int j = 0; j < KB; ++j) {
            const int key = key0 + j;
            ok[j] = key < n_keys;
            const half * row = nullptr;
            if (ok[j]) {
                if (key < n_win) {
                    const int p = p_first + key;
                    row = ring + (int64_t) (origin >= 0 ? p - origin : p % kDsRing) * D;
                } else {
                    const int c = idx[(int64_t) t * k_sel + (key - n_win)];
                    if (c < 0) ok[j] = false;
                    else row = comp + (int64_t) c * D;
                }
            }
            if (ok[j]) {
                const uint4 * rp = (const uint4 *) (row + lane * 16);
                r0[j] = rp[0];
                r1[j] = rp[1];
            } else {
                r0[j] = make_uint4(0, 0, 0, 0);
                r1[j] = r0[j];
            }
        }
#pragma unroll
        for (int j = 0; j < KB; ++j) {
            const half2 * h0 = (const half2 *) &r0[j], * h1 = (const half2 *) &r1[j];
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a = __half22float2(h0[i]), b = __half22float2(h1[i]);
                d += qv[2 * i] * a.x + qv[2 * i + 1] * a.y + qv[8 + 2 * i] * b.x + qv[8 + 2 * i + 1] * b.y;
            }
            sd[j] = d;
        }
#pragma unroll
        for (int j = 0; j < KB; ++j) sd[j] = warp_sum(sd[j]);
        float mn = m;
#pragma unroll
        for (int j = 0; j < KB; ++j) if (ok[j]) mn = fmaxf(mn, sd[j]);
        const float corr = __expf(m - mn);
        l *= corr;
#pragma unroll
        for (int d = 0; d < 16; ++d) acc[d] *= corr;
#pragma unroll
        for (int j = 0; j < KB; ++j) {
            if (!ok[j]) continue;
            const float p = __expf(sd[j] - mn);
            l += p;
            const half2 * h0 = (const half2 *) &r0[j], * h1 = (const half2 *) &r1[j];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a = __half22float2(h0[i]), b = __half22float2(h1[i]);
                acc[2 * i] += p * a.x; acc[2 * i + 1] += p * a.y; acc[8 + 2 * i] += p * b.x; acc[8 + 2 * i + 1] += p * b.y;
            }
        }
        m = mn;
    }
    l += __expf(sinks[h] - m);
    const float inv = 1.f / l;
#pragma unroll
    for (int d = 0; d < 16; ++d) acc[d] *= inv;
    // the query's rotation removed from the last n_rot dims (pairs stay inside a lane: 16 is even)
    const int r0 = D - n_rot;
    if (lane * 16 + 15 >= r0) {
#pragma unroll
        for (int d = 0; d < 16; d += 2) {
            const int dim = lane * 16 + d;
            if (dim >= r0) {
                float sn, cs;
                rot_sc(pos, inv_freq, (dim - r0) >> 1, sn, cs);
                const float a = acc[d], b = acc[d + 1];
                acc[d] = a * cs + b * sn;
                acc[d + 1] = -a * sn + b * cs;
            }
        }
    }
    float * op = out + ((int64_t) t * H + h) * D + lane * 16;
#pragma unroll
    for (int d = 0; d < 16; ++d) op[d] = acc[d];
}
// one key at a time (the default: see ds_attention)
namespace cutlass_opt {
__global__ void __launch_bounds__(256) attention_k1(const float * __restrict__ q, const half * __restrict__ ring,
                                                   const half * __restrict__ comp, const int32_t * __restrict__ idx,
                                                   int k_sel, const float * __restrict__ sinks, float * out, int H, int W,
                                                   int n_rot, const int * pos0p, const float * inv_freq, float scale,
                                                   int origin, int p_lo = 0) {
    constexpr int D = 512;
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.y * 8 + w;
    const int pos = *pos0p + t;
    float qv[16], acc[16];
    const float * qp = q + ((int64_t) t * H + h) * D + lane * 16;
#pragma unroll
    for (int d = 0; d < 16; ++d) { qv[d] = qp[d] * scale; acc[d] = 0.f; }
    float m = -1e30f, l = 0.f;
    const int p_first = max(p_lo, pos - W + 1);
    const int n_win = max(0, pos - p_first + 1);
    const int n_keys = n_win + (idx ? k_sel : 0);
    for (int key = 0; key < n_keys; ++key) {
        const half * row;
        if (key < n_win) {
            const int p = p_first + key;
            row = ring + (int64_t) (origin >= 0 ? p - origin : p % kDsRing) * D;
        } else {
            const int c = idx[(int64_t) t * k_sel + (key - n_win)];
            if (c < 0) continue;
            row = comp + (int64_t) c * D;
        }
        const uint4 * rp = (const uint4 *) (row + lane * 16);
        const uint4 r0 = rp[0], r1 = rp[1];
        const half2 * h0 = (const half2 *) &r0, * h1 = (const half2 *) &r1;
        float kf[16];
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float2 a = __half22float2(h0[d]), b = __half22float2(h1[d]);
            kf[2 * d] = a.x; kf[2 * d + 1] = a.y; kf[8 + 2 * d] = b.x; kf[8 + 2 * d + 1] = b.y;
        }
        float sdot = 0.f;
#pragma unroll
        for (int d = 0; d < 16; ++d) sdot += qv[d] * kf[d];
        sdot = warp_sum(sdot);
        const float mn = fmaxf(m, sdot);
        const float corr = __expf(m - mn), p = __expf(sdot - mn);
        l = l * corr + p;
#pragma unroll
        for (int d = 0; d < 16; ++d) acc[d] = acc[d] * corr + p * kf[d];
        m = mn;
    }
    l += __expf(sinks[h] - m);
    const float inv = 1.f / l;
#pragma unroll
    for (int d = 0; d < 16; ++d) acc[d] *= inv;
    // the query's rotation removed from the last n_rot dims (pairs stay inside a lane: 16 is even)
    const int r0 = D - n_rot;
    if (lane * 16 + 15 >= r0) {
#pragma unroll
        for (int d = 0; d < 16; d += 2) {
            const int dim = lane * 16 + d;
            if (dim >= r0) {
                float sn, cs;
                rot_sc(pos, inv_freq, (dim - r0) >> 1, sn, cs);
                const float a = acc[d], b = acc[d + 1];
                acc[d] = a * cs + b * sn;
                acc[d + 1] = -a * sn + b * cs;
            }
        }
    }
    float * op = out + ((int64_t) t * H + h) * D + lane * 16;
#pragma unroll
    for (int d = 0; d < 16; ++d) op[d] = acc[d];
}
}  // namespace cutlass_opt
using cutlass_opt::attention_k1;
// Small windows: a block per (token, head), its 8 warps each taking every 8th key (one key at a time as above), the
// eight partial softmax states merged through shared memory. One key at a time with 8 blocks for a token kept 8 SMs
// busy for 0.5 ms per layer; this keeps 512.
template <bool ILP>
__global__ void __launch_bounds__(256) attention_split_k(const float * __restrict__ q, const half * __restrict__ ring,
                                                         const half * __restrict__ comp, const int32_t * __restrict__ idx,
                                                         int k_sel, const float * __restrict__ sinks, float * out, int H, int W,
                                                         int n_rot, const int * pos0p, const float * inv_freq, float scale,
                                                         int origin, int blk = 0, int p_lo = 0, const int * p_lo_dev = nullptr) {
    constexpr int D = 512, NW = 8;
    __shared__ float s_acc[NW][D];
    __shared__ float s_m[NW], s_l[NW];
    const int t = blockIdx.x, h = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = *pos0p + t;
    float qv[16], acc[16];
    const float * qp = q + ((int64_t) t * H + h) * D + lane * 16;
#pragma unroll
    for (int d = 0; d < 16; ++d) { qv[d] = qp[d] * scale; acc[d] = 0.f; }
    float m = -1e30f, l = 0.f;
    // blk > 0 (the DSpark drafter's block): every row sees the W positions before the block and all blk block rows
    const int plo = p_lo_dev ? *p_lo_dev : p_lo;
    const int p_first = blk ? max(plo, *pos0p - W) : max(plo, pos - W + 1);
    const int n_win = blk ? max(0, *pos0p + blk - p_first) : max(0, pos - p_first + 1);
    const int n_keys = n_win + (idx ? k_sel : 0);
    // BNK_DS_ATTN_ILP (default on): KB keys a step per warp: their row loads, dots and warp reductions are independent,
    // then one online-softmax update for the KB scores (one max, one correction). The one-key loop below paid a load,
    // a five-shuffle reduction and two exponentials of latency per key (96-106 us a layer at ~1K context).
    constexpr int KB = 4;
    if (ILP) {
        for (int key0 = w * KB; key0 < n_keys; key0 += NW * KB) {
            float sd[KB], kfv[KB][16];
            bool ok[KB];
#pragma unroll
            for (int b = 0; b < KB; ++b) {
                const int key = key0 + b;
                const half * row = nullptr;
                if (key < n_win) {
                    const int p = p_first + key;
                    row = ring + (int64_t) (origin >= 0 ? p - origin : p % kDsRing) * D;
                } else if (key < n_keys) {
                    const int c = idx[(int64_t) t * k_sel + (key - n_win)];
                    if (c >= 0) row = comp + (int64_t) c * D;
                }
                ok[b] = row != nullptr;
                float dot = 0.f;
                if (ok[b]) {
                    const uint4 * rp = (const uint4 *) (row + lane * 16);
                    const uint4 r0 = rp[0], r1 = rp[1];
                    const half2 * h0 = (const half2 *) &r0, * h1 = (const half2 *) &r1;
#pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        const float2 a = __half22float2(h0[d]), c2 = __half22float2(h1[d]);
                        kfv[b][2 * d] = a.x; kfv[b][2 * d + 1] = a.y; kfv[b][8 + 2 * d] = c2.x; kfv[b][8 + 2 * d + 1] = c2.y;
                    }
#pragma unroll
                    for (int d = 0; d < 16; ++d) dot += qv[d] * kfv[b][d];
                }
                sd[b] = dot;
            }
#pragma unroll
            for (int b = 0; b < KB; ++b) sd[b] = warp_sum(sd[b]);
            float mx = m;
#pragma unroll
            for (int b = 0; b < KB; ++b) if (ok[b]) mx = fmaxf(mx, sd[b]);
            const float corr = __expf(m - mx);
            l *= corr;
#pragma unroll
            for (int d = 0; d < 16; ++d) acc[d] *= corr;
#pragma unroll
            for (int b = 0; b < KB; ++b) {
                if (!ok[b]) continue;
                const float p = __expf(sd[b] - mx);
                l += p;
#pragma unroll
                for (int d = 0; d < 16; ++d) acc[d] += p * kfv[b][d];
            }
            m = mx;
        }
    } else
    for (int key = w; key < n_keys; key += NW) {
        const half * row;
        if (key < n_win) {
            const int p = p_first + key;
            row = ring + (int64_t) (origin >= 0 ? p - origin : p % kDsRing) * D;
        } else {
            const int c = idx[(int64_t) t * k_sel + (key - n_win)];
            if (c < 0) continue;
            row = comp + (int64_t) c * D;
        }
        const uint4 * rp = (const uint4 *) (row + lane * 16);
        const uint4 r0 = rp[0], r1 = rp[1];
        const half2 * h0 = (const half2 *) &r0, * h1 = (const half2 *) &r1;
        float kf[16];
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float2 a = __half22float2(h0[d]), b = __half22float2(h1[d]);
            kf[2 * d] = a.x; kf[2 * d + 1] = a.y; kf[8 + 2 * d] = b.x; kf[8 + 2 * d + 1] = b.y;
        }
        float sdot = 0.f;
#pragma unroll
        for (int d = 0; d < 16; ++d) sdot += qv[d] * kf[d];
        sdot = warp_sum(sdot);
        const float mn = fmaxf(m, sdot);
        const float corr = __expf(m - mn), p = __expf(sdot - mn);
        l = l * corr + p;
#pragma unroll
        for (int d = 0; d < 16; ++d) acc[d] = acc[d] * corr + p * kf[d];
        m = mn;
    }
#pragma unroll
    for (int d = 0; d < 16; ++d) s_acc[w][lane * 16 + d] = acc[d];
    if (lane == 0) { s_m[w] = m; s_l[w] = l; }
    __syncthreads();
    if (w == 0) {
        float M = -1e30f;
        for (int i = 0; i < NW; ++i) M = fmaxf(M, s_m[i]);
        float L = 0.f, f[NW];
        for (int i = 0; i < NW; ++i) { f[i] = s_l[i] > 0.f ? __expf(s_m[i] - M) : 0.f; L += s_l[i] * f[i]; }
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            float a = 0.f;
            for (int i = 0; i < NW; ++i) a += s_acc[i][lane * 16 + d] * f[i];
            acc[d] = a;
        }
        L += __expf(sinks[h] - M);
        const float inv = 1.f / L;
#pragma unroll
        for (int d = 0; d < 16; ++d) acc[d] *= inv;
        const int r0 = D - n_rot;
        if (lane * 16 + 15 >= r0) {
#pragma unroll
            for (int d = 0; d < 16; d += 2) {
                const int dim = lane * 16 + d;
                if (dim >= r0) {
                    float sn, cs;
                    rot_sc(pos, inv_freq, (dim - r0) >> 1, sn, cs);
                    const float a = acc[d], b = acc[d + 1];
                    acc[d] = a * cs + b * sn;
                    acc[d + 1] = -a * sn + b * cs;
                }
            }
        }
        float * op = out + ((int64_t) t * H + h) * D + lane * 16;
#pragma unroll
        for (int d = 0; d < 16; ++d) op[d] = acc[d];
    }
}

// ------------------------------------------------------------------------------------------ attention on the tensor cores
// A prompt chunk: a block takes 32 heads of one token (the 64 query heads share the key rows: one KV head), 512 threads.
// The rows (window + selected, at most kTcMax) go by in tiles of 32, staged once in shared memory and used for both
// products: S = Q K^T (wmma 16x16x16; a warp a (head tile, row tile, k-quarter), the four partials summed in the
// softmax), the online softmax per head in fp32 (the running max's correction applied to the O accumulators through
// the fragment row map read at the start), O += P V (a warp a head tile x 64 columns, 4 accumulators). fp16's range: a
// head's query is scaled by a power of two to a largest value of ~2^12 (exact), the probabilities by 2^14; the key rows
// are fp16 already; fp32 accumulators. Logit error ~1e-4 absolute from the fp16 rounding of q (the three-phase
// high + low design of Project Maya's sparse_attn_v7_kernel, which this follows, was shared-memory bound: 136 block
// syncs per block; this has ~80 with twice the heads a block). One block per SM (85 KB of shared memory).
constexpr int kTcThreads = 512, kTcMax = 640, kTcHeads = 32, kTcRows = 32, kTcLd = 520, kTcLdP = kTcRows + 8;
constexpr float kTcPScale = 16384.f;
constexpr size_t kTcQ = (size_t) kTcHeads * kTcLd * 2;            // Q (fp16)
constexpr size_t kTcK = (size_t) kTcRows * kTcLd * 2;             // the tile's key rows (fp16)
constexpr size_t kTcS = (size_t) 16 * 16 * 16 * 4;                 // 16 partial S tiles (fp32); the row map at the start
constexpr size_t kTcP = (size_t) kTcHeads * kTcLdP * 2;           // P (fp16)
constexpr size_t kTcSmem = kTcQ + kTcK + kTcS + kTcP;
static_assert(kTcQ + kTcK >= (size_t) kTcHeads * 512 * 4, "O at the end fits the Q + K regions");
static_assert(kTcSmem <= 90 * 1024, "a V100's shared memory (96 KB) with room for the static arrays");

template <bool Int8 = false>
__global__ void __launch_bounds__(kTcThreads, 1) attention_tc_k(const float * __restrict__ q, const half * __restrict__ ring,
                                                                const half * __restrict__ comp, const int32_t * __restrict__ idx,
                                                                int k_sel, const float * __restrict__ sinks, float * out, int H,
                                                                int W, int n_rot, const int * pos0p, const float * inv_freq,
                                                                float scale, int origin, const int8_t * comp_i8 = nullptr,
                                                                const float * comp_scale = nullptr, int p_lo = 0) {
    namespace wm = nvcuda::wmma;
    constexpr int D = 512;
    extern __shared__ __align__(32) unsigned char tc_smem[];
    half * Qs = (half *) tc_smem;
    half * Ks = (half *) (tc_smem + kTcQ);
    float * Ss = (float *) (tc_smem + kTcQ + kTcK);
    half * Ps = (half *) (tc_smem + kTcQ + kTcK + kTcS);
    float * Os = (float *) tc_smem;   // the end
    __shared__ float s_qf[kTcHeads], s_corr[kTcHeads], s_den[kTcHeads];
    __shared__ int32_t s_sel[kTcMax];   // the token's selected rows (a fetch resolves its row without a global lookup)
    const int t = blockIdx.y, hb = blockIdx.x * kTcHeads;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pos = *pos0p + t;
    const int p_first = max(p_lo, pos - W + 1);
    const int n_win = max(0, pos - p_first + 1);
    const int total = n_win + (idx ? k_sel : 0);
    if (idx) for (int j = tid; j < k_sel; j += kTcThreads) s_sel[j] = idx[(int64_t) t * k_sel + j];
    auto row_of = [&](int j) -> const half * {   // the row of key j (nullptr: none)
        if (j >= total) return nullptr;
        if (j < n_win) {
            const int p = p_first + j;
            return ring + (int64_t) (origin >= 0 ? p - origin : p % kDsRing) * D;
        }
        const int c = s_sel[j - n_win];
        return c < 0 ? nullptr : comp + (int64_t) c * D;
    };
    // the queries of heads `warp` and `warp + 16`: each to a largest value of ~2^12 (exact), as fp16
    for (int hh = warp; hh < kTcHeads; hh += 16) {
        const float * qr = q + ((int64_t) t * H + hb + hh) * D;
        float a = 0.f;
        for (int c = lane; c < D; c += 32) a = fmaxf(a, fabsf(qr[c]));
        a = warp_max(a);
        const int e = a > 0.f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = ldexpf(1.f, 12 - e);
        for (int c = lane; c < D; c += 32) Qs[hh * kTcLd + c] = __float2half_rn(qr[c] * up);
        if (lane == 0) s_qf[hh] = scale / up;
    }
    // the accumulator fragment's row map: element i of every accumulator fragment lies in row rowmap[i]
    for (int i = tid; i < 256; i += kTcThreads) Ss[i] = (float) (i >> 4);
    __syncthreads();
    int rowmap[8];
    {
        wm::fragment<wm::accumulator, 16, 16, 16, float> f;
        wm::load_matrix_sync(f, Ss, 16, wm::mem_row_major);
#pragma unroll
        for (int i = 0; i < 8; ++i) rowmap[i] = (int) f.x[i];
    }
    // this warp's parts: S partial (head tile sh, row tile sr, dims [sk, sk + 128)); O (head tile oh, columns oc..oc+64)
    const int sh = warp & 1, sr = (warp >> 1) & 1, sk = (warp >> 2) * 128;
    const int oh = warp & 1, oc = (warp >> 1) * 64;
    wm::fragment<wm::accumulator, 16, 16, 16, float> o[4];
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.f);
    // the softmax state of head `hh` (lanes 0-15: head 2 warp, lanes 16-31: head 2 warp + 1), rows lane & 15 and + 16
    const int hh = 2 * warp + (lane >> 4), lr = lane & 15;
    float m = -INFINITY, l = 0.f;
    // the tile's rows: a thread row tid / 16, dims (tid & 15) * 32; the next tile's fetched during this tile's products
    const int fr = tid >> 4, fv = (tid & 15) * 32;
    uint4 nxt[4];
    auto fetch = [&](int j) {
        if constexpr (Int8) {
            if (j >= n_win && j < total && s_sel[j - n_win] >= 0) {
                const int key = s_sel[j - n_win];
                const uint4 * bytes = (const uint4 *) (comp_i8 + (int64_t) key * D + fv);
                const uint4 packed[2] = {bytes[0], bytes[1]};
                const int8_t * values = (const int8_t *) packed;
                half2 * output = (half2 *) nxt;
                const float row_scale = comp_scale[key];
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    output[i] = __floats2half2_rn(values[2 * i] * row_scale, values[2 * i + 1] * row_scale);
                return;
            }
        }
        const half * p = row_of(j);
        if (p) {
            const uint4 * s4 = (const uint4 *) (p + fv);
#pragma unroll
            for (int i = 0; i < 4; ++i) nxt[i] = s4[i];
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) nxt[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    fetch(fr);
    for (int r0 = 0; r0 < total; r0 += kTcRows) {
        __syncthreads();   // the tile before's products done with Ks and Ps
        {
            uint4 * d = (uint4 *) (Ks + fr * kTcLd + fv);
#pragma unroll
            for (int i = 0; i < 4; ++i) d[i] = nxt[i];
        }
        __syncthreads();
        if (r0 + kTcRows < total) fetch(r0 + kTcRows + fr);
        {   // S partial: 8 k-steps of 16 over this warp's quarter of the dims
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.f);
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                wm::load_matrix_sync(a, Qs + sh * 16 * kTcLd + sk + kk, kTcLd);
                wm::load_matrix_sync(b, Ks + sr * 16 * kTcLd + sk + kk, kTcLd);
                wm::mma_sync(acc, a, b, acc);
            }
            wm::store_matrix_sync(Ss + warp * 256, acc, 16, wm::mem_row_major);
        }
        __syncthreads();
        {   // the softmax of head hh over the tile's 32 rows: two rows a lane, the 16 lanes of the head reduce
            const float qf = s_qf[hh];
            float sv[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int rr = lr + 16 * k, j = r0 + rr;   // row rr of the tile: row tile rr / 16
                const bool ok = j < total && (j < n_win || s_sel[j - n_win] >= 0);
                const float * ps = Ss + ((hh >> 4) | ((rr >> 4) << 1)) * 256 + (hh & 15) * 16 + (rr & 15);   // (warp (sh, sr, 0))
                sv[k] = ok ? (ps[0] + ps[4 * 256] + ps[8 * 256] + ps[12 * 256]) * qf : -INFINITY;
            }
            float mt = fmaxf(sv[0], sv[1]);
#pragma unroll
            for (int off = 8; off; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float mn = fmaxf(m, mt);   // finite from the first tile on (the window has a row)
            const float corr = __expf(m - mn);
            float ps = 0.f;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float pv = __expf(sv[k] - mn);
                ps += pv;
                Ps[hh * kTcLdP + lr + 16 * k] = __float2half_rn(pv * kTcPScale);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off);
            l = l * corr + ps;
            m = mn;
            if (lr == 0) s_corr[hh] = corr;
        }
        __syncthreads();
        {   // O = O corr + P V over the tile's two row tiles
#pragma unroll
            for (int f = 0; f < 4; ++f)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[f].x[i] *= s_corr[oh * 16 + rowmap[i]];
#pragma unroll
            for (int rt = 0; rt < kTcRows; rt += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                wm::load_matrix_sync(a, Ps + oh * 16 * kTcLdP + rt, kTcLdP);
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
                    wm::load_matrix_sync(b, Ks + rt * kTcLd + oc + f * 16, kTcLd);
                    wm::mma_sync(o[f], a, b, o[f]);
                }
            }
        }
    }
    if (lr == 0) s_den[hh] = l + __expf(sinks[hb + hh] - m);
    __syncthreads();   // the last products done with Qs / Ks: O takes the region
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::store_matrix_sync(Os + oh * 16 * D + oc + f * 16, o[f], D, wm::mem_row_major);
    __syncthreads();
    // out = O / (2^14 den), the query's rotation removed from the last n_rot dims (adjacent pairs)
    const int r0d = D - n_rot;
    for (int i = tid; i < kTcHeads * (D / 2); i += kTcThreads) {
        const int h = i / (D / 2), c = (i % (D / 2)) * 2;
        const float inv = 1.f / (kTcPScale * s_den[h]);
        float a = Os[h * D + c] * inv, b = Os[h * D + c + 1] * inv;
        if (c >= r0d) {
            float sn, cs;
            rot_sc(pos, inv_freq, (c - r0d) >> 1, sn, cs);
            const float a0 = a;
            a = a0 * cs + b * sn;
            b = -a0 * sn + b * cs;
        }
        *(float2 *) (out + ((int64_t) t * H + hb + h) * D + c) = make_float2(a, b);
    }
}
// the kernel's dynamic shared memory above 48 KB: allowed once per device
static bool ds_attn_ilp() {
    static const bool on = env_int("BNK_DS_ATTN_ILP", 1) != 0;
    return on;
}

template <bool Int8 = false>
static void attention_tc_ready() {
    static bool done[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || done[dev]) return;
    CUDA_CHECK(cudaFuncSetAttribute(attention_tc_k<Int8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kTcSmem));
    done[dev] = true;
}

void ds_attention_block(const float * q, const half * ring, const float * sinks, float * out, int T, int H, int D, int W, int n_rot,
                        const int * pos0, const float * inv_freq, float scale, cudaStream_t s, int p_lo, const int * d_p_lo) {
    if (D != 512 || T > 16) throw std::runtime_error("ds_attention_block: D must be 512 and T at most 16");
    if (ds_attn_ilp()) attention_split_k<true><<<dim3(T, H), 256, 0, s>>>(q, ring, nullptr, nullptr, 0, sinks, out, H, W, n_rot, pos0, inv_freq, scale, -1, T, p_lo, d_p_lo);
    else attention_split_k<false><<<dim3(T, H), 256, 0, s>>>(q, ring, nullptr, nullptr, 0, sinks, out, H, W, n_rot, pos0, inv_freq, scale, -1, T, p_lo, d_p_lo);
}

// Split-K FP16 Tensor Core MLA attention for decode/verify windows (T = 1..8, H % 16 == 0, D = 512):
// Loads each FP16 KV row ONCE into shared memory for 16 query heads (16x less HBM traffic than attention_split_k)
// and computes QK^T & PV on FP16 Tensor Cores (wmma 16x16x16) across n_splits parallel blocks per (token, head_blk)
// to saturate all 80 V100 SMs even at T=1..5.
constexpr int kF16TcThreads = 256, kF16TcHeads = 16, kF16TcRows = 32, kF16TcLd = 520, kF16TcLdP = kF16TcRows + 8;
constexpr size_t kF16TcQ = (size_t) kF16TcHeads * kF16TcLd * 2;     // 16,640 B
constexpr size_t kF16TcK = (size_t) kF16TcRows * kF16TcLd * 2;      // 33,280 B
constexpr size_t kF16TcS = (size_t) 8 * 16 * 16 * 4;                //  8,192 B
constexpr size_t kF16TcP = (size_t) kF16TcHeads * kF16TcLdP * 2;    //  1,280 B
constexpr size_t kF16TcSmem = kF16TcQ + kF16TcK + kF16TcS + kF16TcP; // 59,392 B
static_assert(kF16TcQ + kF16TcK >= (size_t) kF16TcHeads * 512 * 4, "Os fits inside Q + K");
static_assert(kF16TcSmem <= 90 * 1024, "fits V100 96 KB shared memory");

__global__ void __launch_bounds__(kF16TcThreads, 1) attention_fp16_tc_split_k(
    const float * __restrict__ q, const half * __restrict__ ring, const half * __restrict__ comp,
    const int32_t * __restrict__ idx, int k_sel, int T, int H, int W, const int * pos0p,
    float scale, int origin, int n_splits, float * __restrict__ part_o, float * __restrict__ part_ml, int p_lo = 0) {
    namespace wm = nvcuda::wmma;
    constexpr int D = 512;
    extern __shared__ __align__(32) unsigned char tc_smem[];
    half * Qs = (half *) tc_smem;
    half * Ks = (half *) (tc_smem + kF16TcQ);
    float * Ss = (float *) (tc_smem + kF16TcQ + kF16TcK);
    half * Ps = (half *) (tc_smem + kF16TcQ + kF16TcK + kF16TcS);
    float * Os = (float *) tc_smem;
    __shared__ float s_qf[kF16TcHeads], s_corr[kF16TcHeads];
    __shared__ uint8_t s_ok[kF16TcRows];

    const int hb = blockIdx.x * kF16TcHeads;
    const int t = blockIdx.y;
    const int split = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pos = *pos0p + t;
    const int p_first = max(p_lo, pos - W + 1);
    const int n_win = max(0, pos - p_first + 1);
    const int total = n_win + (idx ? k_sel : 0);
    const int n_tiles = (total + kF16TcRows - 1) / kF16TcRows;
    const int t_per = (n_tiles + n_splits - 1) / n_splits;
    const int tbeg = split * t_per;
    const int tend = min(n_tiles, tbeg + t_per);

    const int hh = tid >> 4, lr = tid & 15;
    if (tbeg >= tend) {
        if (lr == 0) {
            const int64_t slot = ((int64_t) split * T + t) * H + hb + hh;
            part_ml[slot * 2] = -1e30f;
            part_ml[slot * 2 + 1] = 0.f;
        }
        return;
    }

    Ss[tid] = (float) (tid >> 4);
    for (int h_loc = warp; h_loc < kF16TcHeads; h_loc += 8) {
        const float * qr = q + ((int64_t) t * H + hb + h_loc) * D;
        float a = 0.f;
        for (int c = lane; c < D; c += 32) a = fmaxf(a, fabsf(qr[c]));
        a = warp_max(a);
        const int e = a > 0.f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = ldexpf(1.f, 12 - e);
        for (int c = lane; c < D; c += 32) Qs[h_loc * kF16TcLd + c] = __float2half_rn(qr[c] * up);
        if (lane == 0) s_qf[h_loc] = scale / up;
    }
    __syncthreads();

    int rowmap[8];
    {
        wm::fragment<wm::accumulator, 16, 16, 16, float> f;
        wm::load_matrix_sync(f, Ss, 16, wm::mem_row_major);
#pragma unroll
        for (int i = 0; i < 8; ++i) rowmap[i] = (int) f.x[i];
    }

    const int sr = warp & 1, sk = (warp >> 1) * 128;
    const int oc = warp * 64;
    const int fr = tid >> 3, fv = (tid & 7) * 64;
    wm::fragment<wm::accumulator, 16, 16, 16, float> o[4];
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.f);
    float m = -1e30f, l = 0.f;

    const int32_t * idx_row = idx ? (idx + (int64_t) t * k_sel) : nullptr;
    for (int tile = tbeg; tile < tend; ++tile) {
        const int r0 = tile * kF16TcRows;
        const int j = r0 + fr;
        const half * src = nullptr;
        if (j < total) {
            if (j < n_win) {
                const int p = p_first + j;
                src = ring + (int64_t) (origin >= 0 ? p - origin : p % kDsRing) * D + fv;
            } else if (idx_row) {
                const int c = idx_row[j - n_win];
                if (c >= 0) src = comp + (int64_t) c * D + fv;
            }
        }
        if ((tid & 7) == 0) s_ok[fr] = src != nullptr ? 1 : 0;
        uint4 * d4 = (uint4 *) (Ks + fr * kF16TcLd + fv);
        if (src) {
            const uint4 * s4 = (const uint4 *) src;
#pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = s4[i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.f);
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                wm::load_matrix_sync(a, Qs + sk + kk, kF16TcLd);
                wm::load_matrix_sync(b, Ks + sr * 16 * kF16TcLd + sk + kk, kF16TcLd);
                wm::mma_sync(acc, a, b, acc);
            }
            wm::store_matrix_sync(Ss + warp * 256, acc, 16, wm::mem_row_major);
        }
        __syncthreads();

        {
            const float qf = s_qf[hh];
            float sv[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int rr = lr + 16 * k;
                const float * ps = Ss + (rr >> 4) * 256 + hh * 16 + (rr & 15);
                sv[k] = s_ok[rr] ? (ps[0] + ps[2 * 256] + ps[4 * 256] + ps[6 * 256]) * qf : -1e30f;
            }
            float mt = fmaxf(sv[0], sv[1]);
#pragma unroll
            for (int off = 8; off; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float mn = fmaxf(m, mt);
            const float corr = (m > -1e29f && mn > -1e29f) ? __expf(m - mn) : 0.f;
            float psum = 0.f;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int rr = lr + 16 * k;
                const float pv = (s_ok[rr] && mn > -1e29f) ? __expf(sv[k] - mn) : 0.f;
                psum += pv;
                Ps[hh * kF16TcLdP + rr] = __float2half_rn(pv * kTcPScale);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
            l = l * corr + psum;
            m = mn;
            if (lr == 0) s_corr[hh] = corr;
        }
        __syncthreads();

#pragma unroll
        for (int f = 0; f < 4; ++f)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[f].x[i] *= s_corr[rowmap[i]];
#pragma unroll
        for (int rt = 0; rt < kF16TcRows; rt += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
            wm::load_matrix_sync(a, Ps + rt, kF16TcLdP);
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
                wm::load_matrix_sync(b, Ks + rt * kF16TcLd + oc + f * 16, kF16TcLd);
                wm::mma_sync(o[f], a, b, o[f]);
            }
        }
        __syncthreads();
    }

    if (lr == 0) {
        const int64_t slot = ((int64_t) split * T + t) * H + hb + hh;
        part_ml[slot * 2] = m;
        part_ml[slot * 2 + 1] = l;
    }
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::store_matrix_sync(Os + oc + f * 16, o[f], D, wm::mem_row_major);
    __syncthreads();
    float * po_base = part_o + (((int64_t) split * T + t) * H + hb) * D;
    for (int i = tid; i < kF16TcHeads * (D / 4); i += kF16TcThreads) {
        const int h_loc = i / (D / 4), c4 = (i % (D / 4)) * 4;
        *(float4 *) (po_base + h_loc * D + c4) = *(const float4 *) (Os + h_loc * D + c4);
    }
}

// Merge partial split-K FP16 TC states, apply de-RoPE, and optionally fuse Q8_0 quantization of attn_o!
// grid (H, T), block 128 threads (4 floats = 2 pairs per thread -> 512 dims, 8 threads per 32-elem quant block).
template <bool FuseQ>
__global__ void __launch_bounds__(128) attention_fp16_tc_merge_k(
    const float * __restrict__ part_o, const float * __restrict__ part_ml, const float * __restrict__ sinks,
    float * __restrict__ out, int T, int H, int n_rot, const int * pos0p, const float * inv_freq,
    int n_splits, ActQ8 q_out, int q_row0) {
    constexpr int D = 512;
    __shared__ float s_w[16], s_inv;
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    if (tid == 0) {
        float M = -1e30f;
        for (int s = 0; s < n_splits; ++s) {
            const int64_t slot = ((int64_t) s * T + t) * H + h;
            M = fmaxf(M, part_ml[slot * 2]);
        }
        float L = 0.f;
        for (int s = 0; s < n_splits; ++s) {
            const int64_t slot = ((int64_t) s * T + t) * H + h;
            const float ms = part_ml[slot * 2], ls = part_ml[slot * 2 + 1];
            const float w = (ls > 0.f && ms > -1e29f) ? __expf(ms - M) : 0.f;
            s_w[s] = w;
            L += ls * w;
        }
        L += __expf(sinks[h] - M);
        s_inv = 1.f / (kTcPScale * L);
    }
    __syncthreads();
    const int c = tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < n_splits; ++s) {
        const float w = s_w[s];
        if (w == 0.f) continue;
        const float4 v = *(const float4 *) (part_o + (((int64_t) s * T + t) * H + h) * D + c);
        acc.x += v.x * w; acc.y += v.y * w; acc.z += v.z * w; acc.w += v.w * w;
    }
    const float inv = s_inv;
    acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
    const int r0d = D - n_rot;
    if (c >= r0d) {
        const int pos = *pos0p + t;
        float sn0, cs0, sn1, cs1;
        rot_sc(pos, inv_freq, (c - r0d) >> 1, sn0, cs0);
        rot_sc(pos, inv_freq, (c + 2 - r0d) >> 1, sn1, cs1);
        const float ax = acc.x, ay = acc.y, az = acc.z, aw = acc.w;
        acc.x = ax * cs0 + ay * sn0;
        acc.y = -ax * sn0 + ay * cs0;
        acc.z = az * cs1 + aw * sn1;
        acc.w = -az * sn1 + aw * cs1;
    }
    *(float4 *) (out + ((int64_t) t * H + h) * D + c) = acc;
    if constexpr (FuseQ) {
        const int64_t gidx = ((int64_t) (q_row0 + t) * H + h) * D + c;
        quant4_store(acc, gidx, q_out);
    }
}

static void attention_fp16_tc_split_ready() {
    static bool done[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || done[dev]) return;
    CUDA_CHECK(cudaFuncSetAttribute(attention_fp16_tc_split_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kF16TcSmem));
    done[dev] = true;
}

static void quantize_act_rows(const float * out, int T, int64_t cols, ActQ8 * q_out, int q_row0, cudaStream_t s) {
    if (!q_out) return;
    ActQ8 sub = *q_out;
    const int64_t pad = (cols + 31) & ~31;
    if (sub.q) sub.q += (int64_t) q_row0 * pad;
    if (sub.d) sub.d += (int64_t) q_row0 * (pad / 32);
    if (sub.s) sub.s += (int64_t) q_row0 * (pad / 16);
    if (sub.h) sub.h += (int64_t) q_row0 * pad;
    quantize_act(out, cols, T, cols, sub, s);
}

void ds_attention(const float * q, const half * ring, const half * comp, const int32_t * idx, int k_sel,
                  const float * sinks, float * out, int T, int H, int D, int W, int n_rot, const int * pos0,
                  const float * inv_freq, float scale, cudaStream_t s, int origin,
                  float * part_o, float * part_ml, ActQ8 * q_out, int q_row0, int p_lo) {
    if (D != 512 || H % 8) throw std::runtime_error("ds_attention: D must be 512 and H a multiple of 8");
    static const bool fp16_tc_dec = env_int("BNK_DS_ATTN_TC_DEC", 1) != 0;
    if (fp16_tc_dec && part_o && part_ml && T >= 1 && T <= 8 && H % kF16TcHeads == 0) {
        attention_fp16_tc_split_ready();
        const int n_splits = idx ? (T <= 2 ? 10 : 8) : 4;
        attention_fp16_tc_split_k<<<dim3(H / kF16TcHeads, T, n_splits), kF16TcThreads, kF16TcSmem, s>>>(
            q, ring, comp, idx, k_sel, T, H, W, pos0, scale, origin, n_splits, part_o, part_ml, p_lo);
        if (q_out)
            attention_fp16_tc_merge_k<true><<<dim3(H, T), 128, 0, s>>>(
                part_o, part_ml, sinks, out, T, H, n_rot, pos0, inv_freq, n_splits, *q_out, q_row0);
        else
            attention_fp16_tc_merge_k<false><<<dim3(H, T), 128, 0, s>>>(
                part_o, part_ml, sinks, out, T, H, n_rot, pos0, inv_freq, n_splits, ActQ8{}, 0);
        return;
    }
    static const bool split_off = env_int("BNK_DS_ATTN_SPLIT", 1) == 0;
    if (T <= 16 && !split_off) {
        if (ds_attn_ilp()) attention_split_k<true><<<dim3(T, H), 256, 0, s>>>(q, ring, comp, idx, k_sel, sinks, out, H, W, n_rot, pos0, inv_freq, scale, origin, 0, p_lo);
        else attention_split_k<false><<<dim3(T, H), 256, 0, s>>>(q, ring, comp, idx, k_sel, sinks, out, H, W, n_rot, pos0, inv_freq, scale, origin, 0, p_lo);
        quantize_act_rows(out, T, (int64_t) H * D, q_out, q_row0, s);
        return;
    }
    static const bool tc = env_int("BNK_DS_ATTN_TC", 1) != 0;
    if (tc && H % kTcHeads == 0 && W + (idx ? k_sel : 0) <= kTcMax) {
        attention_tc_ready();
        attention_tc_k<><<<dim3(H / kTcHeads, T), kTcThreads, kTcSmem, s>>>(q, ring, comp, idx, k_sel, sinks, out, H, W, n_rot, pos0, inv_freq, scale, origin, nullptr, nullptr, p_lo);
        quantize_act_rows(out, T, (int64_t) H * D, q_out, q_row0, s);
        return;
    }
    // BNK_DS_ATTN_BATCH=1: the batched-keys variant (slower on a V100: 52 vs 40 ms on a 2,048-token chunk with the
    // selection, 12.5 vs 7.9 window-only; the extra registers cost more occupancy than the overlap gains)
    static const bool batched = getenv("BNK_DS_ATTN_BATCH") && atoi(getenv("BNK_DS_ATTN_BATCH")) != 0;
    if (batched) attention_k<<<dim3(T, H / 8), 256, 0, s>>>(q, ring, comp, idx, k_sel, sinks, out, H, W, n_rot, pos0, inv_freq, scale, origin, p_lo);
    else attention_k1<<<dim3(T, H / 8), 256, 0, s>>>(q, ring, comp, idx, k_sel, sinks, out, H, W, n_rot, pos0, inv_freq, scale, origin, p_lo);
    quantize_act_rows(out, T, (int64_t) H * D, q_out, q_row0, s);
}

void ds_attention_tc_i8(const float * q, const half * ring, const int8_t * comp, const float * scales, const int32_t * idx,
                        int k_sel, const float * sinks, float * out, int T, int H, int W, int n_rot, const int * pos0,
                        const float * inv_freq, float scale, cudaStream_t s, int origin) {
    if (H % kTcHeads || W + k_sel > kTcMax) throw std::runtime_error("compact attention: unsupported shape");
    attention_tc_ready<true>();
    attention_tc_k<true><<<dim3(H / kTcHeads, T), kTcThreads, kTcSmem, s>>>(
        q, ring, nullptr, idx, k_sel, sinks, out, H, W, n_rot, pos0, inv_freq, scale, origin, comp, scales);
}

// ------------------------------------------------------------------------------------------ bnkv MLA attention (D=512)
// Fast two-regime exact-refinement attention for DeepSeek compressed latents:
//   - Pass 0 (local sliding window): exact FP16
//   - Pass 1 (selected compressed rows): VRAM WHT-4b (3.94x smaller VRAM!)
//   - Pass 2 (p_coarse > tau): 4-way set-associative VRAM exact-token cache (4 MB/KV-src-layer) -> pinned host_ckc fallback
//   - Multi-block race-free 4-way cache writeback updates cache for subsequent layers & steps.
__device__ __forceinline__ int ds_bnkv_set_base(int c) {
    const uint32_t h = (uint32_t) c * 2654435761u;
    return (int) ((h >> 21) & (kDsBnkvCacheSets - 1)) << 2;
}

__device__ __forceinline__ const half * ds_bnkv_cache_probe(const DsBnkvCache & cache, int c) {
    if (!cache.tag || !cache.data) return nullptr;
    const int s0 = ds_bnkv_set_base(c);
    const int4 tags = *(const int4 *) &cache.tag[s0];
    if (tags.x == c) return cache.data + (int64_t) s0 * 512;
    if (tags.y == c) return cache.data + (int64_t) (s0 + 1) * 512;
    if (tags.z == c) return cache.data + (int64_t) (s0 + 2) * 512;
    if (tags.w == c) return cache.data + (int64_t) (s0 + 3) * 512;
    return nullptr;
}

__global__ void ds_bnkv_cache_reset_k(int32_t * tag, uint32_t * stamp, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        tag[i] = -1;
        stamp[i] = 0u;
    }
}

__global__ void __launch_bounds__(256) ds_bnkv_cache_wb_k(const half * __restrict__ host_ckc, DsBnkvCache cache,
                                                          bool reset_in_wb) {
    if (!cache.data || !cache.tag || !cache.stamp || !cache.miss_cnt || !cache.miss_tok || !cache.step_ctr) return;
    const int n_miss = min(*cache.miss_cnt, kDsBnkvMissCap);
    if (n_miss <= 0 && !reset_in_wb) return;
    const uint32_t stamp = *cache.step_ctr + (reset_in_wb ? 1u : 0u);
    const int warp_id = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int n_warps = gridDim.x * 8;
    const int lane = threadIdx.x & 31;
    constexpr int D = 512;

    for (int i = warp_id; i < n_miss; i += n_warps) {
        const int c = cache.miss_tok[i];
        if (c < 0) continue;
        const int s0 = ds_bnkv_set_base(c);
        int way = -1;
        if (lane == 0) {
            const int4 tags = *(const int4 *) &cache.tag[s0];
            if (tags.x == c || tags.y == c || tags.z == c || tags.w == c) way = -1;
            else if (tags.x < 0) way = 0;
            else if (tags.y < 0) way = 1;
            else if (tags.z < 0) way = 2;
            else if (tags.w < 0) way = 3;
            else {
                const uint4 st4 = *(const uint4 *) &cache.stamp[s0];
                const uint32_t st_arr[4] = {st4.x, st4.y, st4.z, st4.w};
                const int bw = (int) ((stamp ^ (uint32_t) c) & 3u);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int cand = (bw + k) & 3;
                    if (st_arr[cand] != stamp) { way = cand; break; }
                }
                if (way < 0) way = bw;
            }
            if (way >= 0 && atomicExch(&cache.stamp[s0 + way], stamp) == stamp) way = -1;
        }
        way = __shfl_sync(0xffffffffu, way, 0);
        if (way < 0) continue;
        const int slot = s0 + way;
        const uint4 * src = (const uint4 *) (host_ckc + (int64_t) c * D);
        uint4 * dst = (uint4 *) (cache.data + (int64_t) slot * D);
        dst[lane * 2] = src[lane * 2];
        dst[lane * 2 + 1] = src[lane * 2 + 1];
        __syncwarp();
        if (lane == 0) cache.tag[slot] = c;
    }
    if (reset_in_wb) {
        __syncthreads();
        if (cache.miss_bits && threadIdx.x < kDsBnkvMissBitWords) cache.miss_bits[threadIdx.x] = 0u;
        if (threadIdx.x == 0) {
            *cache.miss_cnt = 0;
            *cache.step_ctr = stamp;
        }
    }
}

void ds_bnkv_cache_reset(const DsBnkvCache & cache, cudaStream_t s) {
    if (!cache.tag || !cache.stamp) return;
    ds_bnkv_cache_reset_k<<<(kDsBnkvCacheCap + 255) / 256, 256, 0, s>>>(cache.tag, cache.stamp, kDsBnkvCacheCap);
}

__global__ void __launch_bounds__(256) attention_bnkv_k(const float * __restrict__ q, const half * __restrict__ ring,
                                                        const uint8_t * __restrict__ ckc_q4,
                                                        const half * __restrict__ ckc_sc,
                                                        const half * __restrict__ host_ckc,
                                                        const int32_t * __restrict__ idx, int k_sel,
                                                        const float * __restrict__ sinks, float * out, int H, int W,
                                                        int n_rot, const int * pos0p, const float * inv_freq,
                                                        float scale, int origin, float tau, DsBnkvCache cache, int p_lo = 0) {
    constexpr int D = 512, NW = 8;
    __shared__ float sm_q[D];
    __shared__ float sm_qrot[D];
    __shared__ float sm_s[kTcMax];
    __shared__ float2 sm_lut[256];
    __shared__ float s_acc[NW][D];
    __shared__ float s_m[NW], s_l[NW], sm_f[NW];
    __shared__ float sm_M, sm_L, sm_thr;

    const int t = blockIdx.x, h = blockIdx.y;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int pos = *pos0p + t;

    sm_lut[tid] = make_float2(kBnkvLm4Levels[tid & 0xfu], kBnkvLm4Levels[(tid >> 4) & 0xfu]);
    const float * qp = q + ((int64_t) t * H + h) * D;
    sm_q[tid] = qp[tid] * scale;
    sm_q[tid + 256] = qp[tid + 256] * scale;
    __syncthreads();

    if (w < 2) {
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = sm_q[w * 256 + lane * 8 + i];
        bnkv_rht_fwd<8>(x);
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_qrot[w * 256 + lane * 8 + i] = x[i];
    }
    __syncthreads();

    float qv0[8], qv1[8], qr0[8], qr1[8];
    float acc_ex0[8], acc_ex1[8], acc_rot0[8], acc_rot1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv0[i] = sm_q[lane * 8 + i];
        qv1[i] = sm_q[256 + lane * 8 + i];
        qr0[i] = sm_qrot[lane * 8 + i];
        qr1[i] = sm_qrot[256 + lane * 8 + i];
        acc_ex0[i] = 0.f; acc_ex1[i] = 0.f;
        acc_rot0[i] = 0.f; acc_rot1[i] = 0.f;
    }

    float m = -1e30f, l = 0.f;
    const int p_first = max(p_lo, pos - W + 1);
    const int n_win = max(0, pos - p_first + 1);

    // Pass 0: local sliding window in exact FP16 (KB=2 ILP)
    for (int key0 = w * 2; key0 < n_win; key0 += NW * 2) {
        float sd[2], kf0[2][8], kf1[2][8];
        bool ok[2];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int key = key0 + b;
            ok[b] = key < n_win;
            float dot = 0.f;
            if (ok[b]) {
                const int p = p_first + key;
                const half * row = ring + (int64_t) (origin >= 0 ? p - origin : p % kDsRing) * D;
                const uint4 r0 = ((const uint4 *) (row + lane * 8))[0];
                const uint4 r1 = ((const uint4 *) (row + 256 + lane * 8))[0];
                const half2 * h0 = (const half2 *) &r0, * h1 = (const half2 *) &r1;
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const float2 a = __half22float2(h0[d]), c2 = __half22float2(h1[d]);
                    kf0[b][2 * d] = a.x; kf0[b][2 * d + 1] = a.y;
                    kf1[b][2 * d] = c2.x; kf1[b][2 * d + 1] = c2.y;
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) dot += qv0[i] * kf0[b][i] + qv1[i] * kf1[b][i];
            }
            sd[b] = dot;
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) sd[b] = warp_sum(sd[b]);
        float mn = m;
#pragma unroll
        for (int b = 0; b < 2; ++b) if (ok[b]) mn = fmaxf(mn, sd[b]);
        const float corr = __expf(m - mn);
        l *= corr;
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc_ex0[i] *= corr; acc_ex1[i] *= corr; }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            if (!ok[b]) continue;
            const float p_w = __expf(sd[b] - mn);
            l += p_w;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_ex0[i] += p_w * kf0[b][i];
                acc_ex1[i] += p_w * kf1[b][i];
            }
        }
        m = mn;
    }

    // Pass 1: selected compressed latents from VRAM WHT-4b (sm_lut[256], KB=4 ILP, low register footprint!)
    if (idx) {
        constexpr int KB = 4;
        for (int k0 = w * KB; k0 < k_sel; k0 += NW * KB) {
            uint32_t pk0[KB], pk1[KB];
            float sd[KB], sc0_v[KB], sc1_v[KB];
            bool ok[KB];
#pragma unroll
            for (int b = 0; b < KB; ++b) {
                const int k = k0 + b;
                const int c = (k < k_sel) ? idx[(int64_t) t * k_sel + k] : -1;
                ok[b] = c >= 0;
                float dot = 0.f;
                if (ok[b]) {
                    const uint8_t * row_q4 = ckc_q4 + (int64_t) c * 256;
                    const uint32_t p0 = ((const uint32_t *) row_q4)[lane];
                    const uint32_t p1 = ((const uint32_t *) (row_q4 + 128))[lane];
                    const float2 sc2 = __half22float2(*(const half2 *) (ckc_sc + (int64_t) c * 2));
                    pk0[b] = p0; pk1[b] = p1;
                    sc0_v[b] = sc2.x; sc1_v[b] = sc2.y;
                    const float2 a0 = sm_lut[p0 & 0xffu], a1 = sm_lut[(p0 >> 8) & 0xffu];
                    const float2 a2 = sm_lut[(p0 >> 16) & 0xffu], a3 = sm_lut[(p0 >> 24) & 0xffu];
                    const float2 b0 = sm_lut[p1 & 0xffu], b1 = sm_lut[(p1 >> 8) & 0xffu];
                    const float2 b2 = sm_lut[(p1 >> 16) & 0xffu], b3 = sm_lut[(p1 >> 24) & 0xffu];
                    const float d0 = qr0[0] * a0.x + qr0[1] * a0.y + qr0[2] * a1.x + qr0[3] * a1.y +
                                     qr0[4] * a2.x + qr0[5] * a2.y + qr0[6] * a3.x + qr0[7] * a3.y;
                    const float d1 = qr1[0] * b0.x + qr1[1] * b0.y + qr1[2] * b1.x + qr1[3] * b1.y +
                                     qr1[4] * b2.x + qr1[5] * b2.y + qr1[6] * b3.x + qr1[7] * b3.y;
                    dot = d0 * sc2.x + d1 * sc2.y;
                }
                sd[b] = dot;
            }
#pragma unroll
            for (int b = 0; b < KB; ++b) {
                sd[b] = warp_sum(sd[b]);
                if (lane == 0 && k0 + b < k_sel) sm_s[k0 + b] = ok[b] ? sd[b] : -1e30f;
            }
            float mn = m;
#pragma unroll
            for (int b = 0; b < KB; ++b) if (ok[b]) mn = fmaxf(mn, sd[b]);
            const float corr = __expf(m - mn);
            l *= corr;
            if (corr != 1.f) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc_ex0[i] *= corr; acc_ex1[i] *= corr;
                    acc_rot0[i] *= corr; acc_rot1[i] *= corr;
                }
            }
#pragma unroll
            for (int b = 0; b < KB; ++b) {
                if (!ok[b]) continue;
                const float p_w = __expf(sd[b] - mn);
                l += p_w;
                const float w0 = p_w * sc0_v[b], w1 = p_w * sc1_v[b];
                const uint32_t p0 = pk0[b], p1 = pk1[b];
                const float2 a0 = sm_lut[p0 & 0xffu], a1 = sm_lut[(p0 >> 8) & 0xffu];
                const float2 a2 = sm_lut[(p0 >> 16) & 0xffu], a3 = sm_lut[(p0 >> 24) & 0xffu];
                const float2 b0 = sm_lut[p1 & 0xffu], b1 = sm_lut[(p1 >> 8) & 0xffu];
                const float2 b2 = sm_lut[(p1 >> 16) & 0xffu], b3 = sm_lut[(p1 >> 24) & 0xffu];
                acc_rot0[0] += w0 * a0.x; acc_rot0[1] += w0 * a0.y;
                acc_rot0[2] += w0 * a1.x; acc_rot0[3] += w0 * a1.y;
                acc_rot0[4] += w0 * a2.x; acc_rot0[5] += w0 * a2.y;
                acc_rot0[6] += w0 * a3.x; acc_rot0[7] += w0 * a3.y;
                acc_rot1[0] += w1 * b0.x; acc_rot1[1] += w1 * b0.y;
                acc_rot1[2] += w1 * b1.x; acc_rot1[3] += w1 * b1.y;
                acc_rot1[4] += w1 * b2.x; acc_rot1[5] += w1 * b2.y;
                acc_rot1[6] += w1 * b3.x; acc_rot1[7] += w1 * b3.y;
            }
            m = mn;
        }
    }

    if (lane == 0) { s_m[w] = m; s_l[w] = l; }
    __syncthreads();

    if (tid == 0) {
        float M = -1e30f;
        for (int i = 0; i < NW; ++i) M = fmaxf(M, s_m[i]);
        float L = 0.f;
        for (int i = 0; i < NW; ++i) {
            const float f = s_l[i] > 0.f ? __expf(s_m[i] - M) : 0.f;
            sm_f[i] = f;
            L += s_l[i] * f;
        }
        L += __expf(sinks[h] - M);
        sm_M = M;
        sm_L = L;
        sm_thr = M + logf(fmaxf(tau * L, 1e-30f));
    }
    __syncthreads();

    const float fw = sm_f[w];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc_ex0[i] *= fw; acc_ex1[i] *= fw;
        acc_rot0[i] *= fw; acc_rot1[i] *= fw;
    }

    // Pass 2: exact FP16 refinement (2-way VRAM cache first, pinned host_ckc fallback on miss!)
    float dl_w = 0.f;
    if (idx && host_ckc) {
        const float M = sm_M, thr = sm_thr;
        for (int k = w; k < k_sel; k += NW) {
            const float s_c = sm_s[k];
            if (s_c <= thr) continue;
            const int c = idx[(int64_t) t * k_sel + k];
            const half * hrow = ds_bnkv_cache_probe(cache, c);
            if (!hrow) {
                hrow = host_ckc + (int64_t) c * D;
                if (lane == 0 && cache.miss_cnt && cache.miss_tok) {
                    bool push = true;
                    if (cache.miss_bits) {
                        const uint32_t bit = 1u << (c & 31);
                        const uint32_t prev = atomicOr(&cache.miss_bits[(c >> 5) & (kDsBnkvMissBitWords - 1)], bit);
                        push = (prev & bit) == 0u;
                    }
                    if (push) {
                        const int dst = atomicAdd(cache.miss_cnt, 1);
                        if (dst < kDsBnkvMissCap) cache.miss_tok[dst] = c;
                    }
                }
            }
            const uint4 r0 = ((const uint4 *) (hrow + lane * 8))[0];
            const uint4 r1 = ((const uint4 *) (hrow + 256 + lane * 8))[0];
            const half2 * h0 = (const half2 *) &r0, * h1 = (const half2 *) &r1;
            float ex0[8], ex1[8];
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const float2 a = __half22float2(h0[d]), b = __half22float2(h1[d]);
                ex0[2 * d] = a.x; ex0[2 * d + 1] = a.y;
                ex1[2 * d] = b.x; ex1[2 * d + 1] = b.y;
            }
            float s_ex = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) s_ex += qv0[i] * ex0[i] + qv1[i] * ex1[i];
            s_ex = warp_sum(s_ex);
            const float p_ex = __expf(fminf(s_ex - M, 40.f));
            const float p_c = __expf(s_c - M);
            dl_w += (p_ex - p_c);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_ex0[i] += p_ex * ex0[i];
                acc_ex1[i] += p_ex * ex1[i];
            }
            const uint8_t * row_q4 = ckc_q4 + (int64_t) c * 256;
            const uint32_t pk0 = ((const uint32_t *) row_q4)[lane];
            const uint32_t pk1 = ((const uint32_t *) (row_q4 + 128))[lane];
            const float2 sc2 = __half22float2(*(const half2 *) (ckc_sc + (int64_t) c * 2));
            const float w0 = -p_c * sc2.x, w1 = -p_c * sc2.y;
            const float2 c0 = sm_lut[pk0 & 0xffu], c1 = sm_lut[(pk0 >> 8) & 0xffu];
            const float2 c2 = sm_lut[(pk0 >> 16) & 0xffu], c3 = sm_lut[(pk0 >> 24) & 0xffu];
            const float2 d0 = sm_lut[pk1 & 0xffu], d1 = sm_lut[(pk1 >> 8) & 0xffu];
            const float2 d2 = sm_lut[(pk1 >> 16) & 0xffu], d3 = sm_lut[(pk1 >> 24) & 0xffu];
            acc_rot0[0] += w0 * c0.x; acc_rot0[1] += w0 * c0.y;
            acc_rot0[2] += w0 * c1.x; acc_rot0[3] += w0 * c1.y;
            acc_rot0[4] += w0 * c2.x; acc_rot0[5] += w0 * c2.y;
            acc_rot0[6] += w0 * c3.x; acc_rot0[7] += w0 * c3.y;
            acc_rot1[0] += w1 * d0.x; acc_rot1[1] += w1 * d0.y;
            acc_rot1[2] += w1 * d1.x; acc_rot1[3] += w1 * d1.y;
            acc_rot1[4] += w1 * d2.x; acc_rot1[5] += w1 * d2.y;
            acc_rot1[6] += w1 * d3.x; acc_rot1[7] += w1 * d3.y;
        }
    }

    // Reduce rotated accumulators + inverse WHT once in warp 0
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[w][lane * 8 + i] = acc_rot0[i];
        s_acc[w][256 + lane * 8 + i] = acc_rot1[i];
    }
    if (lane == 0) s_l[w] = dl_w;
    __syncthreads();

    float rot0[8], rot1[8];
    if (w == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a0 = 0.f, a1 = 0.f;
            for (int wi = 0; wi < NW; ++wi) {
                a0 += s_acc[wi][lane * 8 + i];
                a1 += s_acc[wi][256 + lane * 8 + i];
            }
            rot0[i] = a0;
            rot1[i] = a1;
        }
        bnkv_rht_inv<8>(rot0);
        bnkv_rht_inv<8>(rot1);
    }
    __syncthreads();

    // Reduce exact accumulators, combine with inverse-rotated coarse, normalize & de-RoPE
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[w][lane * 8 + i] = acc_ex0[i];
        s_acc[w][256 + lane * 8 + i] = acc_ex1[i];
    }
    __syncthreads();

    if (w == 0) {
        float L_tot = sm_L;
        for (int wi = 0; wi < NW; ++wi) L_tot += s_l[wi];
        const float inv = 1.f / fmaxf(L_tot, 1e-30f);
        float out0[8], out1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float e0 = 0.f, e1 = 0.f;
            for (int wi = 0; wi < NW; ++wi) {
                e0 += s_acc[wi][lane * 8 + i];
                e1 += s_acc[wi][256 + lane * 8 + i];
            }
            out0[i] = (e0 + rot0[i]) * inv;
            out1[i] = (e1 + rot1[i]) * inv;
        }
        const int r0 = D - n_rot;
        if (lane * 8 + 7 >= r0) {
#pragma unroll
            for (int d = 0; d < 8; d += 2) {
                const int dim = lane * 8 + d;
                if (dim >= r0) {
                    float sn, cs;
                    rot_sc(pos, inv_freq, (dim - r0) >> 1, sn, cs);
                    const float a = out0[d], b = out0[d + 1];
                    out0[d] = a * cs + b * sn;
                    out0[d + 1] = -a * sn + b * cs;
                }
            }
        }
        if (256 + lane * 8 + 7 >= r0) {
#pragma unroll
            for (int d = 0; d < 8; d += 2) {
                const int dim = 256 + lane * 8 + d;
                if (dim >= r0) {
                    float sn, cs;
                    rot_sc(pos, inv_freq, (dim - r0) >> 1, sn, cs);
                    const float a = out1[d], b = out1[d + 1];
                    out1[d] = a * cs + b * sn;
                    out1[d + 1] = -a * sn + b * cs;
                }
            }
        }
        float * op = out + ((int64_t) t * H + h) * D;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            op[lane * 8 + i] = out0[i];
            op[256 + lane * 8 + i] = out1[i];
        }
    }
}

// ------------------------------------------------------------------------------------------ bnkv MLA Tensor-Core attention (D=512, 16 heads/block)
// Multi-head Volta/wmma Tensor-Core two-regime exact-refinement attention for DeepSeek compressed latents:
//   - 16 query heads share ONE SMEM unpack of every WHT-4b latent (16x fewer HBM/L2 loads & unpacks vs 1-head/block!)
//   - Pass 0 (local window): exact FP16 via wmma, O_ex staged into out[]
//   - Pass 1 (selected compressed latents): VRAM WHT-4b unpacked via sm_lut[256] into Ks, wmma S & O_rot,
//     full FP32 coarse logits saved in S_hist[16][512]
//   - Pass 2 (16-head union of keys with p_coarse > tau):
//     Stage 2a subtracts coarse WHT-4b from O_rot via wmma, applies 1 inverse RHT;
//     Stage 2b adds exact FP16 from 2-way VRAM cache (host_ckc on miss, 16x fewer cold PCIe reads!) via wmma.
constexpr int kBnkvTcHeads = 16, kBnkvTcRows = 32, kBnkvTcThreads = 256, kBnkvTcMaxSel = 512;
constexpr size_t kBnkvTcQ = (size_t) kBnkvTcHeads * kTcLd * 2;                    // 16,640 B
constexpr size_t kBnkvTcK = (size_t) kBnkvTcRows * kTcLd * 2;                     // 33,280 B
constexpr size_t kBnkvTcS = (size_t) 8 * 16 * 16 * 4;                             //  8,192 B
constexpr size_t kBnkvTcP = (size_t) kBnkvTcHeads * kTcLdP * 2;                   //  1,280 B
constexpr size_t kBnkvTcHist = (size_t) kBnkvTcHeads * kBnkvTcMaxSel * 4;         // 32,768 B (exact FP32 coarse logits)
constexpr size_t kBnkvTcSmem = kBnkvTcQ + kBnkvTcK + kBnkvTcS + kBnkvTcP + kBnkvTcHist; // 92,160 B (90.0 KB)
static_assert(kBnkvTcQ + kBnkvTcK >= (size_t) kBnkvTcHeads * 512 * 4, "Os fits in Qs + Ks");
static_assert(kBnkvTcSmem <= 94 * 1024, "fits V100 96 KB shared memory with static arrays");

template <int ZH_MODE>
__global__ void __launch_bounds__(kBnkvTcThreads, 1)
attention_bnkv_tc_k(const float * __restrict__ q, const half * __restrict__ ring,
                    const uint8_t * __restrict__ ckc_q4, const uint8_t * __restrict__ ckc_qh,
                    const half * __restrict__ ckc_sc,
                    const half * __restrict__ host_ckc, const int32_t * __restrict__ idx, int k_sel,
                    const float * __restrict__ sinks, float * out, int H, int W, int n_rot,
                    const int * pos0p, const float * inv_freq, float scale, int origin, float tau,
                    DsBnkvCache cache, int p_lo = 0) {
    namespace wm = nvcuda::wmma;
    constexpr bool IS_ZH = (ZH_MODE != 0);
    constexpr int kE8Mode = (ZH_MODE == 1) ? 64 : 45;
    constexpr int D = 512;
    extern __shared__ __align__(32) unsigned char tc_smem[];
    half * Qs = (half *) tc_smem;
    half * Ks = (half *) (tc_smem + kBnkvTcQ);
    float * Ss = (float *) (tc_smem + kBnkvTcQ + kBnkvTcK);
    half * Ps = (half *) (tc_smem + kBnkvTcQ + kBnkvTcK + kBnkvTcS);
    float * S_hist = (float *) (tc_smem + kBnkvTcQ + kBnkvTcK + kBnkvTcS + kBnkvTcP);
    float * Os = (float *) tc_smem;   // [16][512] FP32 = 32,768 B (reuses Qs + Ks)

    __shared__ half2 sm_lut[256];
    __shared__ int32_t s_sel[kBnkvTcMaxSel];
    __shared__ int16_t s_ref[kBnkvTcMaxSel];
    __shared__ int s_nref;
    __shared__ float s_qf[kBnkvTcHeads], s_corr[kBnkvTcHeads], s_m[kBnkvTcHeads], s_l[kBnkvTcHeads];
    __shared__ float s_mp0[kBnkvTcHeads], s_thr[kBnkvTcHeads], s_madd[kBnkvTcHeads], s_ladd[kBnkvTcHeads];
    __shared__ float s_lsub[kBnkvTcHeads];

    const int t = blockIdx.y, hb = blockIdx.x * kBnkvTcHeads;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pos = *pos0p + t;
    const int p_first = max(p_lo, pos - W + 1);
    const int n_win = max(0, pos - p_first + 1);

    if constexpr (!IS_ZH) {
        sm_lut[tid] = __floats2half2_rn(kBnkvLm4Levels[tid & 0xfu], kBnkvLm4Levels[(tid >> 4) & 0xfu]);
    }
    if (idx) {
        for (int j = tid; j < k_sel; j += kBnkvTcThreads) s_sel[j] = idx[(int64_t) t * k_sel + j];
    }

    // Fragment row map (16x16 accumulator)
    Ss[tid] = (float) (tid >> 4);
    __syncthreads();
    int rowmap[8];
    {
        wm::fragment<wm::accumulator, 16, 16, 16, float> f;
        wm::load_matrix_sync(f, Ss, 16, wm::mem_row_major);
#pragma unroll
        for (int i = 0; i < 8; ++i) rowmap[i] = (int) f.x[i];
    }

    // Load exact FP16 Q into Qs[16][kTcLd]
    auto load_q_exact = [&]() {
        for (int hh = warp; hh < kBnkvTcHeads; hh += 8) {
            const float * qr = q + ((int64_t) t * H + hb + hh) * D;
            float a = 0.f;
            for (int c = lane; c < D; c += 32) a = fmaxf(a, fabsf(qr[c]));
            a = warp_max(a);
            const int e = a > 0.f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
            const float up = ldexpf(1.f, 12 - e);
            for (int c = lane; c < D; c += 32) Qs[hh * kTcLd + c] = __float2half_rn(qr[c] * up);
            if (lane == 0) s_qf[hh] = scale / up;
        }
    };
    load_q_exact();
    __syncthreads();

    const int sr = warp & 1, sk = (warp >> 1) * 128;
    const int oc = warp * 64;
    const int hh = tid >> 4, lr = tid & 15;
    const int fr = tid >> 3, fv = (tid & 7) * 64;   // 32 rows x 8 threads/row (64 dims/thread)

    wm::fragment<wm::accumulator, 16, 16, 16, float> o[4];
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.f);

    float m = -1e30f, l = 0.f;

    // ---- Pass 0: local sliding window in exact FP16 (wmma)
    for (int r0 = 0; r0 < n_win; r0 += kBnkvTcRows) {
        const int j = r0 + fr;
        if (j < n_win) {
            const int p = p_first + j;
            const half * src = ring + (int64_t) (origin >= 0 ? p - origin : p % kDsRing) * D + fv;
            const uint4 * s4 = (const uint4 *) src;
            uint4 * d4 = (uint4 *) (Ks + fr * kTcLd + fv);
#pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = s4[i];
        } else {
            uint4 * d4 = (uint4 *) (Ks + fr * kTcLd + fv);
#pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.f);
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                wm::load_matrix_sync(a, Qs + sk + kk, kTcLd);
                wm::load_matrix_sync(b, Ks + sr * 16 * kTcLd + sk + kk, kTcLd);
                wm::mma_sync(acc, a, b, acc);
            }
            wm::store_matrix_sync(Ss + warp * 256, acc, 16, wm::mem_row_major);
        }
        __syncthreads();

        {
            const float qf = s_qf[hh];
            float sv[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int rr = lr + 16 * k, jj = r0 + rr;
                const float * ps = Ss + (rr >> 4) * 256 + hh * 16 + (rr & 15);
                sv[k] = (jj < n_win) ? (ps[0] + ps[2 * 256] + ps[4 * 256] + ps[6 * 256]) * qf : -1e30f;
            }
            float mt = fmaxf(sv[0], sv[1]);
#pragma unroll
            for (int off = 8; off; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float mn = fmaxf(m, mt);
            const float corr = __expf(m - mn);
            float psum = 0.f;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float pv = (r0 + lr + 16 * k < n_win) ? __expf(sv[k] - mn) : 0.f;
                psum += pv;
                Ps[hh * kTcLdP + lr + 16 * k] = __float2half_rn(pv * kTcPScale);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
            l = l * corr + psum;
            m = mn;
            if (lr == 0) s_corr[hh] = corr;
        }
        __syncthreads();

#pragma unroll
        for (int f = 0; f < 4; ++f)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[f].x[i] *= s_corr[rowmap[i]];
#pragma unroll
        for (int rt = 0; rt < kBnkvTcRows; rt += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
            wm::load_matrix_sync(a, Ps + rt, kTcLdP);
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
                wm::load_matrix_sync(b, Ks + rt * kTcLd + oc + f * 16, kTcLd);
                wm::mma_sync(o[f], a, b, o[f]);
            }
        }
        __syncthreads();
    }

    // Save Pass 0 exact O_ex into out[] temporarily (zero extra workspace, 32 KB write to L2!)
    if (lr == 0) s_mp0[hh] = m;
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::store_matrix_sync(Os + oc + f * 16, o[f], D, wm::mem_row_major);
    __syncthreads();
    for (int i = tid; i < kBnkvTcHeads * (D / 4); i += kBnkvTcThreads) {
        const int h_loc = i / (D / 4), c4 = (i % (D / 4)) * 4;
        *(float4 *) (out + ((int64_t) t * H + hb + h_loc) * D + c4) = *(const float4 *) (Os + h_loc * D + c4);
    }
    __syncthreads();

    // ---- Pass 1: selected compressed latents in VRAM WHT-4b (16 heads share 1 SMEM unpack!)
    // Load RHT(Q) into Qs[16][kTcLd]
    for (int h_loc = warp; h_loc < kBnkvTcHeads; h_loc += 8) {
        const float * qr = q + ((int64_t) t * H + hb + h_loc) * D;
        float x0[8], x1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x0[i] = qr[lane * 8 + i];
            x1[i] = qr[256 + lane * 8 + i];
        }
        bnkv_rht_fwd<8>(x0);
        bnkv_rht_fwd<8>(x1);
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a = fmaxf(a, fmaxf(fabsf(x0[i]), fabsf(x1[i])));
        a = warp_max(a);
        const int e = a > 0.f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = ldexpf(1.f, 12 - e);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            Qs[h_loc * kTcLd + lane * 8 + i] = __float2half_rn(x0[i] * up);
            Qs[h_loc * kTcLd + 256 + lane * 8 + i] = __float2half_rn(x1[i] * up);
        }
        if (lane == 0) s_qf[h_loc] = scale / up;
    }
    __syncthreads();

#pragma unroll
    for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.f);

    if (idx && k_sel > 0) {
        const int lane8 = tid & 7;
        const int half_id = lane8 >> 2;   // 0 for dims 0..255 (sc0), 1 for dims 256..511 (sc1)
        const int c8_base = lane8 * 8;    // 8 uint32_t = 64 dims per thread
        for (int r0 = 0; r0 < k_sel; r0 += kBnkvTcRows) {
            const int j = r0 + fr;
            const int c = (j < k_sel) ? s_sel[j] : -1;
            uint4 * d4 = (uint4 *) (Ks + fr * kTcLd + fv);
            if (c >= 0) {
                if constexpr (IS_ZH) {
                    const int64_t row_half = (int64_t) c * 2 + half_id;
                    const int c8_half = (lane8 & 3) * 8;
                    const half sc_h = ckc_sc[row_half];
#pragma unroll
                    for (int i = 0; i < 8; ++i) d4[i] = bnkv_e8_deq8_mode<kE8Mode>(ckc_q4, ckc_qh, row_half, 256, c8_half + i, sc_h);
                } else {
                    const uint32_t * qp4 = (const uint32_t *) (ckc_q4 + (int64_t) c * 256) + c8_base;
                    const half2 sc2 = __half2half2(ckc_sc[(int64_t) c * 2 + half_id]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t pk = qp4[i];
                        uint4 u;
                        half2 * h2 = (half2 *) &u;
                        h2[0] = __hmul2(sm_lut[pk & 0xffu], sc2);
                        h2[1] = __hmul2(sm_lut[(pk >> 8) & 0xffu], sc2);
                        h2[2] = __hmul2(sm_lut[(pk >> 16) & 0xffu], sc2);
                        h2[3] = __hmul2(sm_lut[(pk >> 24) & 0xffu], sc2);
                        d4[i] = u;
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) d4[i] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            {
                wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
                wm::fill_fragment(acc, 0.f);
#pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                    wm::load_matrix_sync(a, Qs + sk + kk, kTcLd);
                    wm::load_matrix_sync(b, Ks + sr * 16 * kTcLd + sk + kk, kTcLd);
                    wm::mma_sync(acc, a, b, acc);
                }
                wm::store_matrix_sync(Ss + warp * 256, acc, 16, wm::mem_row_major);
            }
            __syncthreads();

            {
                const float qf = s_qf[hh];
                float sv[2];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int rr = lr + 16 * k, jj = r0 + rr;
                    const bool ok = jj < k_sel && s_sel[jj] >= 0;
                    const float * ps = Ss + (rr >> 4) * 256 + hh * 16 + (rr & 15);
                    sv[k] = ok ? (ps[0] + ps[2 * 256] + ps[4 * 256] + ps[6 * 256]) * qf : -1e30f;
                    if (jj < k_sel) S_hist[hh * kBnkvTcMaxSel + jj] = sv[k];
                }
                float mt = fmaxf(sv[0], sv[1]);
#pragma unroll
                for (int off = 8; off; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
                const float mn = fmaxf(m, mt);
                const float corr = __expf(m - mn);
                float psum = 0.f;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int jj = r0 + lr + 16 * k;
                    const bool ok = jj < k_sel && s_sel[jj] >= 0;
                    const float pv = ok ? __expf(sv[k] - mn) : 0.f;
                    psum += pv;
                    Ps[hh * kTcLdP + lr + 16 * k] = __float2half_rn(pv * kTcPScale);
                }
#pragma unroll
                for (int off = 8; off; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
                l = l * corr + psum;
                m = mn;
                if (lr == 0) s_corr[hh] = corr;
            }
            __syncthreads();

#pragma unroll
            for (int f = 0; f < 4; ++f)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[f].x[i] *= s_corr[rowmap[i]];
#pragma unroll
            for (int rt = 0; rt < kBnkvTcRows; rt += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                wm::load_matrix_sync(a, Ps + rt, kTcLdP);
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
                    wm::load_matrix_sync(b, Ks + rt * kTcLd + oc + f * 16, kTcLd);
                    wm::mma_sync(o[f], a, b, o[f]);
                }
            }
            __syncthreads();
        }
    }

    if (lr == 0) {
        const float L_tot = l + __expf(sinks[hb + hh] - m);
        s_m[hh] = m;
        s_l[hh] = L_tot;
        s_thr[hh] = m + logf(fmaxf(tau * L_tot, 1e-30f));
        s_lsub[hh] = 0.f;
        s_madd[hh] = -1e30f;
        s_ladd[hh] = 0.f;
    }
    if (tid == 0) s_nref = 0;
    __syncthreads();

    // Build 16-head union list of compressed keys k in [0..k_sel) with S_hist[h][k] > thr[h]
    if constexpr (!IS_ZH) {
        if (idx && host_ckc && k_sel > 0) {
            for (int k = tid; k < k_sel; k += kBnkvTcThreads) {
                if (s_sel[k] < 0) continue;
                bool hit = false;
#pragma unroll
                for (int h_loc = 0; h_loc < kBnkvTcHeads; ++h_loc) {
                    if (S_hist[h_loc * kBnkvTcMaxSel + k] > s_thr[h_loc]) { hit = true; break; }
                }
                if (hit) {
                    const int dst = atomicAdd(&s_nref, 1);
                    s_ref[dst] = (int16_t) k;
                }
            }
        }
    }
    __syncthreads();

    const int n_ref = IS_ZH ? 0 : s_nref;

    // ---- Stage 2a: Subtract coarse WHT-4b contribution for refined tokens from O_rot via wmma
    if (n_ref > 0) {
        const int lane8 = tid & 7;
        const int half_id = lane8 >> 2;
        const int c8_base = lane8 * 8;
        float lsub_acc = 0.f;
        const float M_h = s_m[hh], thr_h = s_thr[hh];
        for (int u0 = 0; u0 < n_ref; u0 += kBnkvTcRows) {
            const int u = u0 + fr;
            const int c = (u < n_ref) ? s_sel[s_ref[u]] : -1;
            uint4 * d4 = (uint4 *) (Ks + fr * kTcLd + fv);
            if (c >= 0) {
                const uint32_t * qp4 = (const uint32_t *) (ckc_q4 + (int64_t) c * 256) + c8_base;
                const half2 sc2 = __half2half2(ckc_sc[(int64_t) c * 2 + half_id]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t pk = qp4[i];
                    uint4 u4;
                    half2 * h2 = (half2 *) &u4;
                    h2[0] = __hmul2(sm_lut[pk & 0xffu], sc2);
                    h2[1] = __hmul2(sm_lut[(pk >> 8) & 0xffu], sc2);
                    h2[2] = __hmul2(sm_lut[(pk >> 16) & 0xffu], sc2);
                    h2[3] = __hmul2(sm_lut[(pk >> 24) & 0xffu], sc2);
                    d4[i] = u4;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) d4[i] = make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int uu = u0 + lr + 16 * k;
                float pc = 0.f;
                if (uu < n_ref) {
                    const float sc_v = S_hist[hh * kBnkvTcMaxSel + s_ref[uu]];
                    if (sc_v > thr_h) pc = __expf(sc_v - M_h);
                }
                lsub_acc += pc;
                Ps[hh * kTcLdP + lr + 16 * k] = __float2half_rn(-pc * kTcPScale);
            }
            __syncthreads();

#pragma unroll
            for (int rt = 0; rt < kBnkvTcRows; rt += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                wm::load_matrix_sync(a, Ps + rt, kTcLdP);
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
                    wm::load_matrix_sync(b, Ks + rt * kTcLd + oc + f * 16, kTcLd);
                    wm::mma_sync(o[f], a, b, o[f]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int off = 8; off; off >>= 1) lsub_acc += __shfl_xor_sync(0xffffffffu, lsub_acc, off);
        if (lr == 0) s_lsub[hh] = lsub_acc;
    }

    // Store O_rot to Os, apply 1 inverse RHT per 256-dim half, and merge with O_ex (rescaled from m_p0 to s_m) in out[]!
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::store_matrix_sync(Os + oc + f * 16, o[f], D, wm::mem_row_major);
    __syncthreads();

    for (int h_loc = warp; h_loc < kBnkvTcHeads; h_loc += 8) {
        float x0[8], x1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x0[i] = Os[h_loc * D + lane * 8 + i];
            x1[i] = Os[h_loc * D + 256 + lane * 8 + i];
        }
        bnkv_rht_inv<8>(x0);
        bnkv_rht_inv<8>(x1);
        const float cp0 = __expf(s_mp0[h_loc] - s_m[h_loc]);
        float * op = out + ((int64_t) t * H + hb + h_loc) * D;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            op[lane * 8 + i] = op[lane * 8 + i] * cp0 + x0[i];
            op[256 + lane * 8 + i] = op[256 + lane * 8 + i] * cp0 + x1[i];
        }
    }
    __syncthreads();

    // ---- Stage 2b: Add exact FP16 for refined tokens (2-way VRAM cache -> host_ckc on miss, shared across 16 heads!)
    if (n_ref > 0) {
        load_q_exact();
        __syncthreads();
#pragma unroll
        for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.f);
        float m_add = -1e30f, l_add = 0.f;
        const float thr_h = s_thr[hh];

        for (int u0 = 0; u0 < n_ref; u0 += kBnkvTcRows) {
            const int u = u0 + fr;
            uint4 * d4 = (uint4 *) (Ks + fr * kTcLd + fv);
            if (u < n_ref) {
                const int c = s_sel[s_ref[u]];
                const half * hrow = ds_bnkv_cache_probe(cache, c);
                if (!hrow) {
                    hrow = host_ckc + (int64_t) c * D;
                    if ((tid & 7) == 0 && cache.miss_cnt && cache.miss_tok) {
                        bool push = true;
                        if (cache.miss_bits) {
                            const uint32_t bit = 1u << (c & 31);
                            const uint32_t prev = atomicOr(&cache.miss_bits[(c >> 5) & (kDsBnkvMissBitWords - 1)], bit);
                            push = (prev & bit) == 0u;
                        }
                        if (push) {
                            const int dst = atomicAdd(cache.miss_cnt, 1);
                            if (dst < kDsBnkvMissCap) cache.miss_tok[dst] = c;
                        }
                    }
                }
                const uint4 * s4 = (const uint4 *) (hrow + fv);
#pragma unroll
                for (int i = 0; i < 8; ++i) d4[i] = s4[i];
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) d4[i] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            {
                wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
                wm::fill_fragment(acc, 0.f);
#pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                    wm::load_matrix_sync(a, Qs + sk + kk, kTcLd);
                    wm::load_matrix_sync(b, Ks + sr * 16 * kTcLd + sk + kk, kTcLd);
                    wm::mma_sync(acc, a, b, acc);
                }
                wm::store_matrix_sync(Ss + warp * 256, acc, 16, wm::mem_row_major);
            }
            __syncthreads();

            {
                const float qf = s_qf[hh];
                float sv[2];
                bool act_k[2];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int rr = lr + 16 * k, uu = u0 + rr;
                    act_k[k] = (uu < n_ref) && (S_hist[hh * kBnkvTcMaxSel + s_ref[uu]] > thr_h);
                    const float * ps = Ss + (rr >> 4) * 256 + hh * 16 + (rr & 15);
                    sv[k] = act_k[k] ? (ps[0] + ps[2 * 256] + ps[4 * 256] + ps[6 * 256]) * qf : -1e30f;
                }
                float mt = fmaxf(sv[0], sv[1]);
#pragma unroll
                for (int off = 8; off; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
                const float mn = fmaxf(m_add, mt);
                const float corr = (m_add > -1e29f && mn > -1e29f) ? __expf(m_add - mn) : 0.f;
                float psum = 0.f;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const float pv = (act_k[k] && mn > -1e29f) ? __expf(sv[k] - mn) : 0.f;
                    psum += pv;
                    Ps[hh * kTcLdP + lr + 16 * k] = __float2half_rn(pv * kTcPScale);
                }
#pragma unroll
                for (int off = 8; off; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
                l_add = l_add * corr + psum;
                m_add = mn;
                if (lr == 0) s_corr[hh] = corr;
            }
            __syncthreads();

#pragma unroll
            for (int f = 0; f < 4; ++f)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[f].x[i] *= s_corr[rowmap[i]];
#pragma unroll
            for (int rt = 0; rt < kBnkvTcRows; rt += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                wm::load_matrix_sync(a, Ps + rt, kTcLdP);
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
                    wm::load_matrix_sync(b, Ks + rt * kTcLd + oc + f * 16, kTcLd);
                    wm::mma_sync(o[f], a, b, o[f]);
                }
            }
            __syncthreads();
        }

        if (lr == 0) { s_madd[hh] = m_add; s_ladd[hh] = l_add; }
#pragma unroll
        for (int f = 0; f < 4; ++f) wm::store_matrix_sync(Os + oc + f * 16, o[f], D, wm::mem_row_major);
        __syncthreads();
    }

    // ---- Final combine, normalize, and de-RoPE
    const int r0d = D - n_rot;
    for (int i = tid; i < kBnkvTcHeads * (D / 2); i += kBnkvTcThreads) {
        const int h_loc = i / (D / 2), c = (i % (D / 2)) * 2;
        const float M_g = s_m[h_loc];
        const float M_a = s_madd[h_loc];
        const float L_g = fmaxf(s_l[h_loc] - s_lsub[h_loc], 0.f);
        const float L_a = s_ladd[h_loc];
        const float M_fin = fmaxf(M_g, M_a);
        const float cg = (M_g > -1e29f) ? __expf(M_g - M_fin) : 0.f;
        const float ca = (L_a > 0.f && M_a > -1e29f) ? __expf(M_a - M_fin) : 0.f;
        const float inv = 1.f / (kTcPScale * fmaxf(L_g * cg + L_a * ca, 1e-30f));
        float * op = out + ((int64_t) t * H + hb + h_loc) * D + c;
        const float2 base = *(const float2 *) op;
        float a = base.x * cg, b = base.y * cg;
        if (n_ref > 0 && ca > 0.f) {
            const float2 addv = *(const float2 *) (Os + h_loc * D + c);
            a += addv.x * ca;
            b += addv.y * ca;
        }
        a *= inv; b *= inv;
        if (c >= r0d) {
            float sn, cs;
            rot_sc(pos, inv_freq, (c - r0d) >> 1, sn, cs);
            const float a0 = a;
            a = a0 * cs + b * sn;
            b = -a0 * sn + b * cs;
        }
        *(float2 *) op = make_float2(a, b);
    }
}

// ------------------------------------------------------------------------------------------ 2-Kernel Split-KV Tensor-Core MLA (fills all 80 V100 SMs at T=1..8!)
// Kernel 1 (ds_bnkv_split_p01_k): grid = dim3(H/16, T, n_splits) -> 80 CTAs at T=5, n_splits=4 (58 KB SMEM!).
//   - split == 0: exact FP16 sliding window (Pass 0) -> part_o[0], part_ml[0]
//   - split >= 1: WHT-4b selected latents sliced across (n_splits - 1) splits -> part_o[split], part_ml[split], L2 FP32 s_hist
// Kernel 2 (ds_bnkv_refine_combine_k): grid = dim3(H/16, T) (58 KB SMEM!).
//   - Combines partial splits, scans L2 s_hist for 16-head union n_ref; fast-paths n_ref==0 with 1 RHT_inv + de-RoPE;
//     when n_ref > 0, runs Stage 2a (coarse sub using L2 s_hist, no Q*K^T!) + Stage 2b (exact FP16 4-way cache).
constexpr size_t kBnkvSpSmem = kBnkvTcQ + kBnkvTcK + kBnkvTcS + kBnkvTcP;   // 59,392 B (58.0 KB)
static_assert(kBnkvTcQ + kBnkvTcK >= (size_t) kBnkvTcHeads * 512 * 4, "Os fits in Qs + Ks");

template <int ZH_MODE, typename CutlassTag = cutlass_tag>
__global__ void __launch_bounds__(kBnkvTcThreads, 1)
ds_bnkv_split_p01_k(const float * __restrict__ q, const half * __restrict__ ring,
                    const uint8_t * __restrict__ ckc_q4, const uint8_t * __restrict__ ckc_qh,
                    const half * __restrict__ ckc_sc,
                    const int32_t * __restrict__ idx, int k_sel, int T, int H, int W,
                    const int * pos0p, float scale, int origin, int n_splits, DsBnkvCache cache, int p_lo = 0) {
    namespace wm = nvcuda::wmma;
    constexpr bool IS_ZH = (ZH_MODE != 0);
    constexpr int kE8Mode = (ZH_MODE == 1) ? 64 : 45;
    constexpr int D = 512;
    extern __shared__ __align__(32) unsigned char tc_smem[];
    half * Qs = (half *) tc_smem;
    half * Ks = (half *) (tc_smem + kBnkvTcQ);
    float * Ss = (float *) (tc_smem + kBnkvTcQ + kBnkvTcK);
    half * Ps = (half *) (tc_smem + kBnkvTcQ + kBnkvTcK + kBnkvTcS);
    float * Os = (float *) tc_smem;

    __shared__ half2 sm_lut[256];
    __shared__ int32_t s_tile_sel[kBnkvTcRows];
    __shared__ float s_qf[kBnkvTcHeads], s_corr[kBnkvTcHeads];

    const int hb = blockIdx.x * kBnkvTcHeads;
    const int t = blockIdx.y;
    const int split = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pos = *pos0p + t;

    // Reset per-step miss tracking before Kernel 2 starts (single CTA (0,0,0) -> enables multi-block writeback!)
    if constexpr (!IS_ZH) {
        if (split == 0 && blockIdx.x == 0 && t == 0) {
            if (cache.miss_bits && tid < kDsBnkvMissBitWords) cache.miss_bits[tid] = 0u;
            if (tid == 0) {
                if (cache.miss_cnt) *cache.miss_cnt = 0;
                if (cache.step_ctr) atomicAdd(cache.step_ctr, 1u);
            }
        }
    }

    const int sr = warp & 1, sk = (warp >> 1) * 128;
    const int oc = warp * 64;
    const int hh = tid >> 4, lr = tid & 15;
    const int fr = tid >> 3, fv = (tid & 7) * 64;

    if (split > 0) {
        const int n_p1 = n_splits - 1;
        const int n_tiles = (k_sel + kBnkvTcRows - 1) / kBnkvTcRows;
        const int t_per = (n_tiles + n_p1 - 1) / n_p1;
        const int tbeg = (split - 1) * t_per;
        const int tend = min(n_tiles, tbeg + t_per);
        if (!idx || k_sel <= 0 || tbeg >= tend) {
            if (lr == 0) {
                const int64_t slot = ((int64_t) split * T + t) * H + hb + hh;
                cache.part_ml[slot * 2] = -1e30f;
                cache.part_ml[slot * 2 + 1] = 0.f;
            }
            return;
        }
        if constexpr (!IS_ZH) {
            sm_lut[tid] = __floats2half2_rn(kBnkvLm4Levels[tid & 0xfu], kBnkvLm4Levels[(tid >> 4) & 0xfu]);
        }
        Ss[tid] = (float) (tid >> 4);
        for (int h_loc = warp; h_loc < kBnkvTcHeads; h_loc += 8) {
            const float * qr = q + ((int64_t) t * H + hb + h_loc) * D;
            float x0[8], x1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                x0[i] = qr[lane * 8 + i];
                x1[i] = qr[256 + lane * 8 + i];
            }
            bnkv_rht_fwd<8>(x0);
            bnkv_rht_fwd<8>(x1);
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) a = fmaxf(a, fmaxf(fabsf(x0[i]), fabsf(x1[i])));
            a = warp_max(a);
            const int e = a > 0.f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
            const float up = ldexpf(1.f, 12 - e);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                Qs[h_loc * kTcLd + lane * 8 + i] = __float2half_rn(x0[i] * up);
                Qs[h_loc * kTcLd + 256 + lane * 8 + i] = __float2half_rn(x1[i] * up);
            }
            if (lane == 0) s_qf[h_loc] = scale / up;
        }
        __syncthreads();

        int rowmap[8];
        {
            wm::fragment<wm::accumulator, 16, 16, 16, float> f;
            wm::load_matrix_sync(f, Ss, 16, wm::mem_row_major);
#pragma unroll
            for (int i = 0; i < 8; ++i) rowmap[i] = (int) f.x[i];
        }
        wm::fragment<wm::accumulator, 16, 16, 16, float> o[4];
#pragma unroll
        for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.f);
        float m = -1e30f, l = 0.f;

        const int lane8 = tid & 7;
        const int half_id = lane8 >> 2;
        const int c8_base = lane8 * 8;
        const int32_t * idx_row = idx + (int64_t) t * k_sel;
        float * hist_row = IS_ZH ? nullptr : (cache.s_hist + ((int64_t) t * H + hb + hh) * k_sel);

        for (int tile = tbeg; tile < tend; ++tile) {
            const int r0 = tile * kBnkvTcRows;
            if (tid < kBnkvTcRows) {
                const int jj = r0 + tid;
                s_tile_sel[tid] = (jj < k_sel) ? idx_row[jj] : -1;
            }
            __syncthreads();

            const int c = s_tile_sel[fr];
            uint4 * d4 = (uint4 *) (Ks + fr * kTcLd + fv);
            if (c >= 0) {
                if constexpr (IS_ZH) {
                    const int64_t row_half = (int64_t) c * 2 + half_id;
                    const int c8_half = (lane8 & 3) * 8;
                    const half sc_h = ckc_sc[row_half];
#pragma unroll
                    for (int i = 0; i < 8; ++i) d4[i] = bnkv_e8_deq8_mode<kE8Mode>(ckc_q4, ckc_qh, row_half, 256, c8_half + i, sc_h);
                } else {
                    const uint32_t * qp4 = (const uint32_t *) (ckc_q4 + (int64_t) c * 256) + c8_base;
                    const half2 sc2 = __half2half2(ckc_sc[(int64_t) c * 2 + half_id]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t pk = qp4[i];
                        uint4 u;
                        half2 * h2 = (half2 *) &u;
                        h2[0] = __hmul2(sm_lut[pk & 0xffu], sc2);
                        h2[1] = __hmul2(sm_lut[(pk >> 8) & 0xffu], sc2);
                        h2[2] = __hmul2(sm_lut[(pk >> 16) & 0xffu], sc2);
                        h2[3] = __hmul2(sm_lut[(pk >> 24) & 0xffu], sc2);
                        d4[i] = u;
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) d4[i] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            {
                wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
                wm::fill_fragment(acc, 0.f);
#pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                    wm::load_matrix_sync(a, Qs + sk + kk, kTcLd);
                    wm::load_matrix_sync(b, Ks + sr * 16 * kTcLd + sk + kk, kTcLd);
                    wm::mma_sync(acc, a, b, acc);
                }
                wm::store_matrix_sync(Ss + warp * 256, acc, 16, wm::mem_row_major);
            }
            __syncthreads();

            {
                const float qf = s_qf[hh];
                float sv[2];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int rr = lr + 16 * k, jj = r0 + rr;
                    const bool ok = jj < k_sel && s_tile_sel[rr] >= 0;
                    const float * ps = Ss + (rr >> 4) * 256 + hh * 16 + (rr & 15);
                    sv[k] = ok ? (ps[0] + ps[2 * 256] + ps[4 * 256] + ps[6 * 256]) * qf : -1e30f;
                    if constexpr (!IS_ZH) {
                        if (jj < k_sel) hist_row[jj] = sv[k];
                    }
                }
                float mt = fmaxf(sv[0], sv[1]);
#pragma unroll
                for (int off = 8; off; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
                const float mn = fmaxf(m, mt);
                const float corr = (m > -1e29f && mn > -1e29f) ? __expf(m - mn) : 0.f;
                float psum = 0.f;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int rr = lr + 16 * k, jj = r0 + rr;
                    const bool ok = jj < k_sel && s_tile_sel[rr] >= 0;
                    const float pv = (ok && mn > -1e29f) ? __expf(sv[k] - mn) : 0.f;
                    psum += pv;
                    Ps[hh * kTcLdP + rr] = __float2half_rn(pv * kTcPScale);
                }
#pragma unroll
                for (int off = 8; off; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
                l = l * corr + psum;
                m = mn;
                if (lr == 0) s_corr[hh] = corr;
            }
            __syncthreads();

#pragma unroll
            for (int f = 0; f < 4; ++f)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[f].x[i] *= s_corr[rowmap[i]];
#pragma unroll
            for (int rt = 0; rt < kBnkvTcRows; rt += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                wm::load_matrix_sync(a, Ps + rt, kTcLdP);
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
                    wm::load_matrix_sync(b, Ks + rt * kTcLd + oc + f * 16, kTcLd);
                    wm::mma_sync(o[f], a, b, o[f]);
                }
            }
            __syncthreads();
        }

        if (lr == 0) {
            const int64_t slot = ((int64_t) split * T + t) * H + hb + hh;
            cache.part_ml[slot * 2] = m;
            cache.part_ml[slot * 2 + 1] = l;
        }
#pragma unroll
        for (int f = 0; f < 4; ++f) wm::store_matrix_sync(Os + oc + f * 16, o[f], D, wm::mem_row_major);
        __syncthreads();
        float * po_base = cache.part_o + (((int64_t) split * T + t) * H + hb) * D;
        for (int i = tid; i < kBnkvTcHeads * (D / 4); i += kBnkvTcThreads) {
            const int h_loc = i / (D / 4), c4 = (i % (D / 4)) * 4;
            *(float4 *) (po_base + h_loc * D + c4) = *(const float4 *) (Os + h_loc * D + c4);
        }
        return;
    }

    // ---- split == 0: Exact FP16 local sliding window (Pass 0)
    const int p_first = max(p_lo, pos - W + 1);
    const int n_win = max(0, pos - p_first + 1);
    Ss[tid] = (float) (tid >> 4);
    for (int h_loc = warp; h_loc < kBnkvTcHeads; h_loc += 8) {
        const float * qr = q + ((int64_t) t * H + hb + h_loc) * D;
        float a = 0.f;
        for (int c = lane; c < D; c += 32) a = fmaxf(a, fabsf(qr[c]));
        a = warp_max(a);
        const int e = a > 0.f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = ldexpf(1.f, 12 - e);
        for (int c = lane; c < D; c += 32) Qs[h_loc * kTcLd + c] = __float2half_rn(qr[c] * up);
        if (lane == 0) s_qf[h_loc] = scale / up;
    }
    __syncthreads();

    int rowmap[8];
    {
        wm::fragment<wm::accumulator, 16, 16, 16, float> f;
        wm::load_matrix_sync(f, Ss, 16, wm::mem_row_major);
#pragma unroll
        for (int i = 0; i < 8; ++i) rowmap[i] = (int) f.x[i];
    }
    wm::fragment<wm::accumulator, 16, 16, 16, float> o[4];
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.f);
    float m = -1e30f, l = 0.f;

    for (int r0 = 0; r0 < n_win; r0 += kBnkvTcRows) {
        const int j = r0 + fr;
        uint4 * d4 = (uint4 *) (Ks + fr * kTcLd + fv);
        if (j < n_win) {
            const int p = p_first + j;
            const half * src = ring + (int64_t) (origin >= 0 ? p - origin : p % kDsRing) * D + fv;
            const uint4 * s4 = (const uint4 *) src;
#pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = s4[i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.f);
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                wm::load_matrix_sync(a, Qs + sk + kk, kTcLd);
                wm::load_matrix_sync(b, Ks + sr * 16 * kTcLd + sk + kk, kTcLd);
                wm::mma_sync(acc, a, b, acc);
            }
            wm::store_matrix_sync(Ss + warp * 256, acc, 16, wm::mem_row_major);
        }
        __syncthreads();

        {
            const float qf = s_qf[hh];
            float sv[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int rr = lr + 16 * k, jj = r0 + rr;
                const float * ps = Ss + (rr >> 4) * 256 + hh * 16 + (rr & 15);
                sv[k] = (jj < n_win) ? (ps[0] + ps[2 * 256] + ps[4 * 256] + ps[6 * 256]) * qf : -1e30f;
            }
            float mt = fmaxf(sv[0], sv[1]);
#pragma unroll
            for (int off = 8; off; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float mn = fmaxf(m, mt);
            const float corr = (m > -1e29f && mn > -1e29f) ? __expf(m - mn) : 0.f;
            float psum = 0.f;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float pv = (r0 + lr + 16 * k < n_win) ? __expf(sv[k] - mn) : 0.f;
                psum += pv;
                Ps[hh * kTcLdP + lr + 16 * k] = __float2half_rn(pv * kTcPScale);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
            l = l * corr + psum;
            m = mn;
            if (lr == 0) s_corr[hh] = corr;
        }
        __syncthreads();

#pragma unroll
        for (int f = 0; f < 4; ++f)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[f].x[i] *= s_corr[rowmap[i]];
#pragma unroll
        for (int rt = 0; rt < kBnkvTcRows; rt += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
            wm::load_matrix_sync(a, Ps + rt, kTcLdP);
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
                wm::load_matrix_sync(b, Ks + rt * kTcLd + oc + f * 16, kTcLd);
                wm::mma_sync(o[f], a, b, o[f]);
            }
        }
        __syncthreads();
    }

    if (lr == 0) {
        const int64_t slot = ((int64_t) 0 * T + t) * H + hb + hh;
        cache.part_ml[slot * 2] = m;
        cache.part_ml[slot * 2 + 1] = l;
    }
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::store_matrix_sync(Os + oc + f * 16, o[f], D, wm::mem_row_major);
    __syncthreads();
    float * po_base = cache.part_o + ((int64_t) t * H + hb) * D;
    for (int i = tid; i < kBnkvTcHeads * (D / 4); i += kBnkvTcThreads) {
        const int h_loc = i / (D / 4), c4 = (i % (D / 4)) * 4;
        *(float4 *) (po_base + h_loc * D + c4) = *(const float4 *) (Os + h_loc * D + c4);
    }
}

// Kernel 2 (ds_bnkv_stage2_split_k): grid = dim3(H/16, T, n_rs) -> 80 CTAs at T=5, n_rs=4 (58 KB SMEM!).
//   - Each split rs owns a disjoint slice [k_beg, k_end) of k_sel, scans L2 FP32 s_hist, and runs Stage 2a (coarse sub
//     without Q*K^T!) + Stage 2b (exact FP16 4-way cache) in parallel across ALL 80 SMs!
// Kernel 3 (ds_bnkv_final_combine_k): grid = dim3(H, T) = 320 CTAs, 64 threads (2 warps), 0 dynamic SMEM!
//   - Combines Pass 0, Pass 1, Stage 2a, Stage 2b in registers, applies 1 RHT_inv + de-RoPE, writes out[] + optional
//     ActQ8, and executes fused 4-way VRAM cache writeback epilogue (eliminates ds_bnkv_cache_wb_k & quantize_act!).
__device__ __forceinline__ void ds_quant8_store(const float (&r)[8], int64_t i, ActQ8 q) {
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(r[k]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float dd = amax / 127.f;
    const float id = dd > 0.f ? 1.f / dd : 0.f;
    const int a0 = __float2int_rn(r[0] * id), b0 = __float2int_rn(r[1] * id),
              c0 = __float2int_rn(r[2] * id), e0 = __float2int_rn(r[3] * id);
    const int a1 = __float2int_rn(r[4] * id), b1 = __float2int_rn(r[5] * id),
              c1 = __float2int_rn(r[6] * id), e1 = __float2int_rn(r[7] * id);
    *(char4 *) (q.q + i) = make_char4((signed char) a0, (signed char) b0, (signed char) c0, (signed char) e0);
    *(char4 *) (q.q + i + 4) = make_char4((signed char) a1, (signed char) b1, (signed char) c1, (signed char) e1);
    const int lane = threadIdx.x & 31;
    if ((lane & 3) == 0) q.d[i / 32] = dd;
    if (q.s) {
        int sm = a0 + b0 + c0 + e0 + a1 + b1 + c1 + e1;
        sm += __shfl_xor_sync(0xffffffffu, sm, 1);
        if ((lane & 1) == 0) q.s[i / 16] = (int16_t) sm;
    }
    if (q.h) {
        *(half2 *) (q.h + i) = __floats2half2_rn(fminf(fmaxf(r[0], -65504.f), 65504.f), fminf(fmaxf(r[1], -65504.f), 65504.f));
        *(half2 *) (q.h + i + 2) = __floats2half2_rn(fminf(fmaxf(r[2], -65504.f), 65504.f), fminf(fmaxf(r[3], -65504.f), 65504.f));
        *(half2 *) (q.h + i + 4) = __floats2half2_rn(fminf(fmaxf(r[4], -65504.f), 65504.f), fminf(fmaxf(r[5], -65504.f), 65504.f));
        *(half2 *) (q.h + i + 6) = __floats2half2_rn(fminf(fmaxf(r[6], -65504.f), 65504.f), fminf(fmaxf(r[7], -65504.f), 65504.f));
    }
}

// Direct-to-Cache Single-Fetch Miss Elimination for DeepSeek Split-KV MLA:
//   1. ds_bnkv_mark_misses_k (grid = dim3(H/16, T)): scans L2 FP32 s_hist, pins cache hits (cache.stamp[slot] = stamp),
//      and deduplicates misses across ALL 64 heads x T rows via miss_bits into miss_tok/miss_cnt!
//   2. ds_bnkv_fetch_misses_k (grid = 80, 256 threads): reads each UNIQUE missed row ONCE over PCIe across all 80 SMs
//      directly into an unpinned 4-way cache slot! Eliminates 20x PCIe read amplification in Stage 2b AND eliminates
//      post-pass cache writeback completely!
__global__ void __launch_bounds__(256)
ds_bnkv_mark_misses_k(const int32_t * __restrict__ idx, int k_sel, const float * __restrict__ sinks,
                      int T, int H, float tau, int n_splits, DsBnkvCache cache) {
    if (!cache.data || !cache.tag || !cache.stamp || !cache.miss_cnt || !cache.miss_tok || !cache.step_ctr) return;
    __shared__ float s_thr[kBnkvTcHeads];
    const int hb = blockIdx.x * kBnkvTcHeads;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;

    if (tid < kBnkvTcHeads) {
        const int h_loc = tid;
        float M = -1e30f;
        for (int s = 0; s < n_splits; ++s) {
            const int64_t sl = ((int64_t) s * T + t) * H + hb + h_loc;
            if (cache.part_ml[sl * 2 + 1] > 0.f) M = fmaxf(M, cache.part_ml[sl * 2]);
        }
        float L = __expf(sinks[hb + h_loc] - M);
        for (int s = 0; s < n_splits; ++s) {
            const int64_t sl = ((int64_t) s * T + t) * H + hb + h_loc;
            const float ls = cache.part_ml[sl * 2 + 1];
            if (ls > 0.f) L += ls * __expf(cache.part_ml[sl * 2] - M);
        }
        s_thr[h_loc] = M + logf(fmaxf(tau * L, 1e-30f));
    }
    __syncthreads();

    const uint32_t stamp = *cache.step_ctr;
    const int32_t * idx_row = idx + (int64_t) t * k_sel;
    const float * hist_base = cache.s_hist + ((int64_t) t * H + hb) * k_sel;
    for (int k = tid; k < k_sel; k += 256) {
        const int c = idx_row[k];
        if (c < 0) continue;
        bool hit = false;
#pragma unroll
        for (int h_loc = 0; h_loc < kBnkvTcHeads; ++h_loc) {
            if (hist_base[(int64_t) h_loc * k_sel + k] > s_thr[h_loc]) { hit = true; break; }
        }
        if (!hit) continue;
        const int s0 = ds_bnkv_set_base(c);
        const int4 tags = *(const int4 *) &cache.tag[s0];
        int slot = -1;
        if (tags.x == c) slot = s0;
        else if (tags.y == c) slot = s0 + 1;
        else if (tags.z == c) slot = s0 + 2;
        else if (tags.w == c) slot = s0 + 3;
        if (slot >= 0) {
            cache.stamp[slot] = stamp;
        } else {
            bool push = true;
            if (cache.miss_bits) {
                const uint32_t bit = 1u << (c & 31);
                const uint32_t prev = atomicOr(&cache.miss_bits[(c >> 5) & (kDsBnkvMissBitWords - 1)], bit);
                push = (prev & bit) == 0u;
            }
            if (push) {
                const int dst = atomicAdd(cache.miss_cnt, 1);
                if (dst < kDsBnkvMissCap) cache.miss_tok[dst] = c;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
ds_bnkv_fetch_misses_k(const half * __restrict__ host_ckc, DsBnkvCache cache) {
    if (!host_ckc || !cache.data || !cache.tag || !cache.stamp || !cache.miss_cnt || !cache.miss_tok || !cache.step_ctr) return;
    const int n_miss = min(*cache.miss_cnt, kDsBnkvMissCap);
    if (n_miss <= 0) return;
    const uint32_t stamp = *cache.step_ctr;
    const int warp_id = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int n_warps = gridDim.x * 8;
    const int lane = threadIdx.x & 31;
    constexpr int D = 512;

    for (int i = warp_id; i < n_miss; i += n_warps) {
        const int c = cache.miss_tok[i];
        if (c < 0) continue;
        const int s0 = ds_bnkv_set_base(c);
        int way = -1;
        if (lane == 0) {
            const int4 tags = *(const int4 *) &cache.tag[s0];
            if (tags.x != c && tags.y != c && tags.z != c && tags.w != c) {
                const int32_t t_arr[4] = {tags.x, tags.y, tags.z, tags.w};
                const int bw = (int) ((stamp ^ (uint32_t) c) & 3u);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int cand = (bw + k) & 3;
                    if (t_arr[cand] < 0 && atomicExch(&cache.stamp[s0 + cand], stamp) != stamp) {
                        way = cand;
                        break;
                    }
                }
                if (way < 0) {
                    const uint4 st4 = *(const uint4 *) &cache.stamp[s0];
                    const uint32_t st_arr[4] = {st4.x, st4.y, st4.z, st4.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int cand = (bw + k) & 3;
                        if (st_arr[cand] != stamp && atomicExch(&cache.stamp[s0 + cand], stamp) != stamp) {
                            way = cand;
                            break;
                        }
                    }
                }
            }
        }
        way = __shfl_sync(0xffffffffu, way, 0);
        if (way < 0) continue;
        const int slot = s0 + way;
        const uint4 * src = (const uint4 *) (host_ckc + (int64_t) c * D);
        uint4 * dst = (uint4 *) (cache.data + (int64_t) slot * D);
        dst[lane * 2] = src[lane * 2];
        dst[lane * 2 + 1] = src[lane * 2 + 1];
        __syncwarp();
        if (lane == 0) cache.tag[slot] = c;
    }
}

__global__ void __launch_bounds__(kBnkvTcThreads, 1)
ds_bnkv_stage2_split_k(const float * __restrict__ q, const uint8_t * __restrict__ ckc_q4,
                       const half * __restrict__ ckc_sc, const half * __restrict__ host_ckc,
                       const int32_t * __restrict__ idx, int k_sel, const float * __restrict__ sinks,
                       int T, int H, float scale, float tau, int n_splits, int n_rs, DsBnkvCache cache) {
    namespace wm = nvcuda::wmma;
    constexpr int D = 512;
    extern __shared__ __align__(32) unsigned char tc_smem[];
    half * Qs = (half *) tc_smem;
    half * Ks = (half *) (tc_smem + kBnkvTcQ);
    float * Ss = (float *) (tc_smem + kBnkvTcQ + kBnkvTcK);
    half * Ps = (half *) (tc_smem + kBnkvTcQ + kBnkvTcK + kBnkvTcS);
    float * Os = (float *) tc_smem;

    __shared__ half2 sm_lut[256];
    __shared__ int32_t s_sel[kBnkvTcMaxSel];
    __shared__ int16_t s_ref[kBnkvTcMaxSel];
    __shared__ int s_nref;
    __shared__ float s_m[kBnkvTcHeads], s_thr[kBnkvTcHeads];
    __shared__ float s_qf[kBnkvTcHeads], s_corr[kBnkvTcHeads];

    const int hb = blockIdx.x * kBnkvTcHeads;
    const int t = blockIdx.y;
    const int rs = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int slot_sub = n_splits + rs;
    const int slot_add = n_splits + n_rs + rs;

    const int k_per = (k_sel + n_rs - 1) / n_rs;
    const int k_beg = rs * k_per;
    const int k_end = min(k_sel, k_beg + k_per);
    const int k_len = max(0, k_end - k_beg);

    if (tid < kBnkvTcHeads) {
        const int h_loc = tid;
        float M = -1e30f;
        for (int s = 0; s < n_splits; ++s) {
            const int64_t sl = ((int64_t) s * T + t) * H + hb + h_loc;
            if (cache.part_ml[sl * 2 + 1] > 0.f) M = fmaxf(M, cache.part_ml[sl * 2]);
        }
        float L = __expf(sinks[hb + h_loc] - M);
        for (int s = 0; s < n_splits; ++s) {
            const int64_t sl = ((int64_t) s * T + t) * H + hb + h_loc;
            const float ls = cache.part_ml[sl * 2 + 1];
            if (ls > 0.f) L += ls * __expf(cache.part_ml[sl * 2] - M);
        }
        s_m[h_loc] = M;
        s_thr[h_loc] = M + logf(fmaxf(tau * L, 1e-30f));
    }
    if (tid == 0) s_nref = 0;
    if (idx && k_len > 0) {
        for (int j = tid; j < k_len; j += kBnkvTcThreads) s_sel[j] = idx[(int64_t) t * k_sel + k_beg + j];
    }
    __syncthreads();

    const float * hist_base = cache.s_hist + ((int64_t) t * H + hb) * k_sel;
    if (idx && host_ckc && k_len > 0) {
        for (int j = tid; j < k_len; j += kBnkvTcThreads) {
            if (s_sel[j] < 0) continue;
            const int k = k_beg + j;
            bool hit = false;
#pragma unroll
            for (int h_loc = 0; h_loc < kBnkvTcHeads; ++h_loc) {
                if (hist_base[(int64_t) h_loc * k_sel + k] > s_thr[h_loc]) { hit = true; break; }
            }
            if (hit) {
                const int dst = atomicAdd(&s_nref, 1);
                s_ref[dst] = (int16_t) k;
            }
        }
    }
    __syncthreads();

    const int n_ref = s_nref;
    if (n_ref == 0) {
        if (tid < kBnkvTcHeads) {
            const int64_t sl_s = ((int64_t) slot_sub * T + t) * H + hb + tid;
            const int64_t sl_a = ((int64_t) slot_add * T + t) * H + hb + tid;
            cache.part_ml[sl_s * 2] = -1e30f;
            cache.part_ml[sl_s * 2 + 1] = 0.f;
            cache.part_ml[sl_a * 2] = -1e30f;
            cache.part_ml[sl_a * 2 + 1] = 0.f;
        }
        return;
    }

    sm_lut[tid] = __floats2half2_rn(kBnkvLm4Levels[tid & 0xfu], kBnkvLm4Levels[(tid >> 4) & 0xfu]);
    Ss[tid] = (float) (tid >> 4);
    __syncthreads();
    int rowmap[8];
    {
        wm::fragment<wm::accumulator, 16, 16, 16, float> f;
        wm::load_matrix_sync(f, Ss, 16, wm::mem_row_major);
#pragma unroll
        for (int i = 0; i < 8; ++i) rowmap[i] = (int) f.x[i];
    }

    const int sr = warp & 1, sk = (warp >> 1) * 128;
    const int oc = warp * 64;
    const int hh = tid >> 4, lr = tid & 15;
    const int fr = tid >> 3, fv = (tid & 7) * 64;

    // ---- Stage 2a: Coarse WHT-4b contribution O_sub_rot for this split's refined tokens (NO Q*K^T WMMA!)
    wm::fragment<wm::accumulator, 16, 16, 16, float> o[4];
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.f);
    {
        const int lane8 = tid & 7;
        const int half_id = lane8 >> 2;
        const int c8_base = lane8 * 8;
        float lsub_acc = 0.f;
        const float M_h = s_m[hh], thr_h = s_thr[hh];
        const float * hrow_s = hist_base + (int64_t) hh * k_sel;
        for (int u0 = 0; u0 < n_ref; u0 += kBnkvTcRows) {
            const int u = u0 + fr;
            const int c = (u < n_ref) ? s_sel[s_ref[u] - k_beg] : -1;
            uint4 * d4 = (uint4 *) (Ks + fr * kTcLd + fv);
            if (c >= 0) {
                const uint32_t * qp4 = (const uint32_t *) (ckc_q4 + (int64_t) c * 256) + c8_base;
                const half2 sc2 = __half2half2(ckc_sc[(int64_t) c * 2 + half_id]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t pk = qp4[i];
                    uint4 u4;
                    half2 * h2 = (half2 *) &u4;
                    h2[0] = __hmul2(sm_lut[pk & 0xffu], sc2);
                    h2[1] = __hmul2(sm_lut[(pk >> 8) & 0xffu], sc2);
                    h2[2] = __hmul2(sm_lut[(pk >> 16) & 0xffu], sc2);
                    h2[3] = __hmul2(sm_lut[(pk >> 24) & 0xffu], sc2);
                    d4[i] = u4;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) d4[i] = make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int uu = u0 + lr + 16 * k;
                float pc = 0.f;
                if (uu < n_ref) {
                    const float sc_v = hrow_s[s_ref[uu]];
                    if (sc_v > thr_h) pc = __expf(sc_v - M_h);
                }
                lsub_acc += pc;
                Ps[hh * kTcLdP + lr + 16 * k] = __float2half_rn(pc * kTcPScale);
            }
            __syncthreads();

#pragma unroll
            for (int rt = 0; rt < kBnkvTcRows; rt += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                wm::load_matrix_sync(a, Ps + rt, kTcLdP);
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
                    wm::load_matrix_sync(b, Ks + rt * kTcLd + oc + f * 16, kTcLd);
                    wm::mma_sync(o[f], a, b, o[f]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int off = 8; off; off >>= 1) lsub_acc += __shfl_xor_sync(0xffffffffu, lsub_acc, off);
        if (lr == 0) {
            const int64_t sl_s = ((int64_t) slot_sub * T + t) * H + hb + hh;
            cache.part_ml[sl_s * 2] = M_h;
            cache.part_ml[sl_s * 2 + 1] = lsub_acc;
        }
    }
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::store_matrix_sync(Os + oc + f * 16, o[f], D, wm::mem_row_major);
    __syncthreads();
    {
        float * po_sub = cache.part_o + (((int64_t) slot_sub * T + t) * H + hb) * D;
        for (int i = tid; i < kBnkvTcHeads * (D / 4); i += kBnkvTcThreads) {
            const int h_loc = i / (D / 4), c4 = (i % (D / 4)) * 4;
            *(float4 *) (po_sub + h_loc * D + c4) = *(const float4 *) (Os + h_loc * D + c4);
        }
    }
    __syncthreads();

    // ---- Stage 2b: Exact FP16 O_add for this split's refined tokens (4-way VRAM cache -> host_ckc on miss!)
    for (int h_loc = warp; h_loc < kBnkvTcHeads; h_loc += 8) {
        const float * qr = q + ((int64_t) t * H + hb + h_loc) * D;
        float a = 0.f;
        for (int c = lane; c < D; c += 32) a = fmaxf(a, fabsf(qr[c]));
        a = warp_max(a);
        const int e = a > 0.f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = ldexpf(1.f, 12 - e);
        for (int c = lane; c < D; c += 32) Qs[h_loc * kTcLd + c] = __float2half_rn(qr[c] * up);
        if (lane == 0) s_qf[h_loc] = scale / up;
    }
    __syncthreads();

#pragma unroll
    for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.f);
    float m_add = -1e30f, l_add = 0.f;
    const float thr_h = s_thr[hh];
    const float * hrow_s = hist_base + (int64_t) hh * k_sel;

    for (int u0 = 0; u0 < n_ref; u0 += kBnkvTcRows) {
        const int u = u0 + fr;
        uint4 * d4 = (uint4 *) (Ks + fr * kTcLd + fv);
        if (u < n_ref) {
            const int c = s_sel[s_ref[u] - k_beg];
            const half * hrow = ds_bnkv_cache_probe(cache, c);
            if (!hrow) hrow = host_ckc + (int64_t) c * D;
            const uint4 * s4 = (const uint4 *) (hrow + fv);
#pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = s4[i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.f);
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                wm::load_matrix_sync(a, Qs + sk + kk, kTcLd);
                wm::load_matrix_sync(b, Ks + sr * 16 * kTcLd + sk + kk, kTcLd);
                wm::mma_sync(acc, a, b, acc);
            }
            wm::store_matrix_sync(Ss + warp * 256, acc, 16, wm::mem_row_major);
        }
        __syncthreads();

        {
            const float qf = s_qf[hh];
            float sv[2];
            bool act_k[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int rr = lr + 16 * k, uu = u0 + rr;
                act_k[k] = (uu < n_ref) && (hrow_s[s_ref[uu]] > thr_h);
                const float * ps = Ss + (rr >> 4) * 256 + hh * 16 + (rr & 15);
                sv[k] = act_k[k] ? (ps[0] + ps[2 * 256] + ps[4 * 256] + ps[6 * 256]) * qf : -1e30f;
            }
            float mt = fmaxf(sv[0], sv[1]);
#pragma unroll
            for (int off = 8; off; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float mn = fmaxf(m_add, mt);
            const float corr = (m_add > -1e29f && mn > -1e29f) ? __expf(m_add - mn) : 0.f;
            float psum = 0.f;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float pv = (act_k[k] && mn > -1e29f) ? __expf(sv[k] - mn) : 0.f;
                psum += pv;
                Ps[hh * kTcLdP + lr + 16 * k] = __float2half_rn(pv * kTcPScale);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
            l_add = l_add * corr + psum;
            m_add = mn;
            if (lr == 0) s_corr[hh] = corr;
        }
        __syncthreads();

#pragma unroll
        for (int f = 0; f < 4; ++f)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[f].x[i] *= s_corr[rowmap[i]];
#pragma unroll
        for (int rt = 0; rt < kBnkvTcRows; rt += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
            wm::load_matrix_sync(a, Ps + rt, kTcLdP);
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
                wm::load_matrix_sync(b, Ks + rt * kTcLd + oc + f * 16, kTcLd);
                wm::mma_sync(o[f], a, b, o[f]);
            }
        }
        __syncthreads();
    }

    if (lr == 0) {
        const int64_t sl_a = ((int64_t) slot_add * T + t) * H + hb + hh;
        cache.part_ml[sl_a * 2] = m_add;
        cache.part_ml[sl_a * 2 + 1] = l_add;
    }
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::store_matrix_sync(Os + oc + f * 16, o[f], D, wm::mem_row_major);
    __syncthreads();
    float * po_add = cache.part_o + (((int64_t) slot_add * T + t) * H + hb) * D;
    for (int i = tid; i < kBnkvTcHeads * (D / 4); i += kBnkvTcThreads) {
        const int h_loc = i / (D / 4), c4 = (i % (D / 4)) * 4;
        *(float4 *) (po_add + h_loc * D + c4) = *(const float4 *) (Os + h_loc * D + c4);
    }
}

template <bool Q_OUT>
__global__ void __launch_bounds__(64)
ds_bnkv_final_combine_k(const half * __restrict__ host_ckc, const float * __restrict__ sinks, float * __restrict__ out,
                        int T, int H, int n_rot, const int * pos0p, const float * inv_freq, int n_splits, int n_rs,
                        DsBnkvCache cache, ActQ8 act, int q_row0) {
    constexpr int D = 512;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos = *pos0p + t;
    const int dim0 = w * 256 + lane * 8;
    const int64_t th = (int64_t) t * H + h;
    const int64_t stride_s = (int64_t) T * H;

    float M_g = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const int64_t sl = (int64_t) s * stride_s + th;
        if (cache.part_ml[sl * 2 + 1] > 0.f) M_g = fmaxf(M_g, cache.part_ml[sl * 2]);
    }
    float L_g = __expf(sinks[h] - M_g);
    float o_rot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o_p0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    {
        const float ls0 = cache.part_ml[th * 2 + 1];
        if (ls0 > 0.f) {
            const float c0 = __expf(cache.part_ml[th * 2] - M_g);
            L_g += ls0 * c0;
            const float4 a0 = *(const float4 *) (cache.part_o + th * D + dim0);
            const float4 a1 = *(const float4 *) (cache.part_o + th * D + dim0 + 4);
            o_p0[0] = a0.x * c0; o_p0[1] = a0.y * c0; o_p0[2] = a0.z * c0; o_p0[3] = a0.w * c0;
            o_p0[4] = a1.x * c0; o_p0[5] = a1.y * c0; o_p0[6] = a1.z * c0; o_p0[7] = a1.w * c0;
        }
    }
    for (int s = 1; s < n_splits; ++s) {
        const int64_t sl = (int64_t) s * stride_s + th;
        const float ls = cache.part_ml[sl * 2 + 1];
        if (ls <= 0.f) continue;
        const float cs = __expf(cache.part_ml[sl * 2] - M_g);
        L_g += ls * cs;
        const float4 a0 = *(const float4 *) (cache.part_o + sl * D + dim0);
        const float4 a1 = *(const float4 *) (cache.part_o + sl * D + dim0 + 4);
        o_rot[0] += a0.x * cs; o_rot[1] += a0.y * cs; o_rot[2] += a0.z * cs; o_rot[3] += a0.w * cs;
        o_rot[4] += a1.x * cs; o_rot[5] += a1.y * cs; o_rot[6] += a1.z * cs; o_rot[7] += a1.w * cs;
    }

    float L_sub = 0.f;
    for (int rs = 0; rs < n_rs; ++rs) {
        const int64_t sl = (int64_t) (n_splits + rs) * stride_s + th;
        const float ls = cache.part_ml[sl * 2 + 1];
        if (ls <= 0.f) continue;
        L_sub += ls;
        const float4 a0 = *(const float4 *) (cache.part_o + sl * D + dim0);
        const float4 a1 = *(const float4 *) (cache.part_o + sl * D + dim0 + 4);
        o_rot[0] -= a0.x; o_rot[1] -= a0.y; o_rot[2] -= a0.z; o_rot[3] -= a0.w;
        o_rot[4] -= a1.x; o_rot[5] -= a1.y; o_rot[6] -= a1.z; o_rot[7] -= a1.w;
    }

    bnkv_rht_inv<8>(o_rot);
#pragma unroll
    for (int i = 0; i < 8; ++i) o_p0[i] += o_rot[i];

    float M_fin = M_g;
    for (int rs = 0; rs < n_rs; ++rs) {
        const int64_t sl = (int64_t) (n_splits + n_rs + rs) * stride_s + th;
        if (cache.part_ml[sl * 2 + 1] > 0.f) M_fin = fmaxf(M_fin, cache.part_ml[sl * 2]);
    }
    const float cg = (M_g > -1e29f) ? __expf(M_g - M_fin) : 0.f;
    float L_fin = fmaxf(L_g - L_sub, 0.f) * cg;
#pragma unroll
    for (int i = 0; i < 8; ++i) o_p0[i] *= cg;

    for (int rs = 0; rs < n_rs; ++rs) {
        const int64_t sl = (int64_t) (n_splits + n_rs + rs) * stride_s + th;
        const float la = cache.part_ml[sl * 2 + 1];
        if (la <= 0.f) continue;
        const float ca = __expf(cache.part_ml[sl * 2] - M_fin);
        L_fin += la * ca;
        const float4 a0 = *(const float4 *) (cache.part_o + sl * D + dim0);
        const float4 a1 = *(const float4 *) (cache.part_o + sl * D + dim0 + 4);
        o_p0[0] += a0.x * ca; o_p0[1] += a0.y * ca; o_p0[2] += a0.z * ca; o_p0[3] += a0.w * ca;
        o_p0[4] += a1.x * ca; o_p0[5] += a1.y * ca; o_p0[6] += a1.z * ca; o_p0[7] += a1.w * ca;
    }

    const float inv = 1.f / (kTcPScale * fmaxf(L_fin, 1e-30f));
#pragma unroll
    for (int i = 0; i < 8; ++i) o_p0[i] *= inv;

    const int r0d = D - n_rot;
    if (dim0 + 7 >= r0d) {
#pragma unroll
        for (int d = 0; d < 8; d += 2) {
            const int dim = dim0 + d;
            if (dim >= r0d) {
                float sn, cs;
                rot_sc(pos, inv_freq, (dim - r0d) >> 1, sn, cs);
                const float a = o_p0[d], b = o_p0[d + 1];
                o_p0[d] = a * cs + b * sn;
                o_p0[d + 1] = -a * sn + b * cs;
            }
        }
    }

    float * op = out + th * D + dim0;
    *(float4 *) op = make_float4(o_p0[0], o_p0[1], o_p0[2], o_p0[3]);
    *(float4 *) (op + 4) = make_float4(o_p0[4], o_p0[5], o_p0[6], o_p0[7]);
    if constexpr (Q_OUT) {
        const int64_t base_q = (int64_t) (q_row0 + t) * act.cols_pad + (int64_t) h * D + dim0;
        ds_quant8_store(o_p0, base_q, act);
    }
}

static void attention_bnkv_tc_ready() {
    static bool done[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || done[dev]) return;
    CUDA_CHECK(cudaFuncSetAttribute(attention_bnkv_tc_k<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kBnkvTcSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attention_bnkv_tc_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kBnkvTcSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attention_bnkv_tc_k<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kBnkvTcSmem));
    CUDA_CHECK(cudaFuncSetAttribute(ds_bnkv_split_p01_k<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kBnkvSpSmem));
    CUDA_CHECK(cudaFuncSetAttribute(ds_bnkv_split_p01_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kBnkvSpSmem));
    CUDA_CHECK(cudaFuncSetAttribute(ds_bnkv_split_p01_k<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kBnkvSpSmem));
    CUDA_CHECK(cudaFuncSetAttribute(ds_bnkv_stage2_split_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kBnkvSpSmem));
    done[dev] = true;
}

template <int E8_MODE>
__global__ void __launch_bounds__(64)
ds_bnkv6_dequant_to_f16_k(const uint8_t * __restrict__ ckc_q4, const uint8_t * __restrict__ ckc_qh,
                          const half * __restrict__ ckc_sc, int from_row, int n_rows, half * __restrict__ dst_f16) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int row = from_row + r;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int kQhHalf = (E8_MODE == 64) ? 72 : 56;
    const float sc = __half2float(ckc_sc[(int64_t) row * 2 + warp]);
    float x[8];
    bnkv_e8_load_mode<8, E8_MODE>(ckc_q4 + (int64_t) row * 256 + warp * 128,
                                  ckc_qh + (int64_t) row * (2 * kQhHalf) + warp * kQhHalf, sc, x);
    bnkv_rht_inv<8>(x);
    uint4 out;
    half2 * h2 = (half2 *) &out;
    h2[0] = __floats2half2_rn(x[0], x[1]);
    h2[1] = __floats2half2_rn(x[2], x[3]);
    h2[2] = __floats2half2_rn(x[4], x[5]);
    h2[3] = __floats2half2_rn(x[6], x[7]);
    *(uint4 *) (dst_f16 + (int64_t) r * 512 + warp * 256 + lane * 8) = out;
}

void ds_bnkv6_dequant_to_f16(const uint8_t * ckc_q4, const uint8_t * ckc_qh, const half * ckc_sc, int from_row,
                             int n_rows, half * dst_f16, cudaStream_t s, int zh_mode) {
    if (n_rows <= 0) return;
    if (zh_mode == 2)
        ds_bnkv6_dequant_to_f16_k<45><<<n_rows, 64, 0, s>>>(ckc_q4, ckc_qh, ckc_sc, from_row, n_rows, dst_f16);
    else
        ds_bnkv6_dequant_to_f16_k<64><<<n_rows, 64, 0, s>>>(ckc_q4, ckc_qh, ckc_sc, from_row, n_rows, dst_f16);
}

void ds_attention_bnkv(const float * q, const half * ring, const uint8_t * ckc_q4, const half * ckc_sc,
                       const half * host_ckc, const int32_t * idx, int k_sel, const float * sinks, float * out,
                       int T, int H, int D, int W, int n_rot, const int * pos0, const float * inv_freq, float scale,
                       cudaStream_t s, int origin, DsBnkvCache cache, ActQ8 * q_out, int q_row0,
                       const uint8_t * ckc_qh, int zh_mode, int p_lo) {
    if (D != 512 || H % 8 || k_sel > kTcMax)
        throw std::runtime_error("ds_attention_bnkv: unsupported shape");
    static const bool tc_on = env_int("BNK_DS_BNKV_TC", 1) != 0;
    static const int sp_env = env_int("BNK_DS_BNKV_SPLITS", 0);
    static const int rs_env = env_int("BNK_DS_BNKV_RSPLITS", 0);
    if (zh_mode == 0 && ckc_qh != nullptr) zh_mode = 1;
    const bool is_zh = (zh_mode != 0);
    const bool use_split = tc_on && H % kBnkvTcHeads == 0 && k_sel > 0 && k_sel <= kBnkvTcMaxSel && idx &&
                           T <= kMaxWindow && cache.part_o && cache.part_ml && (is_zh || cache.s_hist);
    if (use_split) {
        attention_bnkv_tc_ready();
        const int h_blks = H / kBnkvTcHeads;
        const int target = std::max(4, 80 / std::max(1, h_blks * T));
        if (is_zh) {
            // Zero-Host E8-DSO: 2-kernel pure-VRAM path (0 Pass 2, 0 host RAM, 0 PCIe traffic!)
            const int n_splits = sp_env > 0 ? std::max(2, std::min(kDsBnkvMaxSplits, sp_env))
                                            : std::max(4, std::min(kDsBnkvMaxSplits, target));
            if (zh_mode == 2)
                ds_bnkv_split_p01_k<2><<<dim3(h_blks, T, n_splits), kBnkvTcThreads, kBnkvSpSmem, s>>>(
                    q, ring, ckc_q4, ckc_qh, ckc_sc, idx, k_sel, T, H, W, pos0, scale, origin, n_splits, cache, p_lo);
            else
                ds_bnkv_split_p01_k<1><<<dim3(h_blks, T, n_splits), kBnkvTcThreads, kBnkvSpSmem, s>>>(
                    q, ring, ckc_q4, ckc_qh, ckc_sc, idx, k_sel, T, H, W, pos0, scale, origin, n_splits, cache, p_lo);
            if (q_out)
                ds_bnkv_final_combine_k<true><<<dim3(H, T), 64, 0, s>>>(
                    nullptr, sinks, out, T, H, n_rot, pos0, inv_freq, n_splits, 0, cache, *q_out, q_row0);
            else
                ds_bnkv_final_combine_k<false><<<dim3(H, T), 64, 0, s>>>(
                    nullptr, sinks, out, T, H, n_rot, pos0, inv_freq, n_splits, 0, cache, ActQ8{}, 0);
            return;
        }
        const int n_rs = rs_env > 0 ? std::max(1, std::min(8, rs_env)) : std::min(8, target);
        const int max_p01 = kDsBnkvMaxSplits - 2 * n_rs;
        const int n_splits = sp_env > 0 ? std::max(2, std::min(max_p01, sp_env))
                                        : std::max(4, std::min(max_p01, target));
        static const bool ds_prof_env = env_int("BNK_DS_BNKV_PROFILE", 0) != 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool ds_prof = ds_prof_env && (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone);
        cudaEvent_t ev[6];
        if (ds_prof) { for (int i = 0; i < 6; ++i) cudaEventCreate(&ev[i]); cudaEventRecord(ev[0], s); }
        ds_bnkv_split_p01_k<0><<<dim3(h_blks, T, n_splits), kBnkvTcThreads, kBnkvSpSmem, s>>>(
            q, ring, ckc_q4, nullptr, ckc_sc, idx, k_sel, T, H, W, pos0, scale, origin, n_splits, cache, p_lo);
        if (ds_prof) cudaEventRecord(ev[1], s);
        if (host_ckc && cache.data && cache.tag && cache.stamp && cache.miss_cnt && cache.miss_tok && cache.step_ctr) {
            ds_bnkv_mark_misses_k<<<dim3(h_blks, T), 256, 0, s>>>(idx, k_sel, sinks, T, H, bnkv_tau(), n_splits, cache);
            if (ds_prof) cudaEventRecord(ev[2], s);
            ds_bnkv_fetch_misses_k<<<80, 256, 0, s>>>(host_ckc, cache);
            if (ds_prof) cudaEventRecord(ev[3], s);
        } else if (ds_prof) {
            cudaEventRecord(ev[2], s);
            cudaEventRecord(ev[3], s);
        }
        ds_bnkv_stage2_split_k<<<dim3(h_blks, T, n_rs), kBnkvTcThreads, kBnkvSpSmem, s>>>(
            q, ckc_q4, ckc_sc, host_ckc, idx, k_sel, sinks, T, H, scale, bnkv_tau(), n_splits, n_rs, cache);
        if (ds_prof) cudaEventRecord(ev[4], s);
        if (q_out)
            ds_bnkv_final_combine_k<true><<<dim3(H, T), 64, 0, s>>>(
                host_ckc, sinks, out, T, H, n_rot, pos0, inv_freq, n_splits, n_rs, cache, *q_out, q_row0);
        else
            ds_bnkv_final_combine_k<false><<<dim3(H, T), 64, 0, s>>>(
                host_ckc, sinks, out, T, H, n_rot, pos0, inv_freq, n_splits, n_rs, cache, ActQ8{}, 0);
        if (ds_prof) {
            cudaEventRecord(ev[5], s);
            cudaEventSynchronize(ev[5]);
            float tm[5];
            for (int i = 0; i < 5; ++i) cudaEventElapsedTime(&tm[i], ev[i], ev[i + 1]);
            int32_t hm = 0;
            if (cache.miss_cnt) cudaMemcpy(&hm, cache.miss_cnt, 4, cudaMemcpyDeviceToHost);
            printf("  [ds_bnkv T=%d us] p01=%.1f mark=%.1f fetch=%.1f s2=%.1f fin=%.1f | tot=%.1f (miss=%d)\n",
                   T, tm[0]*1e3f, tm[1]*1e3f, tm[2]*1e3f, tm[3]*1e3f, tm[4]*1e3f,
                   (tm[0]+tm[1]+tm[2]+tm[3]+tm[4])*1e3f, hm);
            for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
        }
        return;
    }
    if (tc_on && H % kBnkvTcHeads == 0 && k_sel <= kBnkvTcMaxSel) {
        attention_bnkv_tc_ready();
        if (zh_mode == 2)
            attention_bnkv_tc_k<2><<<dim3(H / kBnkvTcHeads, T), kBnkvTcThreads, kBnkvTcSmem, s>>>(
                q, ring, ckc_q4, ckc_qh, ckc_sc, nullptr, idx, k_sel, sinks, out, H, W, n_rot, pos0, inv_freq, scale,
                origin, bnkv_tau(), cache, p_lo);
        else if (zh_mode == 1)
            attention_bnkv_tc_k<1><<<dim3(H / kBnkvTcHeads, T), kBnkvTcThreads, kBnkvTcSmem, s>>>(
                q, ring, ckc_q4, ckc_qh, ckc_sc, nullptr, idx, k_sel, sinks, out, H, W, n_rot, pos0, inv_freq, scale,
                origin, bnkv_tau(), cache, p_lo);
        else
            attention_bnkv_tc_k<0><<<dim3(H / kBnkvTcHeads, T), kBnkvTcThreads, kBnkvTcSmem, s>>>(
                q, ring, ckc_q4, nullptr, ckc_sc, host_ckc, idx, k_sel, sinks, out, H, W, n_rot, pos0, inv_freq, scale,
                origin, bnkv_tau(), cache, p_lo);
    } else {
        if (is_zh) throw std::runtime_error("ds_attention_bnkv: zero-host requires TC path (H % 16 == 0, k_sel <= 512)");
        attention_bnkv_k<<<dim3(T, H), 256, 0, s>>>(q, ring, ckc_q4, ckc_sc, host_ckc, idx, k_sel, sinks, out, H, W, n_rot,
                                                    pos0, inv_freq, scale, origin, bnkv_tau(), cache, p_lo);
    }
    if (!is_zh && idx && host_ckc && cache.data && cache.tag && cache.stamp && cache.miss_cnt && cache.miss_tok && cache.step_ctr) {
        ds_bnkv_cache_wb_k<<<1, 256, 0, s>>>(host_ckc, cache, true);
    }
    if (q_out) {
        ActQ8 aq = act_rows(*q_out, q_row0);
        quantize_act(out, (int64_t) H * D, T, (int64_t) H * D, aq, s);
    }
}

// ------------------------------------------------------------------------------------------ compressor
// grid ceil(T / ratio) (one block per group that may complete in the window), block D = 512
__global__ void __launch_bounds__(512) compress_k(const float * kv, const float * score, const float * st_kv,
                                                  const float * st_sc, const float * w, const half * idx_k,
                                                  const float * idx_k_w, half * ckc, half * ikc, int T, int ratio, int D,
                                                  int ID, int n_rot, const int * pos0p, const float * inv_freq, float eps) {
    __shared__ float sh[32];
    __shared__ float L[512];
    __shared__ float ik[128];
    const int pos0 = *pos0p, d = threadIdx.x, g = blockIdx.x;
    int j;   // the group
    float v;
    if (ratio == 1) {
        if (g >= T) return;
        j = pos0 + g;
        v = kv[(int64_t) g * D + d];
    } else {
        // the g-th position of the window that completes a group (p % ratio == ratio - 1)
        const int first = pos0 + ((ratio - 1 - pos0 % ratio) + ratio) % ratio;
        const int p = first + g * ratio;
        if (p > pos0 + T - 1) return;
        j = p / ratio;
        // softmax-pooled over the group's positions (per dimension); earlier positions may be in the state
        float mx = -FLT_MAX;
        for (int q = p - ratio + 1; q <= p; ++q) {
            const float sc = q < pos0 ? st_sc[(q - (pos0 - ratio + 1)) * D + d] : score[(int64_t) (q - pos0) * D + d];
            mx = fmaxf(mx, sc);
        }
        float num = 0.f, den = 0.f;
        for (int q = p - ratio + 1; q <= p; ++q) {
            const bool st = q < pos0;
            const int sidx = q - (pos0 - ratio + 1);
            const float sc = st ? st_sc[sidx * D + d] : score[(int64_t) (q - pos0) * D + d];
            const float kvv = st ? st_kv[sidx * D + d] : kv[(int64_t) (q - pos0) * D + d];
            const float e = __expf(sc - mx);
            num += e * kvv;
            den += e;
        }
        v = num / den;
    }
    const float ss = block_sum(v * v, sh);
    L[d] = v * rsqrtf(ss / D + eps) * w[d];
    __syncthreads();
    // the index key from the RoPE-free latent
    float ikv = 0.f;
    if (d < ID) {
        const half * row = idx_k + (int64_t) d * D;
        float acc = 0.f;
        for (int i = 0; i < D; i += 2) {
            const float2 f = __half22float2(*(const half2 *) (row + i));
            acc += f.x * L[i] + f.y * L[i + 1];
        }
        ikv = acc;
    }
    const float iss = block_sum(d < ID ? ikv * ikv : 0.f, sh);
    if (d < ID) ik[d] = ikv * rsqrtf(iss / ID + eps) * idx_k_w[d];
    __syncthreads();
    const int gpos = j * ratio;
    {   // the latent, rotated
        float out = L[d];
        const int r0 = D - n_rot;
        if (d >= r0) {
            const int jj = d - r0, i = jj >> 1;
            float sn, cs;
            rot_sc(gpos, inv_freq, i, sn, cs);
            const float a = L[r0 + 2 * i], b = L[r0 + 2 * i + 1];
            out = (jj & 1) ? a * sn + b * cs : a * cs - b * sn;
        }
        ckc[(int64_t) j * D + d] = __float2half(out);
    }
    if (d < ID) {   // the index key, rotated
        float out = ik[d];
        const int r0 = ID - n_rot;
        if (d >= r0) {
            const int jj = d - r0, i = jj >> 1;
            float sn, cs;
            rot_sc(gpos, inv_freq, i, sn, cs);
            const float a = ik[r0 + 2 * i], b = ik[r0 + 2 * i + 1];
            out = (jj & 1) ? a * sn + b * cs : a * cs - b * sn;
        }
        ikc[(int64_t) j * ID + d] = __float2half(out);
    }
}
void ds_compress(const float * kv, const float * score, const float * st_kv, const float * st_sc, const float * w,
                 const half * idx_k, const float * idx_k_w, half * ckc, half * ikc, int T, int ratio, int D, int ID,
                 int n_rot, const int * pos0, const float * inv_freq, float eps, cudaStream_t s) {
    if (D != 512 || ID > 128 || ratio < 1 || ratio > 2) throw std::runtime_error("ds_compress: unsupported shape");
    const int groups = ratio == 1 ? T : (T + ratio - 1) / ratio;
    compress_k<<<groups, D, 0, s>>>(kv, score, st_kv, st_sc, w, idx_k, idx_k_w, ckc, ikc, T, ratio, D, ID, n_rot, pos0,
                                    inv_freq, eps);
}

__global__ void __launch_bounds__(512) compress_bnkv_k(const float * kv, const float * score, const float * st_kv,
                                                       const float * st_sc, const float * w, const half * idx_k,
                                                       const float * idx_k_w, uint8_t * ckc_q4, uint8_t * ckc_qh,
                                                       half * ckc_sc, half * host_ckc, half * ikc, int T, int ratio,
                                                       int D, int ID, int n_rot, const int * pos0p,
                                                       const float * inv_freq, float eps, int32_t * cache_tag,
                                                       int zh_mode) {
    __shared__ float sh[32];
    __shared__ float L[512];
    __shared__ float ik[128];
    const int pos0 = *pos0p, d = threadIdx.x, g = blockIdx.x;
    int j;
    float v;
    if (ratio == 1) {
        if (g >= T) return;
        j = pos0 + g;
        v = kv[(int64_t) g * D + d];
    } else {
        const int first = pos0 + ((ratio - 1 - pos0 % ratio) + ratio) % ratio;
        const int p = first + g * ratio;
        if (p > pos0 + T - 1) return;
        j = p / ratio;
        float mx = -FLT_MAX;
        for (int q = p - ratio + 1; q <= p; ++q) {
            const float sc = q < pos0 ? st_sc[(q - (pos0 - ratio + 1)) * D + d] : score[(int64_t) (q - pos0) * D + d];
            mx = fmaxf(mx, sc);
        }
        float num = 0.f, den = 0.f;
        for (int q = p - ratio + 1; q <= p; ++q) {
            const bool st = q < pos0;
            const int sidx = q - (pos0 - ratio + 1);
            const float sc = st ? st_sc[sidx * D + d] : score[(int64_t) (q - pos0) * D + d];
            const float kvv = st ? st_kv[sidx * D + d] : kv[(int64_t) (q - pos0) * D + d];
            const float e = __expf(sc - mx);
            num += e * kvv;
            den += e;
        }
        v = num / den;
    }
    const float ss = block_sum(v * v, sh);
    L[d] = v * rsqrtf(ss / D + eps) * w[d];
    __syncthreads();
    float ikv = 0.f;
    if (d < ID) {
        const half * row = idx_k + (int64_t) d * D;
        float acc = 0.f;
        for (int i = 0; i < D; i += 2) {
            const float2 f = __half22float2(*(const half2 *) (row + i));
            acc += f.x * L[i] + f.y * L[i + 1];
        }
        ikv = acc;
    }
    const float iss = block_sum(d < ID ? ikv * ikv : 0.f, sh);
    if (d < ID) ik[d] = ikv * rsqrtf(iss / ID + eps) * idx_k_w[d];
    __syncthreads();
    const int gpos = j * ratio;
    float out_lat = L[d];
    {
        const int r0 = D - n_rot;
        if (d >= r0) {
            const int jj = d - r0, i = jj >> 1;
            float sn, cs;
            rot_sc(gpos, inv_freq, i, sn, cs);
            const float a = L[r0 + 2 * i], b = L[r0 + 2 * i + 1];
            out_lat = (jj & 1) ? a * sn + b * cs : a * cs - b * sn;
        }
        if (host_ckc) host_ckc[(int64_t) j * D + d] = __float2half(out_lat);
    }
    if (d < ID) {
        float out = ik[d];
        const int r0 = ID - n_rot;
        if (d >= r0) {
            const int jj = d - r0, i = jj >> 1;
            float sn, cs;
            rot_sc(gpos, inv_freq, i, sn, cs);
            const float a = ik[r0 + 2 * i], b = ik[r0 + 2 * i + 1];
            out = (jj & 1) ? a * sn + b * cs : a * cs - b * sn;
        }
        ikc[(int64_t) j * ID + d] = __float2half(out);
    }
    __syncthreads();
    L[d] = out_lat;
    __syncthreads();
    const int warp = d >> 5, lane = d & 31;
    if (warp < 2) {
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = L[warp * 256 + lane * 8 + i];
        bnkv_rht_fwd<8>(x);
        if (zh_mode == 1)
            bnkv_e8_pack_mode<8, 64>(x, ckc_q4 + (int64_t) j * 256 + warp * 128,
                                     ckc_qh + (int64_t) j * 144 + warp * 72, ckc_sc + (int64_t) j * 2 + warp);
        else if (zh_mode == 2)
            bnkv_e8_pack_mode<8, 45>(x, ckc_q4 + (int64_t) j * 256 + warp * 128,
                                     ckc_qh + (int64_t) j * 112 + warp * 56, ckc_sc + (int64_t) j * 2 + warp);
        else
            bnkv_quant_pack_warp<8>(x, ckc_q4 + (int64_t) j * 256 + warp * 128, ckc_sc + (int64_t) j * 2 + warp);
    }
    if (d == 0 && cache_tag) {
        const int s0 = ds_bnkv_set_base(j);
#pragma unroll
        for (int w = 0; w < kDsBnkvCacheWays; ++w)
            if (cache_tag[s0 + w] == j) cache_tag[s0 + w] = -1;
    }
}

void ds_compress_bnkv(const float * kv, const float * score, const float * st_kv, const float * st_sc, const float * w,
                      const half * idx_k, const float * idx_k_w, uint8_t * ckc_q4, half * ckc_sc, half * host_ckc,
                      half * ikc, int T, int ratio, int D, int ID, int n_rot, const int * pos0, const float * inv_freq,
                      float eps, cudaStream_t s, int32_t * cache_tag, uint8_t * ckc_qh, int zh_mode) {
    if (D != 512 || ID > 128 || ratio < 1 || ratio > 2) throw std::runtime_error("ds_compress_bnkv: unsupported shape");
    if (zh_mode == 0 && ckc_qh != nullptr) zh_mode = 1;
    const int groups = ratio == 1 ? T : (T + ratio - 1) / ratio;
    compress_bnkv_k<<<groups, D, 0, s>>>(kv, score, st_kv, st_sc, w, idx_k, idx_k_w, ckc_q4, ckc_qh, ckc_sc, host_ckc,
                                         ikc, T, ratio, D, ID, n_rot, pos0, inv_freq, eps, cache_tag, zh_mode);
}

__global__ void compress_commit_k(const float * kv, const float * score, float * st_kv, float * st_sc, int c, int ratio,
                                  int D, const int * pos0p) {
    const int rem = (*pos0p + c) % ratio;   // positions of the open group after the commit
    if (rem == 0) return;
    const int d = threadIdx.x;
    // the open group's positions pos0 + c - rem .. pos0 + c - 1: from the window rows (or the old state when a
    // window row precedes the window start: only the first `rem` state rows then)
    for (int i = 0; i < rem; ++i) {
        const int r = c - rem + i;   // window row (negative: it was in the state at index ratio - 1 + r ... only for ratio 2: index 0)
        float kvv, sc;
        if (r >= 0) {
            kvv = kv[(int64_t) r * D + d];
            sc = score ? score[(int64_t) r * D + d] : 0.f;
        } else {
            kvv = st_kv[(r + ratio - 1) * D + d];
            sc = st_sc ? st_sc[(r + ratio - 1) * D + d] : 0.f;
        }
        __syncthreads();
        st_kv[i * D + d] = kvv;
        if (st_sc) st_sc[i * D + d] = sc;
    }
}
void ds_compress_commit(const float * kv, const float * score, float * st_kv, float * st_sc, int c, int ratio, int D,
                        const int * pos0, cudaStream_t s) {
    if (ratio < 2) return;
    compress_commit_k<<<1, D, 0, s>>>(kv, score, st_kv, st_sc, c, ratio, D, pos0);
}

// ------------------------------------------------------------------------------------------ indexer
// grid (ceil(n_max / 4), T), 128 threads: warp = one compressed row; lane holds 4 dims of ID = 128
// CandidateBlock is 0 without a mask, -1 for a runtime size, or a compile-time size.
template <int CandidateBlock, bool Compact = false, bool Int8 = false>
__global__ void __launch_bounds__(128) index_scores_k(const float * __restrict__ iq, const half * __restrict__ ikc,
                                                      const float * __restrict__ iw, float * scores, int IH, int ID,
                                                      int ratio, int n_max, int64_t lds, const int * pos0p, const uint32_t * cand,
                                                      int bs, int64_t ldc, const int * blocks = nullptr,
                                                      const int * counts = nullptr, int capacity = 0,
                                                      const int8_t * keys_i8 = nullptr, const float * scales = nullptr) {
    const int t = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int c = blockIdx.x * 4 + w;
    if constexpr (Compact) {
        const int slot = c / CandidateBlock;
        if (slot >= counts[t]) return;
        c = blocks[(int64_t) t * capacity + slot] * CandidateBlock + c % CandidateBlock;
    }
    if (c >= n_max) return;
    const int n_vis = (*pos0p + t + 1) / ratio;
    if (c >= n_vis) {
        if (lane == 0) scores[(int64_t) t * lds + c] = -INFINITY;
        return;
    }
    if constexpr (CandidateBlock != 0 && !Compact) {
        const int block = c / (CandidateBlock > 0 ? CandidateBlock : bs);
        const bool keep = lane == 0 && (cand[(int64_t) t * ldc + block / 32] & (1u << (block % 32)));
        if (!__shfl_sync(0xffffffff, (int) keep, 0)) return;
    }
    float2 ka, kb;
    if constexpr (Int8) {
        const char4 packed = *(const char4 *) (keys_i8 + (int64_t) c * ID + lane * 4);
        ka = make_float2(packed.x, packed.y);
        kb = make_float2(packed.z, packed.w);
    } else {
        const uint2 kr = *(const uint2 *) (ikc + (int64_t) c * ID + lane * 4);
        const half2 * k2 = (const half2 *) &kr;
        ka = __half22float2(k2[0]);
        kb = __half22float2(k2[1]);
    }
    float acc = 0.f;
    const float * qb = iq + (int64_t) t * IH * ID + lane * 4;
    for (int h = 0; h < IH; ++h) {
        const float4 qv = *(const float4 *) (qb + (int64_t) h * ID);
        float d = qv.x * ka.x + qv.y * ka.y + qv.z * kb.x + qv.w * kb.y;
        d = warp_sum(d);
        acc += fmaxf(d, 0.f) * iw[t * IH + h];
    }
    if (lane == 0) {
        if constexpr (Int8) acc *= scales[c];
        scores[(int64_t) t * lds + c] = acc;
    }
}
// Persistent multi-row indexer scorer for decode/verify windows (T = 1..8, ID = 128, optional candidate mask):
// loads each compressed key ikc[c] ONCE across all TT rows (TTx less HBM traffic), caches iw in shared memory,
// and caps the grid at 320 CTAs to eliminate empty CTA launch overhead at 262K max_ctx. 100% FP32 bit-exact.
template <int TT, int CandidateBlock>
__global__ void __launch_bounds__(128) index_scores_win_k(const float * __restrict__ iq, const half * __restrict__ ikc,
                                                          const float * __restrict__ iw, float * scores, int IH, int ID,
                                                          int ratio, int n_max, int64_t lds, const int * pos0p,
                                                          const uint32_t * __restrict__ cand, int bs, int64_t ldc) {
    __shared__ float sw[TT * 64];
    if (IH <= 64) {
        for (int i = threadIdx.x; i < TT * IH; i += 128) sw[i] = iw[i];
        __syncthreads();
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = *pos0p;
    const int n_vis_max = (pos0 + TT) / ratio;
    const int stride = gridDim.x * 4;
    for (int c = blockIdx.x * 4 + w; c < n_max; c += stride) {
        if (c >= n_vis_max) {
            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < TT; ++t) scores[(int64_t) t * lds + c] = -INFINITY;
            }
            continue;
        }
        unsigned mask = (1u << TT) - 1u;
        if constexpr (CandidateBlock != 0) {
            unsigned m0 = 0u;
            if (lane == 0) {
                const int block = c / (CandidateBlock > 0 ? CandidateBlock : bs);
                const int word = block >> 5;
                const uint32_t bit = 1u << (block & 31);
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const int n_vis = (pos0 + t + 1) / ratio;
                    if (c < n_vis && (cand[(int64_t) t * ldc + word] & bit)) m0 |= (1u << t);
                }
            }
            mask = __shfl_sync(0xffffffffu, m0, 0);
            if (!mask) continue;
        }
        const uint2 kr = *(const uint2 *) (ikc + (int64_t) c * ID + lane * 4);
        const half2 * k2 = (const half2 *) &kr;
        const float2 ka = __half22float2(k2[0]);
        const float2 kb = __half22float2(k2[1]);
        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.f;
        const float * qb_base = iq + lane * 4;
        for (int h = 0; h < IH; ++h) {
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if constexpr (CandidateBlock != 0) {
                    if (!(mask & (1u << t))) continue;
                }
                const float4 qv = __ldg((const float4 *) (qb_base + ((int64_t) t * IH + h) * ID));
                const float d = warp_sum(qv.x * ka.x + qv.y * ka.y + qv.z * kb.x + qv.w * kb.y);
                const float wt = (IH <= 64) ? sw[t * IH + h] : iw[t * IH + h];
                acc[t] += fmaxf(d, 0.f) * wt;
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if constexpr (CandidateBlock != 0) {
                    if (mask & (1u << t)) scores[(int64_t) t * lds + c] = acc[t];
                } else {
                    const int n_vis = (pos0 + t + 1) / ratio;
                    scores[(int64_t) t * lds + c] = (c < n_vis) ? acc[t] : -INFINITY;
                }
            }
        }
    }
}

// Persistent multi-row FP16 WMMA Tensor-Core indexer scorer for decode/verify windows (T = 1..8, IH = 32, ID = 128):
// Stages all TT*32 query rows ONCE in shared memory with exact power-of-2 per-row FP16 scaling (inverse folded into
// iw weights), then streams 16-key tiles of ikc[c] through 16x16x16 WMMA Tensor Cores -> ~10-15x faster than FP32!
constexpr int kIdxTcLd = 136; // 128 + 8 half padding (bank-conflict-free)
template <int TT, int CandidateBlock>
__global__ void __launch_bounds__(128) index_scores_tc_win_k(
    const float * __restrict__ iq, const half * __restrict__ ikc, const float * __restrict__ iw,
    float * __restrict__ scores, int ratio, int n_max, int64_t lds, const int * pos0p,
    const uint32_t * __restrict__ cand, int bs, int64_t ldc) {
    namespace wm = nvcuda::wmma;
    constexpr int IH = 32, ID = 128;
    extern __shared__ __align__(32) unsigned char idx_smem[];
    half * Qs = (half *) idx_smem;                                            // [TT * 32][136]
    half * Ks = Qs + (size_t) TT * IH * kIdxTcLd;                             // [16][136]
    float * Ss = (float *) (Ks + 16 * kIdxTcLd);                              // [4][256]
    __shared__ float sw[TT * IH];
    __shared__ float s_out[TT][2][16];

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    // Stage all TT * 32 query rows ONCE per CTA with exact power-of-2 FP16 scaling; fold 1/up into sw.
    for (int r = w; r < TT * IH; r += 4) {
        const float * qr = iq + (int64_t) r * ID;
        float v[4], a = 0.f;
        const float4 f4 = *(const float4 *) (qr + lane * 4);
        v[0] = f4.x; v[1] = f4.y; v[2] = f4.z; v[3] = f4.w;
        a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        a = warp_max(a);
        const int e = a > 0.f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = ldexpf(1.f, 8 - e);
        half * dst = Qs + (size_t) r * kIdxTcLd + lane * 4;
        dst[0] = __float2half_rn(v[0] * up);
        dst[1] = __float2half_rn(v[1] * up);
        dst[2] = __float2half_rn(v[2] * up);
        dst[3] = __float2half_rn(v[3] * up);
        if (lane == 0) sw[r] = iw[r] / up;
    }
    __syncthreads();

    const int pos0 = *pos0p;
    const int n_vis_max = (pos0 + TT) / ratio;
    const int stride = gridDim.x * 16;
    const int kr_row = tid >> 3, kr_col = (tid & 7) * 16; // 16 rows x 8 threads/row x 16 halves/thread = 16x128

    for (int c0 = blockIdx.x * 16; c0 < n_max; c0 += stride) {
        if (c0 >= n_vis_max) {
            if (tid < 16) {
                const int c = c0 + tid;
                if (c < n_max) {
#pragma unroll
                    for (int t = 0; t < TT; ++t) scores[(int64_t) t * lds + c] = -INFINITY;
                }
            }
            continue;
        }
        unsigned t_mask = (1u << TT) - 1u;
        uint16_t k_mask[TT];
        if constexpr (CandidateBlock != 0) {
            unsigned tm = 0u;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const int n_vis = (pos0 + t + 1) / ratio;
                uint16_t km = 0u;
                if constexpr (CandidateBlock == 8) {
                    const int b0 = c0 >> 3;
                    const uint32_t w0 = (c0 < n_vis) ? cand[(int64_t) t * ldc + (b0 >> 5)] : 0u;
                    const bool ok0 = (c0 < n_vis) && ((w0 & (1u << (b0 & 31))) != 0);
                    const int b1 = b0 + 1;
                    const bool ok1 = (c0 + 8 < n_vis) &&
                        ((((b1 >> 5) == (b0 >> 5) ? w0 : cand[(int64_t) t * ldc + (b1 >> 5)]) & (1u << (b1 & 31))) != 0);
                    if (ok0) km |= 0x00ffu;
                    if (ok1) km |= 0xff00u;
                    if (c0 + 16 > n_vis) {
                        const int keep = max(0, n_vis - c0);
                        km &= (uint16_t) ((1u << keep) - 1u);
                    }
                } else {
                    for (int j = 0; j < 16; ++j) {
                        const int c = c0 + j;
                        if (c < n_vis) {
                            const int b = c / bs;
                            if (cand[(int64_t) t * ldc + (b >> 5)] & (1u << (b & 31))) km |= (uint16_t) (1u << j);
                        }
                    }
                }
                k_mask[t] = km;
                if (km) tm |= (1u << t);
            }
            t_mask = tm;
            if (!t_mask) continue;
        }

        // Load 16 x 128 FP16 keys into Ks[16][136]
        {
            const int c = c0 + kr_row;
            uint4 * d4 = (uint4 *) (Ks + kr_row * kIdxTcLd + kr_col);
            if (c < n_vis_max) {
                const uint4 * s4 = (const uint4 *) (ikc + (int64_t) c * ID + kr_col);
                d4[0] = s4[0];
                d4[1] = s4[1];
            } else {
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // Each of the 4 warps takes (t, ht) tiles across TT * 2 head-tiles (16 heads each)
        float * Sw = Ss + w * 256;
        for (int job = w; job < TT * 2; job += 4) {
            const int t = job >> 1, ht = job & 1;
            if constexpr (CandidateBlock != 0) {
                if (!(t_mask & (1u << t))) continue;
            }
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.f);
            const half * qb = Qs + (size_t) (t * IH + ht * 16) * kIdxTcLd;
#pragma unroll
            for (int kk = 0; kk < ID; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                wm::load_matrix_sync(a, qb + kk, kIdxTcLd);
                wm::load_matrix_sync(b, Ks + kk, kIdxTcLd);
                wm::mma_sync(acc, a, b, acc);
            }
            wm::store_matrix_sync(Sw, acc, 16, wm::mem_row_major);
            __syncwarp();
            // Lanes 0..15 sum h_loc 0..7, lanes 16..31 sum h_loc 8..15 for key j = lane & 15
            const int j = lane & 15, h0 = (lane >> 4) * 8;
            const float * wptr = sw + t * IH + ht * 16 + h0;
            float sum = 0.f;
#pragma unroll
            for (int h = 0; h < 8; ++h) sum += fmaxf(Sw[(h0 + h) * 16 + j], 0.f) * wptr[h];
            sum += __shfl_xor_sync(0xffffffffu, sum, 16);
            if (lane < 16) s_out[t][ht][j] = sum;
        }
        __syncthreads();

        // Store scores for [c0, c0+16)
        if (tid < TT * 16) {
            const int t = tid >> 4, j = tid & 15;
            const int c = c0 + j;
            if (c < n_max) {
                if constexpr (CandidateBlock != 0) {
                    if (k_mask[t] & (1u << j))
                        scores[(int64_t) t * lds + c] = s_out[t][0][j] + s_out[t][1][j];
                } else {
                    const int n_vis = (pos0 + t + 1) / ratio;
                    scores[(int64_t) t * lds + c] = (c < n_vis) ? (s_out[t][0][j] + s_out[t][1][j]) : -INFINITY;
                }
            }
        }
        __syncthreads();
    }
}

template <int TT, int Cand>
static void launch_index_scores_tc_win(const float * iq, const half * ikc, const float * iw, float * scores,
                                       int ratio, int n_max, int64_t lds, const int * pos0,
                                       const uint32_t * cand, int bs, int64_t ldc, cudaStream_t s) {
    constexpr size_t smem = (size_t) TT * 32 * kIdxTcLd * 2 + 16 * kIdxTcLd * 2 + 4 * 256 * 4;
    if constexpr (smem > 48 * 1024) {
        static bool ready[16] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 16 && !ready[dev]) {
            CUDA_CHECK(cudaFuncSetAttribute(index_scores_tc_win_k<TT, Cand>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
            ready[dev] = true;
        }
    }
    const int grid = std::min((n_max + 15) / 16, 320);
    index_scores_tc_win_k<TT, Cand><<<grid, 128, smem, s>>>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, bs, ldc);
}

void ds_index_scores(const float * iq, const half * ikc, const float * iw, float * scores, int T, int IH, int ID,
                     int ratio, int n_max, int64_t lds, const int * pos0, cudaStream_t s, const uint32_t * cand, int bs) {
    if (ID != 128) throw std::runtime_error("ds_index_scores: ID must be 128");
    if (n_max <= 0) return;
    static const bool win_tc = env_int("BNK_DS_INDEX_WIN_TC", env_int("BNK_DS_INDEX_TC", 0)) != 0;
    if (win_tc && IH == 32 && T >= 1 && T <= 8) {
        if (!cand) {
            switch (T) {
                case 1: launch_index_scores_tc_win<1, 0>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, nullptr, 0, 0, s); return;
                case 2: launch_index_scores_tc_win<2, 0>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, nullptr, 0, 0, s); return;
                case 3: launch_index_scores_tc_win<3, 0>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, nullptr, 0, 0, s); return;
                case 4: launch_index_scores_tc_win<4, 0>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, nullptr, 0, 0, s); return;
                case 5: launch_index_scores_tc_win<5, 0>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, nullptr, 0, 0, s); return;
                case 6: launch_index_scores_tc_win<6, 0>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, nullptr, 0, 0, s); return;
                case 7: launch_index_scores_tc_win<7, 0>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, nullptr, 0, 0, s); return;
                default: launch_index_scores_tc_win<8, 0>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, nullptr, 0, 0, s); return;
            }
        }
        if (bs <= 0) throw std::runtime_error("ds_index_scores: missing candidate block size");
        const int64_t ldc = ds_candidate_words((lds + bs - 1) / bs);
        if (bs == 8) {
            switch (T) {
                case 1: launch_index_scores_tc_win<1, 8>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, 8, ldc, s); return;
                case 2: launch_index_scores_tc_win<2, 8>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, 8, ldc, s); return;
                case 3: launch_index_scores_tc_win<3, 8>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, 8, ldc, s); return;
                case 4: launch_index_scores_tc_win<4, 8>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, 8, ldc, s); return;
                case 5: launch_index_scores_tc_win<5, 8>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, 8, ldc, s); return;
                case 6: launch_index_scores_tc_win<6, 8>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, 8, ldc, s); return;
                case 7: launch_index_scores_tc_win<7, 8>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, 8, ldc, s); return;
                default: launch_index_scores_tc_win<8, 8>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, 8, ldc, s); return;
            }
        }
        switch (T) {
            case 1: launch_index_scores_tc_win<1, -1>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, bs, ldc, s); return;
            case 2: launch_index_scores_tc_win<2, -1>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, bs, ldc, s); return;
            case 3: launch_index_scores_tc_win<3, -1>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, bs, ldc, s); return;
            case 4: launch_index_scores_tc_win<4, -1>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, bs, ldc, s); return;
            case 5: launch_index_scores_tc_win<5, -1>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, bs, ldc, s); return;
            case 6: launch_index_scores_tc_win<6, -1>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, bs, ldc, s); return;
            case 7: launch_index_scores_tc_win<7, -1>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, bs, ldc, s); return;
            default: launch_index_scores_tc_win<8, -1>(iq, ikc, iw, scores, ratio, n_max, lds, pos0, cand, bs, ldc, s); return;
        }
    }
    if (T >= 1 && T <= 8 && (!getenv("BNK_DS_INDEX_WIN_OLD") || atoi(getenv("BNK_DS_INDEX_WIN_OLD")) == 0)) {
        const int grid = std::min((n_max + 3) / 4, 320);
        if (!cand) {
            switch (T) {
                case 1: index_scores_win_k<1, 0><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, nullptr, 0, 0); return;
                case 2: index_scores_win_k<2, 0><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, nullptr, 0, 0); return;
                case 3: index_scores_win_k<3, 0><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, nullptr, 0, 0); return;
                case 4: index_scores_win_k<4, 0><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, nullptr, 0, 0); return;
                case 5: index_scores_win_k<5, 0><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, nullptr, 0, 0); return;
                case 6: index_scores_win_k<6, 0><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, nullptr, 0, 0); return;
                case 7: index_scores_win_k<7, 0><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, nullptr, 0, 0); return;
                default: index_scores_win_k<8, 0><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, nullptr, 0, 0); return;
            }
        }
        if (bs <= 0) throw std::runtime_error("ds_index_scores: missing candidate block size");
        const int64_t ldc = ds_candidate_words((lds + bs - 1) / bs);
        if (bs == 8) {
            switch (T) {
                case 1: index_scores_win_k<1, 8><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, 8, ldc); return;
                case 2: index_scores_win_k<2, 8><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, 8, ldc); return;
                case 3: index_scores_win_k<3, 8><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, 8, ldc); return;
                case 4: index_scores_win_k<4, 8><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, 8, ldc); return;
                case 5: index_scores_win_k<5, 8><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, 8, ldc); return;
                case 6: index_scores_win_k<6, 8><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, 8, ldc); return;
                case 7: index_scores_win_k<7, 8><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, 8, ldc); return;
                default: index_scores_win_k<8, 8><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, 8, ldc); return;
            }
        }
        switch (T) {
            case 1: index_scores_win_k<1, -1><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, bs, ldc); return;
            case 2: index_scores_win_k<2, -1><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, bs, ldc); return;
            case 3: index_scores_win_k<3, -1><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, bs, ldc); return;
            case 4: index_scores_win_k<4, -1><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, bs, ldc); return;
            case 5: index_scores_win_k<5, -1><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, bs, ldc); return;
            case 6: index_scores_win_k<6, -1><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, bs, ldc); return;
            case 7: index_scores_win_k<7, -1><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, bs, ldc); return;
            default: index_scores_win_k<8, -1><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, bs, ldc); return;
        }
    }
    const dim3 grid((n_max + 3) / 4, T);
    if (cand) {
        if (bs <= 0) throw std::runtime_error("ds_index_scores: missing candidate block size");
        const int64_t ldc = ds_candidate_words((lds + bs - 1) / bs);
        if (bs == 8)
            index_scores_k<8><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, bs, ldc);
        else
            index_scores_k<-1><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, cand, bs, ldc);
    } else {
        index_scores_k<0><<<grid, 128, 0, s>>>(iq, ikc, iw, scores, IH, ID, ratio, n_max, lds, pos0, nullptr, 0, 0);
    }
}

void ds_index_scores_i8(const float * iq, const int8_t * keys, const float * scales, const float * iw, float * scores,
                        int T, int IH, int ratio, int n_max, int64_t lds, const int * pos0, const uint32_t * cand,
                        cudaStream_t s) {
    if (n_max <= 0) return;
    const dim3 grid((n_max + 3) / 4, T);
    if (cand)
        index_scores_k<8, false, true><<<grid, 128, 0, s>>>(iq, nullptr, iw, scores, IH, 128, ratio, n_max, lds,
            pos0, cand, 8, ds_candidate_words((lds + 7) / 8), nullptr, nullptr, 0, keys, scales);
    else
        index_scores_k<0, false, true><<<grid, 128, 0, s>>>(iq, nullptr, iw, scores, IH, 128, ratio, n_max, lds,
            pos0, nullptr, 0, 0, nullptr, nullptr, 0, keys, scales);
}

__global__ void index_reduce_tile_k(const float * __restrict__ dots, const float * __restrict__ weights,
                                    float * __restrict__ scores, int first, int keys, int64_t stride,
                                    int heads, int ratio, int pos0) {
    __shared__ float s_w[64];
    const int row = blockIdx.y;
    for (int h = threadIdx.x; h < heads; h += blockDim.x) s_w[h] = weights[(int64_t) row * heads + h];
    __syncthreads();
    const int key = blockIdx.x * blockDim.x + threadIdx.x;
    if (key >= keys || first + key >= (pos0 + row + 1) / ratio) return;
    float sum = 0.f;
    const float * dp = dots + (int64_t) row * heads * keys + key;
    for (int h = 0; h < heads; ++h)
        sum += fmaxf(dp[(int64_t) h * keys], 0.f) * s_w[h];
    scores[(int64_t) row * stride + first + key] = sum;
}

// Vectorized float4 reduction: 4 consecutive keys per thread -> 128-bit coalesced HBM2 loads/stores and
// weights cached once in shared memory (cuts index_reduce_tile_k HBM2 instruction overhead by 4x).
__global__ void index_reduce_tile_vec4_k(const float * __restrict__ dots, const float * __restrict__ weights,
                                         float * __restrict__ scores, int first, int keys, int64_t stride,
                                         int heads, int ratio, int pos0) {
    __shared__ float s_w[64];
    const int row = blockIdx.y;
    for (int h = threadIdx.x; h < heads; h += blockDim.x) s_w[h] = weights[(int64_t) row * heads + h];
    __syncthreads();
    const int k4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int key = k4 << 2;
    if (key >= keys) return;
    const int vis = (pos0 + row + 1) / ratio;
    if (first + key >= vis) return;
    const int keys4 = keys >> 2;
    const float4 * dp = (const float4 *) (dots + (int64_t) row * heads * keys) + k4;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int h = 0; h < heads; ++h) {
        const float w = s_w[h];
        const float4 v = __ldg(dp + (int64_t) h * keys4);
        s0 += fmaxf(v.x, 0.f) * w;
        s1 += fmaxf(v.y, 0.f) * w;
        s2 += fmaxf(v.z, 0.f) * w;
        s3 += fmaxf(v.w, 0.f) * w;
    }
    float * sp = scores + (int64_t) row * stride + first + key;
    if (first + key + 3 < vis) {
        *(float4 *) sp = make_float4(s0, s1, s2, s3);
    } else {
        sp[0] = s0;
        if (first + key + 1 < vis) sp[1] = s1;
        if (first + key + 2 < vis) sp[2] = s2;
    }
}

void ds_index_scores_tc(Gemm & gemm, const float * iq, const half * ikc, const float * iw, float * scores,
                        int T, int IH, int ID, int ratio, int pos0, int n_max, int64_t lds, int tile,
                        half * query_half, float * dots, cudaStream_t s) {
    if (n_max <= 0) return;
    f32_to_f16(iq, query_half, (int64_t) T * IH * ID, s);
    for (int first = 0; first < n_max; first += tile) {
        const int count = std::min(tile, n_max - first);
        gemm.raw(ikc + (int64_t) first * ID, count, ID, query_half, ID, T * IH, dots, count, 0.f);
        if (IH <= 64 && (count & 3) == 0 && (first & 3) == 0 && (lds & 3) == 0)
            index_reduce_tile_vec4_k<<<dim3(((count >> 2) + 127) / 128, T), 128, 0, s>>>(dots, iw, scores, first, count, lds, IH, ratio, pos0);
        else
            index_reduce_tile_k<<<dim3((count + 127) / 128, T), 128, 0, s>>>(dots, iw, scores, first, count, lds, IH, ratio, pos0);
    }
}

// Expand only this score tile. Warp order within the list does not affect the dense score destinations.
__global__ void compact_index_blocks_k(const uint32_t * mask, int64_t stride, const int * pos0, int ratio,
                                       int capacity, int * blocks, int * counts) {
    __shared__ int count;
    if (threadIdx.x == 0) count = 0;
    __syncthreads();
    const int t = blockIdx.x, visible = ((*pos0 + t + 1) / ratio + 7) / 8;
    for (int word = threadIdx.x; word < (visible + 31) / 32; word += blockDim.x) {
        uint32_t bits = mask[(int64_t) t * stride + word];
        const int valid = visible - word * 32;
        if (valid < 32) bits &= (1u << valid) - 1;
        if (!bits) continue;
        int slot = atomicAdd(&count, __popc(bits));
        while (bits && slot < capacity) {
            blocks[(int64_t) t * capacity + slot++] = word * 32 + __ffs(bits) - 1;
            bits &= bits - 1;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) counts[t] = min(count, capacity);
}

void ds_index_scores_compact8(const float * iq, const half * ikc, const float * iw, float * scores, int T, int IH,
                              int ratio, int n_max, int64_t lds, const int * pos0, const uint32_t * cand,
                              int capacity, int * blocks, int * counts, cudaStream_t s) {
    if (n_max <= 0 || capacity <= 0) return;
    const int64_t stride = ds_candidate_words((lds + 7) / 8);
    compact_index_blocks_k<<<T, 256, 0, s>>>(cand, stride, pos0, ratio, capacity, blocks, counts);
    index_scores_k<8, true><<<dim3(capacity * 2, T), 128, 0, s>>>(
        iq, ikc, iw, scores, IH, 128, ratio, n_max, lds, pos0, nullptr, 0, 0, blocks, counts, capacity);
}

// Radix select of the k largest of n floats (one block of 1024 threads), reading value i through `val(i)` and
// a validity `ok(i)`. MODE 0 writes their indices to idx[0..k)
// (-1 past the valid selections), MODE 1 marks them in mask[i] (1 / 0).
// Maps +0.0f and -0.0f identically (DeepInfer f32_to_sortable) for consistent tie handling.
__device__ __forceinline__ uint32_t f2key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u > 0x80000000u) ? ~u : (u | 0x80000000u);
}
template <int MODE, typename Val, typename Ok>
__device__ void radix_select(int n, int k, Val val, Ok ok, int32_t * idx, uint32_t * mask, bool stable) {
    constexpr int kBins = 2048;
    constexpr int kCandCap = 2048;
    __shared__ int hist[kBins];
    __shared__ uint32_t s_ckey[kCandCap];
    __shared__ int32_t s_cidx[kCandCap];
    __shared__ uint32_t s_prefix;
    __shared__ int s_krem, s_cnt_gt, s_cnt_eq, s_count, s_b0, s_b0_cnt, s_fast, s_ccnt;
    if (k <= 0 || n == 0) {
        if (MODE == 0) for (int i = threadIdx.x; i < k; i += blockDim.x) idx[i] = -1;
        return;
    }
    const int kk = min(k, n);
    if (!stable) {
        // Fast 2-pass 11-bit radix select:
        // Pass 0 builds a 2048-bin histogram on the top 11 bits (key >> 21), reducing shared-memory atomic contention
        // and narrowing the cutoff bin to <= 2048 candidates in the common case. Pass 1 immediately emits all
        // guaranteed top-k elements (bin > b0) while compacting cutoff-bin elements into shared memory, finishing the
        // remaining 21 bits entirely in shared memory with ZERO extra HBM2 reads (2 passes total instead of 5!).
        for (int i = threadIdx.x; i < kBins; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            if (!ok(i)) continue;
            atomicAdd(&hist[f2key(val(i)) >> 21], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int cum = 0, b = kBins - 1;
            for (; b >= 0; --b) {
                cum += hist[b];
                if (cum >= kk) break;
            }
            if (b < 0) {
                s_count = cum;
                s_b0 = -1;
                s_b0_cnt = 0;
                s_krem = 0;
                s_fast = 1;
            } else {
                s_count = kk;
                s_b0 = b;
                s_b0_cnt = hist[b];
                s_krem = kk - (cum - hist[b]);
                s_fast = (hist[b] == s_krem || hist[b] <= kCandCap) ? 1 : 0;
                s_prefix = (uint32_t) b << 21;
            }
            s_cnt_gt = 0;
            s_cnt_eq = 0;
            s_ccnt = 0;
        }
        __syncthreads();
        if (s_fast) {
            const int b0 = s_b0;
            const bool take_all_b0 = (b0 < 0) || (s_b0_cnt == s_krem);
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                if (!ok(i)) continue;
                const uint32_t key = f2key(val(i));
                const int bin = (int) (key >> 21);
                if (b0 < 0 || bin > b0 || (take_all_b0 && bin == b0)) {
                    if constexpr (MODE == 0) idx[atomicAdd(&s_cnt_gt, 1)] = i;
                    else atomicOr(mask + (i >> 5), 1u << (i & 31));
                } else if (bin == b0) {
                    const int slot = atomicAdd(&s_ccnt, 1);
                    s_ckey[slot] = key;
                    s_cidx[slot] = i;
                }
            }
            __syncthreads();
            if (!take_all_b0) {
                const int nc = s_ccnt;
                // Sub-pass A (bits 20..10, 2048 bins) entirely in shared memory
                for (int i = threadIdx.x; i < kBins; i += blockDim.x) hist[i] = 0;
                __syncthreads();
                for (int c = threadIdx.x; c < nc; c += blockDim.x) atomicAdd(&hist[(s_ckey[c] >> 10) & 2047u], 1);
                __syncthreads();
                if (threadIdx.x == 0) {
                    int cum = 0, krem = s_krem, b = kBins - 1;
                    for (; b >= 0; --b) {
                        cum += hist[b];
                        if (cum >= krem) break;
                    }
                    s_krem = krem - (cum - hist[b]);
                    s_prefix = ((uint32_t) b0 << 21) | ((uint32_t) b << 10);
                }
                __syncthreads();
                // Sub-pass B (bits 9..0, 1024 bins) entirely in shared memory
                const uint32_t p1 = s_prefix;
                for (int i = threadIdx.x; i < 1024; i += blockDim.x) hist[i] = 0;
                __syncthreads();
                for (int c = threadIdx.x; c < nc; c += blockDim.x) {
                    const uint32_t key = s_ckey[c];
                    if ((key & 0xfffffc00u) == p1) atomicAdd(&hist[key & 1023u], 1);
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    int cum = 0, krem = s_krem, b = 1023;
                    for (; b >= 0; --b) {
                        cum += hist[b];
                        if (cum >= krem) break;
                    }
                    s_krem = krem - (cum - hist[b]);
                    s_prefix = p1 | (uint32_t) b;
                }
                __syncthreads();
                const uint32_t thr = s_prefix;
                const int krem2 = s_krem, n_gt_final = s_count - krem2;
                for (int c = threadIdx.x; c < nc; c += blockDim.x) {
                    const uint32_t key = s_ckey[c];
                    const int i = s_cidx[c];
                    if (key > thr) {
                        if constexpr (MODE == 0) idx[atomicAdd(&s_cnt_gt, 1)] = i;
                        else atomicOr(mask + (i >> 5), 1u << (i & 31));
                    } else if (key == thr) {
                        const int p = atomicAdd(&s_cnt_eq, 1);
                        if (p < krem2) {
                            if constexpr (MODE == 0) idx[n_gt_final + p] = i;
                            else atomicOr(mask + (i >> 5), 1u << (i & 31));
                        }
                    }
                }
            }
            if constexpr (MODE == 0) {
                __syncthreads();
                for (int i = s_count + threadIdx.x; i < k; i += blockDim.x) idx[i] = -1;
            }
            return;
        }
        // Fallback when cutoff bin has > 2048 elements (e.g. heavy ties): finish remaining 21 bits in 2 passes
        for (int pass = 0; pass < 2; ++pass) {
            const int nbins = pass == 0 ? 2048 : 1024;
            const int shift = pass == 0 ? 10 : 0;
            const uint32_t pmask = pass == 0 ? 0xffe00000u : 0xfffffc00u;
            const uint32_t bmask = (uint32_t) (nbins - 1);
            for (int i = threadIdx.x; i < nbins; i += blockDim.x) hist[i] = 0;
            __syncthreads();
            const uint32_t prefix = s_prefix;
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                if (!ok(i)) continue;
                const uint32_t key = f2key(val(i));
                if ((key & pmask) == prefix) atomicAdd(&hist[(key >> shift) & bmask], 1);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int cum = 0, krem = s_krem, b = nbins - 1;
                for (; b >= 0; --b) {
                    cum += hist[b];
                    if (cum >= krem) break;
                }
                s_krem = krem - (cum - hist[b]);
                s_prefix = prefix | ((uint32_t) b << shift);
            }
            __syncthreads();
        }
        const uint32_t thr = s_prefix;
        const int krem = s_krem, n_gt = s_count - krem;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            if (!ok(i)) continue;
            const uint32_t key = f2key(val(i));
            if (key > thr) {
                const int p = atomicAdd(&s_cnt_gt, 1);
                if constexpr (MODE == 0) idx[p] = i; else atomicOr(mask + (i >> 5), 1u << (i & 31));
            } else if (key == thr) {
                const int p = atomicAdd(&s_cnt_eq, 1);
                if (p < krem) {
                    if constexpr (MODE == 0) idx[n_gt + p] = i; else atomicOr(mask + (i >> 5), 1u << (i & 31));
                }
            }
        }
        if constexpr (MODE == 0)
            for (int i = s_count + threadIdx.x; i < k; i += blockDim.x) idx[i] = -1;
        return;
    }
    if (threadIdx.x == 0) { s_prefix = 0; s_krem = kk; s_count = kk; }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const uint32_t pmask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            if (!ok(i)) continue;
            const uint32_t key = f2key(val(i));
            if ((key & pmask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int cum = 0, krem = s_krem, b = 255;
            for (; b >= 0; --b) {
                cum += hist[b];
                if (cum >= krem) break;
            }
            if (b < 0) {   // the first pass found fewer eligible keys than requested
                s_count = cum;
                s_krem = 0;
                s_prefix = 0;
            } else {
                s_krem = krem - (cum - hist[b]);
                s_prefix = prefix | ((uint32_t) b << shift);
            }
        }
        __syncthreads();
        if (s_count < kk) break;
    }
    const uint32_t thr = s_prefix;
    const int krem = s_krem;
    // Parallel deterministic tie-breaking (DeepInfer grouped tie scan pattern): all 1024 threads scan chunks of
    // 1024 elements in key order using warp/block prefix sums in shared memory so cutoff ties deterministically
    // pick the lowest-index keys without a single-threaded O(n) loop.
    if (threadIdx.x == 0) { s_cnt_gt = 0; s_cnt_eq = 0; }
    __syncthreads();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ int s_wsum_gt[32], s_wsum_eq[32];
    for (int base = 0; base < n; base += 1024) {
        const int i = base + tid;
        int is_gt = 0, is_eq = 0;
        if (i < n && ok(i)) {
            if (s_count < kk) {
                is_gt = 1;
            } else {
                const uint32_t key = f2key(val(i));
                is_gt = (key > thr) ? 1 : 0;
                is_eq = (key == thr) ? 1 : 0;
            }
        }
        const unsigned m_gt = __ballot_sync(0xffffffffu, is_gt);
        const unsigned m_eq = __ballot_sync(0xffffffffu, is_eq);
        const int w_gt_off = __popc(m_gt & ((1u << lane) - 1u));
        const int w_eq_off = __popc(m_eq & ((1u << lane) - 1u));
        if (lane == 31) {
            s_wsum_gt[warp] = w_gt_off + is_gt;
            s_wsum_eq[warp] = w_eq_off + is_eq;
        }
        __syncthreads();
        if (warp == 0) {
            int g = s_wsum_gt[lane], e = s_wsum_eq[lane];
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int gp = __shfl_up_sync(0xffffffffu, g, d);
                const int ep = __shfl_up_sync(0xffffffffu, e, d);
                if (lane >= d) { g += gp; e += ep; }
            }
            s_wsum_gt[lane] = g;
            s_wsum_eq[lane] = e;
        }
        __syncthreads();
        const int base_gt = s_cnt_gt + (warp ? s_wsum_gt[warp - 1] : 0) + w_gt_off;
        const int base_eq = s_cnt_eq + (warp ? s_wsum_eq[warp - 1] : 0) + w_eq_off;
        const int n_gt_final = s_count - krem;
        if (is_gt) {
            if constexpr (MODE == 0) idx[base_gt] = i;
            else atomicOr(mask + (i >> 5), 1u << (i & 31));
        } else if (is_eq && base_eq < krem) {
            if constexpr (MODE == 0) idx[n_gt_final + base_eq] = i;
            else atomicOr(mask + (i >> 5), 1u << (i & 31));
        }
        __syncthreads();
        if (tid == 0) {
            s_cnt_gt += s_wsum_gt[31];
            s_cnt_eq += s_wsum_eq[31];
        }
        __syncthreads();
    }
    if constexpr (MODE == 0)
        for (int i = s_count + tid; i < k; i += blockDim.x) idx[i] = -1;
}

template <int CandidateBlock>
__global__ void __launch_bounds__(1024) topk_select_k(const float * scores, int64_t lds, int ratio, int k, const int * pos0p,
                                                      const uint32_t * cand, int bs, int64_t ldc, int32_t * idx, bool stable) {
    const int t = blockIdx.x;
    const int n_vis = (*pos0p + t + 1) / ratio;
    const float * row = scores + (int64_t) t * lds;
    const uint32_t * cm = CandidateBlock != 0 ? cand + (int64_t) t * ldc : nullptr;
    radix_select<0>(n_vis, k, [&](int i) { return row[i]; }, [&](int i) {
        if constexpr (CandidateBlock == 0) return true;
        else {
            const int b = i / (CandidateBlock > 0 ? CandidateBlock : bs);
            return (cm[b / 32] & (1u << (b % 32))) != 0;
        }
    }, idx + (int64_t) t * k, nullptr, stable);
}
void ds_topk_select(const float * scores, int64_t lds, int T, int ratio, int k, const int * pos0, const uint32_t * cand,
                    int bs, int32_t * idx, cudaStream_t s) {
    static const bool stable = env_int("BNK_DS_INDEX_STABLE", 0) != 0;
    if (!cand) {
        topk_select_k<0><<<T, 1024, 0, s>>>(scores, lds, ratio, k, pos0, nullptr, 0, 0, idx, stable);
        return;
    }
    if (bs <= 0) throw std::runtime_error("ds_topk_select: missing candidate block size");
    const int64_t ldc = ds_candidate_words((lds + bs - 1) / bs);
    if (bs == 8)
        topk_select_k<8><<<T, 1024, 0, s>>>(scores, lds, ratio, k, pos0, cand, bs, ldc, idx, stable);
    else
        topk_select_k<-1><<<T, 1024, 0, s>>>(scores, lds, ratio, k, pos0, cand, bs, ldc, idx, stable);
}

__global__ void cand_scores_k(const float * scores, int64_t lds, int ratio, int bs, int n_blocks, int64_t ldb,
                              const int * pos0p, float * bscore) {
    const int t = blockIdx.y, b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const int n_vis = (*pos0p + t + 1) / ratio;
    const int nb = (n_vis + bs - 1) / bs;
    float v = -INFINITY;
    if (b < nb) {
        const float * row = scores + (int64_t) t * lds;
        for (int i = b * bs; i < min(n_vis, (b + 1) * bs); ++i) v = fmaxf(v, row[i]);
        if (b == (n_vis - 1) / bs) v = FLT_MAX;   // the block holding the newest position always survives
    }
    bscore[(int64_t) t * ldb + b] = v;
}
__global__ void __launch_bounds__(1024) cand_select_k(const float * bscore, int64_t ldb, int ratio, int bs, int k_blocks,
                                                      const int * pos0p, uint32_t * cand, bool stable) {
    const int t = blockIdx.x;
    const int n_vis = (*pos0p + t + 1) / ratio;
    const int nb = (n_vis + bs - 1) / bs;
    const int64_t stride = (ldb + 31) / 32;
    uint32_t * mask = cand + (int64_t) t * stride;
    const int words = (nb + 31) / 32;
    if (nb <= k_blocks) {
        const int last_bits = nb % 32;
        for (int i = threadIdx.x; i < words; i += blockDim.x)
            mask[i] = i == words - 1 && last_bits ? (1u << last_bits) - 1 : ~0u;
        return;
    }
    for (int i = threadIdx.x; i < words; i += blockDim.x) mask[i] = 0;
    __syncthreads();
    const float * row = bscore + (int64_t) t * ldb;
    radix_select<1>(nb, k_blocks, [&](int i) { return row[i]; }, [&](int) { return true; }, nullptr, mask, stable);
}
void ds_cand_blocks(const float * scores, int64_t lds, int T, int ratio, int bs, int k_blocks, int n_blocks,
                    const int * pos0, float * scratch, uint32_t * cand, cudaStream_t s) {
    if (n_blocks <= 0) return;
    const int64_t ldb = (lds + bs - 1) / bs;
    cand_scores_k<<<dim3((n_blocks + 255) / 256, T), 256, 0, s>>>(scores, lds, ratio, bs, n_blocks, ldb, pos0, scratch);
    static const bool stable = env_int("BNK_DS_INDEX_STABLE", 0) != 0;
    cand_select_k<<<T, 1024, 0, s>>>(scratch, ldb, ratio, bs, k_blocks, pos0, cand, stable);
}

// ---- Compact candidate-block pipeline (DeepInfer pattern)
__global__ void __launch_bounds__(1024) cand_select_compact_k(const float * bscore, int64_t ldb, int ratio, int bs,
                                                              int k_blocks, const int * pos0p, int32_t * cand_ids,
                                                              int32_t * cand_cnt, bool stable) {
    const int t = blockIdx.x;
    const int n_vis = (*pos0p + t + 1) / ratio;
    const int nb = (n_vis + bs - 1) / bs;
    int32_t * out = cand_ids + (int64_t) t * k_blocks;
    const int cnt = min(nb, k_blocks);
    if (threadIdx.x == 0) cand_cnt[t] = cnt;
    if (nb <= k_blocks) {
        for (int i = threadIdx.x; i < k_blocks; i += blockDim.x) out[i] = i < nb ? i : -1;
        return;
    }
    const float * row = bscore + (int64_t) t * ldb;
    radix_select<0>(nb, k_blocks, [&](int i) { return row[i]; }, [&](int) { return true; }, out, nullptr, stable);
}

void ds_cand_blocks_compact(const float * scores, int64_t lds, int T, int ratio, int bs, int k_blocks, int n_blocks,
                            const int * pos0, float * scratch, int32_t * cand_ids, int32_t * cand_cnt, cudaStream_t s) {
    if (n_blocks <= 0 || k_blocks <= 0) return;
    const int64_t ldb = (lds + bs - 1) / bs;
    cand_scores_k<<<dim3((n_blocks + 255) / 256, T), 256, 0, s>>>(scores, lds, ratio, bs, n_blocks, ldb, pos0, scratch);
    static const bool stable = env_int("BNK_DS_INDEX_STABLE", 0) != 0;
    cand_select_compact_k<<<T, 1024, 0, s>>>(scratch, ldb, ratio, bs, k_blocks, pos0, cand_ids, cand_cnt, stable);
}

// Volta WMMA Tensor-Core compact candidate scorer: scores ONLY cand_cnt[t] * 8 keys into compact [T][lds_c]!
// 128 threads (4 warps): stages Q[32, 128] once with exact power-of-2 FP16 scaling, then streams 4 candidate blocks
// (32 keys) per tile through 16x16x16 FP16->FP32 WMMA, writing 32 coalesced scores per tile. 22 KB smem (4 CTAs/SM).
__global__ void __launch_bounds__(128, 4) index_scores_cand_tc_k(
    const float * __restrict__ iq, const half * __restrict__ ikc, const float * __restrict__ iw,
    float * __restrict__ scores_compact, int64_t lds_c, int ratio, int k_blocks,
    const int * __restrict__ pos0p, const int32_t * __restrict__ cand_ids, const int32_t * __restrict__ cand_cnt) {
    namespace wm = nvcuda::wmma;
    constexpr int IH = 32, ID = 128, BS = 8;
    __shared__ half Qs[IH * kIdxTcLd];
    __shared__ half Ks[32 * kIdxTcLd];
    __shared__ float Ss[4 * 256];
    __shared__ float sw[IH];
    __shared__ float s_out[2][32];

    const int t = blockIdx.y;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int cnt = cand_cnt[t];
    if (cnt <= 0) return;
    const int n_tiles = (cnt + 3) >> 2;
    if (blockIdx.x >= n_tiles) return;

    const int n_vis = (*pos0p + t + 1) / ratio;
    const float * iq_t = iq + (int64_t) t * IH * ID;
    const float * iw_t = iw + (int64_t) t * IH;
    for (int h = w; h < IH; h += 4) {
        const float4 f4 = *(const float4 *) (iq_t + (int64_t) h * ID + lane * 4);
        float a = fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f4.z), fabsf(f4.w)));
        a = warp_max(a);
        const int e = a > 0.f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = ldexpf(1.f, 8 - e);
        half * dst = Qs + h * kIdxTcLd + lane * 4;
        dst[0] = __float2half_rn(f4.x * up);
        dst[1] = __float2half_rn(f4.y * up);
        dst[2] = __float2half_rn(f4.z * up);
        dst[3] = __float2half_rn(f4.w * up);
        if (lane == 0) sw[h] = iw_t[h] / up;
    }
    __syncthreads();

    const int32_t * cids = cand_ids + (int64_t) t * k_blocks;
    float * out_t = scores_compact + (int64_t) t * lds_c;
    const int kr = tid >> 2, kc = (tid & 3) * 32;   // 32 keys x 4 threads/key x 32 halves/thread
    const int ht = w & 1, kt = w >> 1;              // 4 warps = 2 head-tiles x 2 key-tiles
    float * Sw = Ss + w * 256;
    const int j = lane & 15, h0 = (lane >> 4) * 8;
    const float * wptr = sw + ht * 16 + h0;

    for (int g = blockIdx.x; g < n_tiles; g += gridDim.x) {
        const int bslot = (g << 2) + (kr >> 3);
        const int bid = bslot < cnt ? cids[bslot] : -1;
        const int c = bid >= 0 ? (bid * BS + (kr & 7)) : -1;
        uint4 * d4 = (uint4 *) (Ks + kr * kIdxTcLd + kc);
        if (c >= 0 && c < n_vis) {
            const uint4 * s4 = (const uint4 *) (ikc + (int64_t) c * ID + kc);
            d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];
        } else {
            d4[0] = make_uint4(0u, 0u, 0u, 0u);
            d4[1] = make_uint4(0u, 0u, 0u, 0u);
            d4[2] = make_uint4(0u, 0u, 0u, 0u);
            d4[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
        wm::fill_fragment(acc, 0.f);
        const half * qb = Qs + (ht * 16) * kIdxTcLd;
        const half * kb = Ks + (kt * 16) * kIdxTcLd;
#pragma unroll
        for (int kk = 0; kk < ID; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
            wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
            wm::load_matrix_sync(a, qb + kk, kIdxTcLd);
            wm::load_matrix_sync(b, kb + kk, kIdxTcLd);
            wm::mma_sync(acc, a, b, acc);
        }
        wm::store_matrix_sync(Sw, acc, 16, wm::mem_row_major);
        __syncwarp();
        float sum = 0.f;
#pragma unroll
        for (int h = 0; h < 8; ++h) sum += fmaxf(Sw[(h0 + h) * 16 + j], 0.f) * wptr[h];
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        if (lane < 16) s_out[ht][kt * 16 + j] = sum;
        __syncthreads();

        if (tid < 32) {
            const int cidx = (g << 5) + tid;
            if (cidx < cnt * BS) {
                const int bs2 = cidx >> 3;
                const int b2 = cids[bs2];
                const int key = b2 >= 0 ? (b2 * BS + (cidx & 7)) : -1;
                out_t[cidx] = (key >= 0 && key < n_vis) ? (s_out[0][tid] + s_out[1][tid]) : -INFINITY;
            }
        }
        __syncthreads();
    }
}

// Generic fallback for any (IH, ID, bs): 4 warps = 4 compact keys per block.
__global__ void __launch_bounds__(128) index_scores_cand_generic_k(
    const float * __restrict__ iq, const half * __restrict__ ikc, const float * __restrict__ iw,
    float * __restrict__ scores_compact, int64_t lds_c, int IH, int ID, int ratio, int bs, int k_blocks,
    const int * __restrict__ pos0p, const int32_t * __restrict__ cand_ids, const int32_t * __restrict__ cand_cnt) {
    const int t = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cnt = cand_cnt[t];
    const int n_comp = cnt * bs;
    const int n_vis = (*pos0p + t + 1) / ratio;
    const int32_t * cids = cand_ids + (int64_t) t * k_blocks;
    float * out_t = scores_compact + (int64_t) t * lds_c;
    for (int cidx = blockIdx.x * 4 + w; cidx < n_comp; cidx += gridDim.x * 4) {
        const int bid = cids[cidx / bs];
        const int c = bid >= 0 ? (bid * bs + (cidx % bs)) : -1;
        if (c < 0 || c >= n_vis) {
            if (lane == 0) out_t[cidx] = -INFINITY;
            continue;
        }
        const half * kp = ikc + (int64_t) c * ID;
        float k0 = __half2float(kp[lane]), k1 = __half2float(kp[lane + 32]),
              k2 = __half2float(kp[lane + 64]), k3 = __half2float(kp[lane + 96]);
        float total = 0.f;
        const float * qb = iq + (int64_t) t * IH * ID;
        const float * wb = iw + (int64_t) t * IH;
        for (int h = 0; h < IH; ++h) {
            const float * qp = qb + (int64_t) h * ID;
            float d = qp[lane] * k0 + qp[lane + 32] * k1 + qp[lane + 64] * k2 + qp[lane + 96] * k3;
            d = warp_sum(d);
            if (lane == 0 && d > 0.f) total += d * wb[h];
        }
        if (lane == 0) out_t[cidx] = total;
    }
}

void ds_index_scores_cand_compact(const float * iq, const half * ikc, const float * iw, float * scores_compact,
                                  int64_t lds_c, int T, int IH, int ID, int ratio, int bs, int k_blocks,
                                  const int * pos0, const int32_t * cand_ids, const int32_t * cand_cnt, cudaStream_t s) {
    if (T <= 0 || k_blocks <= 0) return;
    if (ID != 128) throw std::runtime_error("ds_index_scores_cand_compact: ID must be 128");
    if (IH == 32 && bs == 8) {
        const int max_tiles = (k_blocks + 3) / 4;
        const int grid_x = std::min(max_tiles, std::max(4, 320 / std::max(1, T)));
        index_scores_cand_tc_k<<<dim3(grid_x, T), 128, 0, s>>>(
            iq, ikc, iw, scores_compact, lds_c, ratio, k_blocks, pos0, cand_ids, cand_cnt);
    } else {
        const int max_comp = k_blocks * bs;
        const int grid_x = std::min((max_comp + 3) / 4, std::max(8, 320 / std::max(1, T)));
        index_scores_cand_generic_k<<<dim3(grid_x, T), 128, 0, s>>>(
            iq, ikc, iw, scores_compact, lds_c, IH, ID, ratio, bs, k_blocks, pos0, cand_ids, cand_cnt);
    }
}

// Compact top-k with fused candidate index restore: runs radix_select over ONLY cand_cnt[t] * bs <= 16,384 keys
// and maps winners straight back to global key IDs using shared-memory s_cand (8 KB for 2048 blocks)!
template <int BS>
__global__ void __launch_bounds__(1024) topk_select_cand_compact_k(
    const float * __restrict__ scores_compact, int64_t lds_c, int ratio, int bs_arg, int k_blocks, int k,
    const int * __restrict__ pos0p, const int32_t * __restrict__ cand_ids, const int32_t * __restrict__ cand_cnt,
    int32_t * __restrict__ idx, bool stable) {
    extern __shared__ int32_t s_cand[];   // [k_blocks] (8 KB for 2048 blocks)
    const int t = blockIdx.x;
    const int bs = BS > 0 ? BS : bs_arg;
    const int n_vis = (*pos0p + t + 1) / ratio;
    const int cnt = cand_cnt[t];
    const int n_comp = cnt * bs;
    const int32_t * cids = cand_ids + (int64_t) t * k_blocks;
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) s_cand[i] = cids[i];
    __syncthreads();
    const float * row = scores_compact + (int64_t) t * lds_c;
    int32_t * out = idx + (int64_t) t * k;
    radix_select<0>(n_comp, k, [&](int j) { return row[j]; }, [&](int j) {
        const int b = s_cand[BS == 8 ? (j >> 3) : (j / bs)];
        return b >= 0 && (b * bs + (BS == 8 ? (j & 7) : (j % bs))) < n_vis;
    }, out, nullptr, stable);
    __syncthreads();
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const int j = out[i];
        if (j >= 0) {
            const int b = s_cand[BS == 8 ? (j >> 3) : (j / bs)];
            out[i] = b >= 0 ? (b * bs + (BS == 8 ? (j & 7) : (j % bs))) : -1;
        }
    }
}

void ds_topk_select_cand_compact(const float * scores_compact, int64_t lds_c, int T, int ratio, int bs, int k_blocks,
                                 int k, const int * pos0, const int32_t * cand_ids, const int32_t * cand_cnt,
                                 int32_t * idx, cudaStream_t s) {
    if (T <= 0 || k_blocks <= 0) return;
    static const bool stable = env_int("BNK_DS_INDEX_STABLE", 0) != 0;
    const size_t smem = (size_t) k_blocks * sizeof(int32_t);
    if (bs == 8)
        topk_select_cand_compact_k<8><<<T, 1024, smem, s>>>(
            scores_compact, lds_c, ratio, 8, k_blocks, k, pos0, cand_ids, cand_cnt, idx, stable);
    else
        topk_select_cand_compact_k<0><<<T, 1024, smem, s>>>(
            scores_compact, lds_c, ratio, bs, k_blocks, k, pos0, cand_ids, cand_cnt, idx, stable);
}

__global__ void prefill_positions_k(int * position, int * tile_positions, int tiles, int base, int tile_rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) *position = base;
    if (i < tiles) tile_positions[i] = base + i * tile_rows;
}

void ds_prefill_positions(int * position, int * tile_positions, int tiles, int base, int tile_rows, cudaStream_t s) {
    prefill_positions_k<<<(tiles + 127) / 128, 128, 0, s>>>(position, tile_positions, tiles, base, tile_rows);
}

// ------------------------------------------------------------------------------------------ Engram
// grid (T, hc), 1024 threads
__global__ void __launch_bounds__(1024) engram_gate_k(float * res, const float * key, int64_t ldk, const float * value,
                                                      int64_t ldv, const float * w, int hc, int E, float eps, const uint8_t * skip) {
    __shared__ float sh[32];
    const int t = blockIdx.x, s = blockIdx.y;
    if (skip && skip[t]) return;   // an image cell: no Engram contribution (engram.py token_mask)
    float * h = res + ((int64_t) t * hc + s) * E;
    const float * kk = key + (int64_t) t * ldk + (int64_t) s * E, * ww = w + (int64_t) s * E, * vv = value + (int64_t) t * ldv;
    float sh2 = 0.f, sk2 = 0.f, dt = 0.f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float hv = h[e], kv = kk[e];
        sh2 += hv * hv;
        sk2 += kv * kv;
        dt += hv * ww[e] * kv;
    }
    sh2 = block_sum(sh2, sh);
    sk2 = block_sum(sk2, sh);
    dt = block_sum(dt, sh);
    const float rstd = rsqrtf(sh2 / E + eps) * rsqrtf(sk2 / E + eps);
    const float dot = dt * rstd * rsqrtf((float) E);
    const float gate = sigmoidf_(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot));
    for (int e = threadIdx.x; e < E; e += blockDim.x) h[e] += gate * vv[e];
}
void ds_engram_gate(float * res, const float * key, int64_t ldk, const float * value, int64_t ldv, const float * w, int T,
                    int hc, int E, float eps, cudaStream_t s, const uint8_t * skip) {
    engram_gate_k<<<dim3(T, hc), 1024, 0, s>>>(res, key, ldk, value, ldv, w, hc, E, eps, skip);
}

// ------------------------------------------------------------------------------------------ routing
__global__ void route_k(const float * logits, const float * bias, int n_exp, int k, float scale, int norm, int32_t * ids,
                        float * w) {
    ds_route_warp(logits, bias, n_exp, k, scale, norm, ids, w, blockIdx.x, threadIdx.x);
}
// image tokens (vl[t] != 0) pick their experts with the vision bias (the training's noaux_tc_for_vl)
__global__ void route_vl_k(const float * logits, const float * bias, const float * bias_vl, const uint8_t * vl, int n_exp, int k,
                           float scale, int norm, int32_t * ids, float * w) {
    ds_route_warp(logits, vl[blockIdx.x] ? bias_vl : bias, n_exp, k, scale, norm, ids, w, blockIdx.x, threadIdx.x);
}
void ds_route(const float * logits, const float * bias, int T, int n_exp, int k, float scale, bool norm, int32_t * ids,
              float * w, cudaStream_t s, const float * bias_vl, const uint8_t * vl) {
    if (n_exp > 32 * 16 || k > 32) throw std::runtime_error("ds_route: too many experts");
    if (bias_vl && vl) route_vl_k<<<T, 32, 0, s>>>(logits, bias, bias_vl, vl, n_exp, k, scale, norm ? 1 : 0, ids, w);
    else route_k<<<T, 32, 0, s>>>(logits, bias, n_exp, k, scale, norm ? 1 : 0, ids, w);
}

// ------------------------------------------------------------------------------------------ the PCIe lane
// one block: the T * k predicted pairs (<= 128) walked by thread 0 (a few dozen comparisons)
__global__ void pull_pick_k(const int32_t * ids, const float * w, int n, const int32_t * slot_of, int32_t * out, int P,
                            int32_t * state) {
    if (threadIdx.x) return;
    for (int p = 0; p < P; ++p) {
        int best = -1;
        float bw = -1.f;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            if (e < 0 || slot_of[e] >= 0 || w[i] <= bw) continue;
            bool taken = false;
            for (int q = 0; q < p; ++q) taken |= out[q] == e;
            if (!taken) { best = e; bw = w[i]; }
        }
        out[p] = best;
    }
    if (state) *state = out[0] >= 0 ? 1 : 0;   // a pull in flight (the commit makes it 2, the restore 0)
}
void ds_pull_pick(const int32_t * ids, const float * w, int T, int k, const int32_t * slot_of, int32_t * out, int P, cudaStream_t s,
                  int32_t * state) {
    pull_pick_k<<<1, 32, 0, s>>>(ids, w, T * k, slot_of, out, P, state);
}
// grid (blocks, P): the blob of pick p, 16 bytes a thread per step, eight loads in flight. Few blocks on purpose: the
// link (~12 GB/s) is full with ~1 MB of requests in flight, and the main stream's kernels must find free SMs beside
// the pull (512 blocks of it stalled decode's own work for the pull's duration: 50 -> 75 ms a token).
constexpr int kPullBlocks = 16, kPullUnroll = 8;
__global__ void __launch_bounds__(256) pull_copy_k(const int32_t * picks, const uint64_t * blob_ptr, size_t n16, uint8_t * raw) {
    const int p = blockIdx.y, e = picks[p];
    if (e < 0) return;
    const uint4 * src = (const uint4 *) blob_ptr[e];
    uint4 * dst = (uint4 *) (raw + (size_t) p * n16 * 16);
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + (kPullUnroll - 1) * stride < n16; i += kPullUnroll * stride) {
        uint4 v[kPullUnroll];
#pragma unroll
        for (int u = 0; u < kPullUnroll; ++u) v[u] = src[i + u * stride];
#pragma unroll
        for (int u = 0; u < kPullUnroll; ++u) dst[i + u * stride] = v[u];
    }
    for (; i < n16; i += stride) dst[i] = src[i];
}
void ds_pull_copy(const int32_t * picks, int P, const uint64_t * blob_ptr, size_t bytes, uint8_t * raw, cudaStream_t s) {
    if (bytes % 16) throw std::runtime_error("ds_pull_copy: blob bytes not a multiple of 16");
    static const int blocks = getenv("BNK_DS_PULL_BLOCKS") ? atoi(getenv("BNK_DS_PULL_BLOCKS")) : kPullBlocks;
    pull_copy_k<<<dim3(blocks, P), 256, 0, s>>>(picks, blob_ptr, bytes / 16, raw);
}
// after the copy: the slots patched in, then (fence) the state 2. A plan kernel that runs before this sees the experts
// as misses (the CPU takes them); one that runs after finds them resident.
__global__ void pull_commit_k(const int32_t * picks, int P, int32_t * slot_of, int slot0, int32_t * staged, int32_t * state) {
    const int p = threadIdx.x;
    if (p < P) {
        const int e = picks[p];
        if (e >= 0) slot_of[e] = slot0 + p;
        staged[p] = e;
    }
    __threadfence();
    __syncthreads();
    if (p == 0 && state && *((volatile int32_t *) state) == 1) *((volatile int32_t *) state) = 2;
}
void ds_pull_commit(const int32_t * picks, int P, int32_t * slot_of, int slot0, int32_t * staged, cudaStream_t s, int32_t * state) {
    pull_commit_k<<<1, 32, 0, s>>>(picks, P, slot_of, slot0, staged, state);
}
// after the layer's FFN: a pull still in flight (state 1) is waited for here (it had the FFN's time on top of its
// window; stats[2] counts these), then the slots are unpatched and the state is 0 again
__global__ void pull_restore_k(int32_t * staged, int P, int32_t * slot_of, int slot0, const HitList * hits, uint32_t * stats,
                               int32_t * state) {
    __shared__ int s_had;
    if (threadIdx.x == 0) {
        int st = state ? *((volatile int32_t *) state) : 2;
        if (st == 1) {
            atomicAdd(&stats[2], 1u);
            while ((st = *((volatile int32_t *) state)) == 1) __nanosleep(500);
        }
        __threadfence();
        s_had = st == 2;
    }
    __syncthreads();
    const int p = threadIdx.x;
    if (s_had && p < P) {
        const int e = staged[p];
        if (e >= 0) {
            slot_of[e] = -1;
            staged[p] = -1;
            int used = 0;
            for (int i = 0; i < hits->n; ++i) used |= hits->e[i].slot == slot0 + p;
            atomicAdd(&stats[0], 1u);
            if (used) atomicAdd(&stats[1], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && state) *((volatile int32_t *) state) = 0;
}
void ds_pull_restore(int32_t * staged, int P, int32_t * slot_of, int slot0, const HitList * hits, uint32_t * stats, cudaStream_t s,
                     int32_t * state) {
    pull_restore_k<<<1, 32, 0, s>>>(staged, P, slot_of, slot0, hits, stats, state);
}

__global__ void copy_rows_k(const float * x, int64_t ldx, float * y, int64_t ldy, int n) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        y[(int64_t) t * ldy + i] = x[(int64_t) t * ldx + i];
}
__global__ void copy_bytes_k(const uint4 * src, uint4 * dst, size_t n16) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x) dst[i] = src[i];
}
void ds_copy_from_host(const void * src, void * dst, size_t bytes, cudaStream_t s) {
    if (bytes % 16) throw std::runtime_error("ds_copy_from_host: bytes must be a multiple of 16");
    const size_t n16 = bytes / 16, b = (n16 + 255) / 256;
    copy_bytes_k<<<(unsigned) (b < 4096 ? b : 4096), 256, 0, s>>>((const uint4 *) src, (uint4 *) dst, n16);
}
__global__ void rows_from_host_k(const float4 * src, const int32_t * map, float4 * dst, int E4) {
    const int t = blockIdx.y, m = map[t];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < E4; i += gridDim.x * blockDim.x)
        dst[(size_t) t * E4 + i] = m >= 0 ? src[(size_t) m * E4 + i] : make_float4(0.f, 0.f, 0.f, 0.f);
}
__global__ void rows_gather_k(const float4 * x, const int32_t * tok, float4 * xc, int E4) {
    const int m = blockIdx.y, t = tok[m];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < E4; i += gridDim.x * blockDim.x) xc[(size_t) m * E4 + i] = x[(size_t) t * E4 + i];
}
void ds_rows_gather(const float * x, const int32_t * tok, float * xc, int M, int E, cudaStream_t s) {
    if (E % 4) throw std::runtime_error("ds_rows_gather: E % 4");
    if (M > 0) rows_gather_k<<<dim3(4, M), 256, 0, s>>>((const float4 *) x, tok, (float4 *) xc, E / 4);
}
void ds_rows_from_host(const float * src, const int32_t * map, float * dst, int N, int E, cudaStream_t s) {
    if (E % 4) throw std::runtime_error("ds_rows_from_host: E % 4");
    rows_from_host_k<<<dim3(4, N), 256, 0, s>>>((const float4 *) src, map, (float4 *) dst, E / 4);
}
__global__ void zero_half_k(half * p, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) p[i] = __float2half(0.f);
}
__global__ void add_k(const float * a, const float * b, float * y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = a[i] + b[i];
}
__global__ void add_scaled_rows_k(const float * x, const float * w, float * y, int E) {
    const int t = blockIdx.y;
    const float a = w[t];
    if (a == 0.f) return;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < E; e += gridDim.x * blockDim.x)
        y[(int64_t) t * E + e] += a * x[(int64_t) t * E + e];
}
void ds_add_scaled_rows(const float * x, const float * w, float * y, int T, int E, cudaStream_t s) {
    add_scaled_rows_k<<<dim3((E + 255) / 256, T), 256, 0, s>>>(x, w, y, E);
}
void ds_add(const float * a, const float * b, float * y, size_t n, cudaStream_t s) {
    add_k<<<(unsigned) std::min<size_t>((n + 255) / 256, 4096), 256, 0, s>>>(a, b, y, n);
}
__global__ void hc_mean_k(const float * res, float * out, int64_t ldo, int hc, int E) {
    const int t = blockIdx.y;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < E; e += gridDim.x * blockDim.x) {
        float a = 0.f;
        for (int s = 0; s < hc; ++s) a += res[((int64_t) t * hc + s) * E + e];
        out[(int64_t) t * ldo + e] = a / hc;
    }
}
void ds_hc_mean(const float * res, float * out, int64_t ldo, int T, int hc, int E, cudaStream_t s) {
    hc_mean_k<<<dim3((E + 255) / 256, T), 256, 0, s>>>(res, out, ldo, hc, E);
}
__global__ void hc_mean_ring_k(const float * res, float * ring, int64_t ldo, int hc, int E, const int * pos0, int nslots) {
    const int t = blockIdx.y;
    float * out = ring + (int64_t) ((*pos0 + t) % nslots) * ldo;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < E; e += gridDim.x * blockDim.x) {
        float a = 0.f;
        for (int s = 0; s < hc; ++s) a += res[((int64_t) t * hc + s) * E + e];
        out[e] = a / hc;
    }
}
void ds_hc_mean_ring(const float * res, float * ring, int64_t ldo, int T, int hc, int E, const int * pos0, int nslots, cudaStream_t s) {
    hc_mean_ring_k<<<dim3((E + 255) / 256, T), 256, 0, s>>>(res, ring, ldo, hc, E, pos0, nslots);
}

__global__ void spark_markov_argmax_p1_k(const float * __restrict__ logits, const float * __restrict__ bias, int V,
                                         float * __restrict__ part_val, int32_t * __restrict__ part_idx) {
    constexpr int T = 256;
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int stride = gridDim.x * T;
    float best_v = -1e38f;
    int32_t best_i = 0;
    const int v4 = V & ~3;
    if (bias) {
        for (int i = (blockIdx.x * T + tid) * 4; i < v4; i += stride * 4) {
            const float4 lg = *(const float4 *) (logits + i);
            const float4 bi = *(const float4 *) (bias + i);
            const float s0 = lg.x + bi.x, s1 = lg.y + bi.y, s2 = lg.z + bi.z, s3 = lg.w + bi.w;
            if (s0 > best_v) { best_v = s0; best_i = i; }
            if (s1 > best_v) { best_v = s1; best_i = i + 1; }
            if (s2 > best_v) { best_v = s2; best_i = i + 2; }
            if (s3 > best_v) { best_v = s3; best_i = i + 3; }
        }
        if (blockIdx.x == 0) {
            for (int i = v4 + tid; i < V; i += T) {
                const float s = logits[i] + bias[i];
                if (s > best_v) { best_v = s; best_i = i; }
            }
        }
    } else {
        for (int i = (blockIdx.x * T + tid) * 4; i < v4; i += stride * 4) {
            const float4 lg = *(const float4 *) (logits + i);
            if (lg.x > best_v) { best_v = lg.x; best_i = i; }
            if (lg.y > best_v) { best_v = lg.y; best_i = i + 1; }
            if (lg.z > best_v) { best_v = lg.z; best_i = i + 2; }
            if (lg.w > best_v) { best_v = lg.w; best_i = i + 3; }
        }
        if (blockIdx.x == 0) {
            for (int i = v4 + tid; i < V; i += T) {
                const float s = logits[i];
                if (s > best_v) { best_v = s; best_i = i; }
            }
        }
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[w] = best_v; si[w] = best_i; }
    __syncthreads();
    if (w == 0) {
        best_v = lane < 8 ? sv[lane] : -1e38f;
        best_i = lane < 8 ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { part_val[blockIdx.x] = best_v; part_idx[blockIdx.x] = best_i; }
    }
}

__global__ void spark_markov_argmax_p2_k(const float * __restrict__ part_val, const int32_t * __restrict__ part_idx, int n,
                                         int32_t * __restrict__ out_tok, int32_t * __restrict__ next_id) {
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    float best_v = tid < n ? part_val[tid] : -1e38f;
    int32_t best_i = tid < n ? part_idx[tid] : 0;
#pragma unroll
    for (int off = 16; off; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[w] = best_v; si[w] = best_i; }
    __syncthreads();
    if (w == 0) {
        best_v = lane < 4 ? sv[lane] : -1e38f;
        best_i = lane < 4 ? si[lane] : 0;
#pragma unroll
        for (int off = 2; off; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) {
            if (out_tok) *out_tok = best_i;
            if (next_id) *next_id = best_i;
        }
    }
}

void ds_spark_markov_argmax(const float * logits, const float * bias, int V, int32_t * out_tok, int32_t * next_id,
                            float * part_val, int32_t * part_idx, cudaStream_t s) {
    constexpr int kBlocks = 80;
    spark_markov_argmax_p1_k<<<kBlocks, 256, 0, s>>>(logits, bias, V, part_val, part_idx);
    spark_markov_argmax_p2_k<<<1, 128, 0, s>>>(part_val, part_idx, kBlocks, out_tok, next_id);
}

// Single-block exact double-precision sorted top-K softmax (with optional top_k / min_p / top_p truncation and
// per-step inv_temp <= 0 greedy point-mass support) + draw for CUDA-graphed stochastic DSpark Markov chain.
// out_ids may safely alias ids because all threads load into shared memory before thread 0 writes back.
__global__ void spark_markov_sample_k(const int32_t * __restrict__ ids, const float * __restrict__ vals, int K,
                                      const float * __restrict__ inv_temp_p, const float * __restrict__ u_p,
                                      const DsSparkSampleCfg * __restrict__ cfg, int32_t * __restrict__ out_tok,
                                      int32_t * __restrict__ next_id, int32_t * __restrict__ out_ids,
                                      float * __restrict__ out_probs, int32_t * __restrict__ out_cnt) {
    __shared__ int32_t s_id[64], s_id_s[64];
    __shared__ float s_val[64], s_val_s[64];
    __shared__ double s_exp[64];
    const int tid = threadIdx.x;
    if (tid < K) {
        s_id[tid] = ids[tid];
        s_val[tid] = vals[tid];
    }
    __syncthreads();
    // Exact parallel rank sort descending by (val, -id) so out_ids/out_probs are sorted (argmax at index 0)
    // and match Sampler::finish tie-breaking.
    if (tid < K) {
        const float my_v = s_val[tid];
        const int32_t my_id = s_id[tid];
        int rank = 0;
        for (int j = 0; j < K; ++j) {
            const float vj = s_val[j];
            const int32_t ij = s_id[j];
            if (vj > my_v || (vj == my_v && (ij < my_id || (ij == my_id && j < tid)))) ++rank;
        }
        s_id_s[rank] = my_id;
        s_val_s[rank] = my_v;
    }
    __syncthreads();
    if (tid == 0) {
        const float inv_f = *inv_temp_p;
        if (inv_f <= 0.f) {
            // Greedy point-mass at this step (temp_scale == 0): out_cnt = 0 leaves verifier dist empty.
            const int32_t tok = s_id_s[0];
            if (out_tok) *out_tok = tok;
            if (next_id) *next_id = tok;
            if (out_cnt) *out_cnt = 0;
            for (int j = 0; j < K; ++j) {
                if (out_ids) out_ids[j] = s_id_s[j];
                if (out_probs) out_probs[j] = 0.f;
            }
            return;
        }
        const int32_t cfg_k = cfg ? cfg->top_k : 0;
        const float cfg_top_p = cfg ? cfg->top_p : 1.f;
        const float cfg_min_p = cfg ? cfg->min_p : 0.f;
        const int k_lim = (cfg_k > 0 && cfg_k < K) ? cfg_k : K;
        const double top = (double) s_val_s[0];
        const double inv = (double) inv_f;
        double z = 0.0;
        for (int j = 0; j < k_lim; ++j) {
            const double e = exp(((double) s_val_s[j] - top) * inv);
            s_exp[j] = e;
            z += e;
        }
        const double inv_z = 1.0 / z;
        const double min_p_thr = (double) cfg_min_p * inv_z;
        double cum = 0.0, kept_z = 0.0;
        int cnt = 0;
        for (int j = 0; j < k_lim; ++j) {
            const double p = s_exp[j] * inv_z;
            if (cfg_min_p > 0.f && j > 0 && p < min_p_thr) break;
            kept_z += s_exp[j];
            cum += p;
            cnt = j + 1;
            if (cfg_top_p < 1.f && cum >= (double) cfg_top_p) break;
        }
        if (cnt < 1) { cnt = 1; kept_z = s_exp[0]; }
        const double inv_kept = 1.0 / kept_z;
        for (int j = 0; j < cnt; ++j) {
            if (out_ids) out_ids[j] = s_id_s[j];
            if (out_probs) out_probs[j] = (float) (s_exp[j] * inv_kept);
        }
        for (int j = cnt; j < K; ++j) {
            if (out_ids) out_ids[j] = 0;
            if (out_probs) out_probs[j] = 0.f;
        }
        const double thresh = (double) (*u_p) * kept_z;
        double acc = 0.0;
        int pick = cnt - 1;
        for (int j = 0; j < cnt; ++j) {
            acc += s_exp[j];
            if (acc >= thresh) { pick = j; break; }
        }
        const int32_t tok = s_id_s[pick];
        if (out_tok) *out_tok = tok;
        if (next_id) *next_id = tok;
        if (out_cnt) *out_cnt = cnt;
    }
}

void ds_spark_markov_sample(const int32_t * ids, const float * vals, int K, const float * inv_temp, const float * u,
                            const DsSparkSampleCfg * cfg, int32_t * out_tok, int32_t * next_id,
                            int32_t * out_ids, float * out_probs, int32_t * out_cnt, cudaStream_t s) {
    spark_markov_sample_k<<<1, 64, 0, s>>>(ids, vals, K, inv_temp, u, cfg, out_tok, next_id, out_ids, out_probs, out_cnt);
}

__global__ void spark_gather_ring_k(const float * __restrict__ ring, const int32_t * __restrict__ pos0_p, int nslots,
                                    int64_t cols, float * __restrict__ out) {
    const int i = blockIdx.y;
    const int slot = (*pos0_p + i) % nslots;
    const float * src = ring + (int64_t) slot * cols;
    float * dst = out + (int64_t) i * cols;
    const int64_t c4 = cols >> 2;
    const float4 * s4 = (const float4 *) src;
    float4 * d4 = (float4 *) dst;
    for (int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; j < c4; j += (int64_t) gridDim.x * blockDim.x)
        d4[j] = s4[j];
}

void ds_spark_gather_ring(const float * ring, const int32_t * pos0, int nslots, int m, int64_t cols, float * out,
                          cudaStream_t s) {
    if (m <= 0) return;
    const int bx = (int) std::min<int64_t>((cols / 4 + 255) / 256, 256);
    spark_gather_ring_k<<<dim3(bx, m), 256, 0, s>>>(ring, pos0, nslots, cols, out);
}

__global__ void spark_conf_k(const float * __restrict__ mixed_row, const float * __restrict__ w1_row,
                             const float * __restrict__ conf_w, int E, int RK, float inv_temp,
                             float * __restrict__ out_conf) {
    __shared__ double sm[8];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    double a = 0.0;
    for (int e = tid; e < E; e += 256) a += (double) conf_w[e] * (double) mixed_row[e];
    for (int r = tid; r < RK; r += 256) a += (double) conf_w[E + r] * (double) w1_row[r];
#pragma unroll
    for (int off = 16; off; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
    if (lane == 0) sm[w] = a;
    __syncthreads();
    if (w == 0) {
        double s = lane < 8 ? sm[lane] : 0.0;
#pragma unroll
        for (int off = 4; off; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) {
            const float scaled = fminf(fmaxf((float) s * inv_temp, -60.f), 60.f);
            *out_conf = 1.f / (1.f + expf(-scaled));
        }
    }
}

void ds_spark_conf(const float * mixed_row, const float * w1_row, const float * conf_w, int E, int RK,
                   float * out_conf, cudaStream_t s, float inv_temp) {
    spark_conf_k<<<1, 256, 0, s>>>(mixed_row, w1_row, conf_w, E, RK, inv_temp, out_conf);
}

void ds_zero_half(half * p, size_t n, cudaStream_t s) { zero_half_k<<<(unsigned) std::min<size_t>((n + 255) / 256, 4096), 256, 0, s>>>(p, n); }
__global__ void ring_read_k(const half * ring, int origin, half * kwin, int p_from, int D) {
    const int p = p_from + blockIdx.x;
    const half * src = ring + (int64_t) (p % kDsRing) * D;
    half * dst = kwin + (int64_t) (p - origin) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}
void ds_ring_read(const half * ring, int origin, half * kwin, int p_from, int p_to, int D, cudaStream_t s) {
    if (p_to <= p_from) return;
    ring_read_k<<<p_to - p_from, 256, 0, s>>>(ring, origin, kwin, p_from, D);
}

void ds_copy_rows(const float * x, int64_t ldx, float * y, int64_t ldy, int T, int n, cudaStream_t s) {
    copy_rows_k<<<dim3(min(256, (n + 255) / 256), T), 256, 0, s>>>(x, ldx, y, ldy, n);
}

DsKvXferLayout ds_kv_xfer_layout(int D, int ID, int kv_mode) {
    DsKvXferLayout lay;
    auto push = [&](size_t bytes, size_t & off, size_t & sz) {
        off = lay.row_bytes;
        sz = bytes;
        lay.row_bytes = (lay.row_bytes + bytes + 15) / 16 * 16;
    };
    push((size_t) ID * sizeof(half), lay.off_ikc, lay.ikc_bytes);
    const bool use_bnkv = kv_mode == 4 || kv_mode == 5 || kv_mode == 6;
    const bool use_zh = kv_mode == 5 || kv_mode == 6;
    if (use_bnkv) {
        push((size_t) (D / 2), lay.off_q4, lay.q4_bytes);
        if (use_zh) push(ds_bnkv_qh_row_bytes(kv_mode, D), lay.off_qh, lay.qh_bytes);
        push(2 * sizeof(half), lay.off_sc, lay.sc_bytes);
        if (!use_zh) push((size_t) D * sizeof(half), lay.off_host, lay.host_bytes);
    } else {
        push((size_t) D * sizeof(half), lay.off_ckc, lay.ckc_bytes);
    }
    return lay;
}

template <bool Pack>
__global__ void kv_xfer_rows_k(uint8_t * stage, DsKvXferLayout lay, int slot_base, uint8_t * ikc, uint8_t * ckc,
                               uint8_t * ckc_q4, uint8_t * ckc_qh, uint8_t * ckc_sc, uint8_t * host_ckc,
                               int32_t * cache_tag, int T, int ratio, const int * pos0p) {
    const int pos0 = *pos0p, g = blockIdx.x;
    int j;
    if (ratio == 1) {
        if (g >= T) return;
        j = pos0 + g;
    } else {
        const int first = pos0 + ((ratio - 1 - pos0 % ratio) + ratio) % ratio;
        const int p = first + g * ratio;
        if (p > pos0 + T - 1) return;
        j = p / ratio;
    }
    uint8_t * st_row = stage + (size_t) (slot_base + g) * lay.row_bytes;
    auto xfer = [&](uint8_t * buf, size_t off, size_t bytes) {
        if (!buf || !bytes) return;
        uint32_t * s32 = (uint32_t *) (st_row + off);
        uint32_t * b32 = (uint32_t *) (buf + (size_t) j * bytes);
        const size_t n32 = bytes / 4;
        for (size_t i = threadIdx.x; i < n32; i += blockDim.x) {
            if constexpr (Pack) s32[i] = b32[i];
            else b32[i] = s32[i];
        }
    };
    xfer(ikc, lay.off_ikc, lay.ikc_bytes);
    xfer(ckc, lay.off_ckc, lay.ckc_bytes);
    xfer(ckc_q4, lay.off_q4, lay.q4_bytes);
    xfer(ckc_qh, lay.off_qh, lay.qh_bytes);
    xfer(ckc_sc, lay.off_sc, lay.sc_bytes);
    xfer(host_ckc, lay.off_host, lay.host_bytes);
    if constexpr (!Pack) {
        if (threadIdx.x == 0 && cache_tag) {
            const int s0 = ds_bnkv_set_base(j);
#pragma unroll
            for (int w = 0; w < kDsBnkvCacheWays; ++w)
                if (cache_tag[s0 + w] == j) cache_tag[s0 + w] = -1;
        }
    }
}

void ds_kv_xfer_pack(uint8_t * stage, const DsKvXferLayout & lay, int slot_base, const half * ikc, const half * ckc,
                     const uint8_t * ckc_q4, const uint8_t * ckc_qh, const half * ckc_sc, const half * host_ckc,
                     int T, int ratio, const int * pos0, cudaStream_t s) {
    const int groups = ratio == 1 ? T : (T + ratio - 1) / ratio;
    if (groups <= 0) return;
    kv_xfer_rows_k<true><<<groups, 256, 0, s>>>(stage, lay, slot_base, (uint8_t *) ikc, (uint8_t *) ckc,
                                                (uint8_t *) ckc_q4, (uint8_t *) ckc_qh, (uint8_t *) ckc_sc,
                                                (uint8_t *) host_ckc, nullptr, T, ratio, pos0);
}

void ds_kv_xfer_unpack(const uint8_t * stage, const DsKvXferLayout & lay, int slot_base, half * ikc, half * ckc,
                       uint8_t * ckc_q4, uint8_t * ckc_qh, half * ckc_sc, half * host_ckc, int32_t * cache_tag,
                       int T, int ratio, const int * pos0, cudaStream_t s) {
    const int groups = ratio == 1 ? T : (T + ratio - 1) / ratio;
    if (groups <= 0) return;
    kv_xfer_rows_k<false><<<groups, 256, 0, s>>>((uint8_t *) stage, lay, slot_base, (uint8_t *) ikc, (uint8_t *) ckc,
                                                 ckc_q4, ckc_qh, (uint8_t *) ckc_sc, (uint8_t *) host_ckc, cache_tag,
                                                 T, ratio, pos0);
}

}  // namespace bnk
