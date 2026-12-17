// Mistral 5 Nano's sparse attention (DSA): the lightning indexer's scores, each query's top-k keys, and MQA over
// them (16 query heads, one K/V head of 256, fp16 cache). Used once a query can see more keys than top-k; below
// that every key is selected and the dense kernels (dense/dense_attn) run instead. docs/NEMOCHONK.md.
#include "chonk/chonk_ops.h"

#include <cfloat>
#include <cstdio>
#include <stdexcept>

#include "kernels/gemv.h"

namespace bnk {

namespace {

__device__ __forceinline__ float wsum_(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax_(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// y[r] = layer_norm(x[r]) * w + b (rows of n, stride ldx / ldy)
__global__ void k_layernorm(const float * x, int64_t ldx, const float * w, const float * b, float * y, int64_t ldy, int n,
                            float eps) {
    const int r = blockIdx.x;
    const float * xr = x + (int64_t) r * ldx;
    __shared__ float red[2][32];
    float s = 0.f, ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        s += v;
        ss += v * v;
    }
    s = wsum_(s);
    ss = wsum_(ss);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) { red[0][wp] = s; red[1][wp] = ss; }
    __syncthreads();
    s = lane < nw ? red[0][lane] : 0.f;
    ss = lane < nw ? red[1][lane] : 0.f;
    s = wsum_(s);
    ss = wsum_(ss);
    const float mean = s / n, var = fmaxf(ss / n - mean * mean, 0.f), inv = rsqrtf(var + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[(int64_t) r * ldy + i] = (xr[i] - mean) * inv * w[i] + b[i];
}

__global__ void k_store_h(const float * x, int64_t ldx, half * dst, const int * pos0_dev, int pos0, int D) {
    const int t = blockIdx.x;
    const int p = (pos0_dev ? *pos0_dev : pos0) + t;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[(int64_t) p * D + d] = __float2half_rn(x[(int64_t) t * ldx + d]);
}

// score[t][s] = sum_h w[t][h] relu(q[t][h] . k[s]) for keys s < n_keys(t) = pos0 + t + 1 (the rest -inf), rows of
// stride ld. Block: 256 keys (a thread each) x up to QB queries (their q in shared memory).
template <int QB>
__global__ void __launch_bounds__(256) k_idx_scores(const float * q, const float * w, float wscale, const half * K, int T,
                                                    int H, int D, int pos0, float * score, int64_t ld) {
    extern __shared__ float qs[];   // [QB][H * D], then w [QB][H]
    float * ws = qs + QB * H * D;
    const int t0 = blockIdx.y * QB, nq = min(QB, T - t0);
    for (int i = threadIdx.x; i < nq * H * D; i += blockDim.x) qs[i] = q[(int64_t) t0 * H * D + i];
    for (int i = threadIdx.x; i < nq * H; i += blockDim.x) ws[i] = w[(int64_t) t0 * H + i] * wscale;
    __syncthreads();
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int last = pos0 + t0 + nq;   // keys any of the block's queries may see (exclusive)
    if (s >= last) {
        for (int i = 0; i < nq; ++i)
            if (s < pos0 + T) score[(int64_t) (t0 + i) * ld + s] = -FLT_MAX;
        return;
    }
    float acc[QB][4];
#pragma unroll
    for (int i = 0; i < QB; ++i)
#pragma unroll
        for (int h = 0; h < 4; ++h) acc[i][h] = 0.f;
    const half2 * kr = (const half2 *) (K + (int64_t) s * D);
    for (int d2 = 0; d2 < D / 2; ++d2) {
        const float2 kv = __half22float2(kr[d2]);
#pragma unroll
        for (int i = 0; i < QB; ++i) {
            if (i >= nq) break;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                if (h >= H) break;
                const float * qq = qs + (i * H + h) * D + 2 * d2;
                acc[i][h] += qq[0] * kv.x + qq[1] * kv.y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < QB; ++i) {
        if (i >= nq) break;
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h)
            if (h < H) sc += ws[i * H + h] * fmaxf(acc[i][h], 0.f);
        score[(int64_t) (t0 + i) * ld + s] = s <= pos0 + t0 + i ? sc : -FLT_MAX;
    }
}

__device__ __forceinline__ uint32_t ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// one block per row: the K largest of the row's n valid scores (ties: the lower index), by radix select on the
// order-preserving bits (4 passes of 8), then a compaction; rows with n <= K take every valid key. idx [T][K]
// (unused entries -1), cnt[t] the number taken.
__global__ void __launch_bounds__(1024) k_topk(const float * score, int64_t ld, int pos0, int K, int32_t * idx, int * cnt) {
    const int t = blockIdx.x;
    const int n = pos0 + t + 1;
    const float * row = score + (int64_t) t * ld;
    int32_t * out = idx + (int64_t) t * K;
    __shared__ int hist[256];
    __shared__ uint32_t prefix_s;
    __shared__ int need_s, above_s, eq_taken_s;
    if (n <= K) {
        for (int i = threadIdx.x; i < K; i += blockDim.x) out[i] = i < n ? i : -1;
        if (threadIdx.x == 0) cnt[t] = n;
        return;
    }
    if (threadIdx.x == 0) { prefix_s = 0; need_s = K; }
    __syncthreads();
    uint32_t mask = 0;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const uint32_t pre = prefix_s;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t v = ord(row[i]);
            if ((v & mask) == pre) atomicAdd(&hist[(v >> shift) & 0xFF], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int need = need_s, b = 255;
            for (; b > 0; --b) {   // the bucket holding the need-th largest
                if (hist[b] >= need) break;
                need -= hist[b];
            }
            prefix_s = pre | ((uint32_t) b << shift);
            need_s = need;
        }
        __syncthreads();
        mask |= 0xFFu << shift;
    }
    // prefix_s: the K-th largest value; take every value above it and the first need_s equal to it
    const uint32_t thr = prefix_s;
    const int need_eq = need_s;
    if (threadIdx.x == 0) { above_s = 0; eq_taken_s = 0; }
    __syncthreads();
    // above: any order; equal ones: the lowest indices (a serial pass over the equal ones keeps it deterministic)
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const uint32_t v = ord(row[i]);
        if (v > thr) out[atomicAdd(&above_s, 1)] = i;
    }
    __syncthreads();
    // the equal ones in index order: a block-wide scan over chunks of blockDim (ballots within warps, warp totals
    // through shared memory) until need_eq are taken
    __shared__ int wtot[32];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int above = above_s;
    for (int c0 = 0; c0 < n; c0 += blockDim.x) {
        const int base = eq_taken_s;   // read by all before anyone updates it (the syncs below)
        if (base >= need_eq) break;
        const int i = c0 + threadIdx.x;
        const bool eq = i < n && ord(row[i]) == thr;
        const unsigned bal = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) wtot[wp] = __popc(bal);
        __syncthreads();
        int before = __popc(bal & ((1u << lane) - 1u));
        for (int w2 = 0; w2 < wp; ++w2) before += wtot[w2];
        if (eq && base + before < need_eq) out[above + base + before] = i;
        __syncthreads();
        if (threadIdx.x == 0) {
            int tot = 0;
            for (int w2 = 0; w2 < nw; ++w2) tot += wtot[w2];
            eq_taken_s = min(need_eq, base + tot);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int k = above + eq_taken_s;
        cnt[t] = k;
        for (; k < K; ++k) out[k] = -1;
    }
}

// MQA over each query's selected keys: block (query t, split), one warp per query head (H <= 16), keys in tiles of
// 32 (K transposed and V in shared memory, fp16), the online softmax per warp. nsplit > 1: partial (m, l, o) into
// part, combined by k_sparse_combine.
constexpr int kD = 256, kTile = 32;
__global__ void __launch_bounds__(512) k_sparse_attn(const float * q, const half * Kc, const half * Vc, const int32_t * idx,
                                                     const int * cnt, int Ksel, int H, float scale, float * out,
                                                     float * part, int nsplit) {
    __shared__ __align__(16) half kt[kD][kTile + 2];
    __shared__ __align__(16) half vt[kTile][kD];
    __shared__ int ks[kTile];
    const int t = blockIdx.x, split = blockIdx.y;
    const int lane = threadIdx.x & 31, h = threadIdx.x >> 5;
    const int n = cnt[t];
    const int per = ((n + nsplit - 1) / nsplit + kTile - 1) / kTile * kTile;
    const int k0 = split * per, k1 = min(n, k0 + per);
    // q: each lane 8 of the head's 256 dims, scaled (log2e: exp2)
    float qv[8];
    const float sc2 = scale * 1.4426950408889634f;
    if (h < H) {
        const float * qr = q + ((int64_t) t * H + h) * kD + lane * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) qv[i] = qr[i] * sc2;
    }
    float m = -FLT_MAX, l = 0.f, o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = 0.f;
    const int32_t * sel = idx + (int64_t) t * Ksel;
    for (int base = k0; base < k1; base += kTile) {
        const int nk = min(kTile, k1 - base);
        __syncthreads();
        if (threadIdx.x < kTile) ks[threadIdx.x] = threadIdx.x < nk ? sel[base + threadIdx.x] : -1;
        __syncthreads();
        for (int i = threadIdx.x; i < kTile * (kD / 8); i += blockDim.x) {   // 8 halves per thread
            const int key = i / (kD / 8), c8 = (i % (kD / 8)) * 8;
            const int s = ks[key];
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (s >= 0) {
                kv = *(const uint4 *) (Kc + (int64_t) s * kD + c8);
                vv = *(const uint4 *) (Vc + (int64_t) s * kD + c8);
            }
            const half * kh = (const half *) &kv;
#pragma unroll
            for (int j = 0; j < 8; ++j) kt[c8 + j][key] = kh[j];
            *(uint4 *) &vt[key][c8] = vv;
        }
        __syncthreads();
        if (h >= H) continue;
        // lane = key: q . k over the 256 dims (q from the lanes by shuffles)
        float sco = 0.f;
#pragma unroll 4
        for (int src = 0; src < 32; ++src) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qq = __shfl_sync(0xffffffffu, qv[i], src);
                sco += qq * __half2float(kt[src * 8 + i][lane]);
            }
        }
        if (lane >= nk) sco = -FLT_MAX;
        const float mt = wmax_(sco);
        const float mn = fmaxf(m, mt);
        const float corr = exp2f(m - mn);
        const float p = lane < nk ? exp2f(sco - mn) : 0.f;
        l = l * corr + wsum_(p);
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] *= corr;
        for (int key = 0; key < nk; ++key) {
            const float pk = __shfl_sync(0xffffffffu, p, key);
            const half * vr = &vt[key][lane * 8];
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] += pk * __half2float(vr[i]);
        }
        m = mn;
    }
    if (h >= H) return;
    if (nsplit == 1) {
        const float inv = l > 0.f ? 1.f / l : 0.f;
        float * orow = out + ((int64_t) t * H + h) * kD + lane * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) orow[i] = o[i] * inv;
    } else {
        float * pr = part + (((int64_t) split * gridDim.x + t) * H + h) * (kD + 2);
#pragma unroll
        for (int i = 0; i < 8; ++i) pr[lane * 8 + i] = o[i];
        if (lane == 0) { pr[kD] = m; pr[kD + 1] = l; }
    }
}

__global__ void k_sparse_combine(const float * part, int T, int H, int nsplit, float * out) {
    const int th = blockIdx.x, d = threadIdx.x;
    float M = -FLT_MAX;
    for (int s = 0; s < nsplit; ++s) {
        const float * pr = part + ((int64_t) s * T * H + th) * (kD + 2);
        if (pr[kD + 1] > 0.f) M = fmaxf(M, pr[kD]);
    }
    float L = 0.f, o = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float * pr = part + ((int64_t) s * T * H + th) * (kD + 2);
        if (pr[kD + 1] == 0.f) continue;
        const float c = exp2f(pr[kD] - M);
        L += pr[kD + 1] * c;
        o += pr[d] * c;
    }
    out[(int64_t) th * kD + d] = L > 0.f ? o / L : 0.f;
}

}  // namespace

void chonk_layernorm(const float * x, int64_t ldx, const float * w, const float * b, float * y, int64_t ldy, int rows, int n,
                     float eps, cudaStream_t s) {
    if (rows <= 0) return;
    k_layernorm<<<rows, 256, 0, s>>>(x, ldx, w, b, y, ldy, n, eps);
    check_launch("chonk_layernorm");
}

void chonk_store_h(const float * x, int64_t ldx, half * dst, const int * pos0_dev, int pos0, int T, int D, cudaStream_t s) {
    if (T <= 0) return;
    k_store_h<<<T, 128, 0, s>>>(x, ldx, dst, pos0_dev, pos0, D);
    check_launch("chonk_store_h");
}

void chonk_dsa_select(const float * q, const float * w, float wscale, const half * IK, int T, int H, int D, int pos0, int topk,
                      float * score, int64_t ld, int32_t * idx, int * cnt, cudaStream_t s) {
    if (T <= 0) return;
    if (H > 4 || D % 2) throw std::runtime_error("chonk_dsa_select: at most 4 indexer heads");
    constexpr int QB = 4;
    const int n_keys = pos0 + T;
    const size_t sh = (size_t) QB * H * D * 4 + (size_t) QB * H * 4;
    k_idx_scores<QB><<<dim3((n_keys + 255) / 256, (T + QB - 1) / QB), 256, sh, s>>>(q, w, wscale, IK, T, H, D, pos0, score, ld);
    k_topk<<<T, 1024, 0, s>>>(score, ld, pos0, topk, idx, cnt);
    check_launch("chonk_dsa_select");
}

size_t chonk_sparse_attn_scratch_floats(int T, int H, int nsplit) { return (size_t) nsplit * T * H * (kD + 2); }

void chonk_sparse_attn(const float * q, const half * K, const half * V, const int32_t * idx, const int * cnt, int Ksel,
                       int T, int H, int D, float scale, float * out, float * scratch, int nsplit, cudaStream_t s) {
    if (T <= 0) return;
    if (D != kD || H > 16) throw std::runtime_error("chonk_sparse_attn: head dim 256, at most 16 heads");
    k_sparse_attn<<<dim3(T, nsplit), 32 * H, 0, s>>>(q, K, V, idx, cnt, Ksel, H, scale, out, scratch, nsplit);
    if (nsplit > 1) k_sparse_combine<<<T * H, kD, 0, s>>>(scratch, T, H, nsplit, out);
    check_launch("chonk_sparse_attn");
}

}  // namespace bnk
