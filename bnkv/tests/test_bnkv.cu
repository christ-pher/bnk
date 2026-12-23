// Standalone verification suite for bnkv (Dual-Regime Exact Attention / Rotated Exact-Cache WHT-4b):
//   1. RHT-128 & RHT-256 exact self-inverse orthogonality
//   2. End-to-end Rotated Exact-Cache dense accuracy on 32K context (D=128 & D=256), warm + cold-miss + refill
//   3. End-to-end Rotated Exact-Cache sparse accuracy on 32K context (G=8 QSA & G=16 DSA), warm + cold-miss + refill
//   4. CUDA Graph capture & replay verification + latency benchmark
#include "bnkv.h"
#include "bnkv.cuh"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x)                                                               \
    do {                                                                       \
        cudaError_t _e = (x);                                                  \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(_e), __LINE__); \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

template <int E>
__global__ void wht_rt_k(const float * in, float * out) {
    float v[E];
    const int lane = threadIdx.x & 31;
    for (int i = 0; i < E; ++i) v[i] = in[lane * E + i];
    bnkv::rht_fwd<E>(v);
    bnkv::rht_inv<E>(v);
    for (int i = 0; i < E; ++i) out[lane * E + i] = v[i];
}

template <int E>
__global__ void ref_fp16_k(const float * q, const half * kc, const half * vc, float * out, int T, int H, int Hkv,
                           int pos0, float scale) {
    constexpr int D = 32 * E;
    const int h = blockIdx.x, t = blockIdx.y;
    const int hk = h / (H / Hkv);
    const int lane = threadIdx.x & 31;
    const int qpos = pos0 + t;
    float qv[E], acc[E];
    for (int i = 0; i < E; ++i) { qv[i] = q[((int64_t) t * H + h) * D + lane * E + i]; acc[i] = 0.f; }
    float m = -FLT_MAX, l = 0.f;
    for (int p = 0; p <= qpos; ++p) {
        const int64_t row = (int64_t) p * Hkv + hk;
        float dot = 0.f;
        for (int i = 0; i < E; ++i) dot += qv[i] * __half2float(kc[row * D + lane * E + i]);
        const float s = bnkv::wsum(dot) * scale;
        const float mn = fmaxf(m, s);
        const float c = (m == -FLT_MAX) ? 0.f : __expf(m - mn);
        const float pr = __expf(s - mn);
        l = l * c + pr;
        for (int i = 0; i < E; ++i) acc[i] = acc[i] * c + pr * __half2float(vc[row * D + lane * E + i]);
        m = mn;
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    for (int i = 0; i < E; ++i) out[((int64_t) t * H + h) * D + lane * E + i] = acc[i] * inv;
}

static bool test_rht() {
    for (int D : {128, 256}) {
        std::vector<float> hin(D), hout(D);
        for (int i = 0; i < D; ++i) hin[i] = sinf(i * 1.13f) * 4.2f - cosf(i * 0.29f);
        float * din, * dout;
        CHECK(cudaMalloc(&din, D * 4));
        CHECK(cudaMalloc(&dout, D * 4));
        CHECK(cudaMemcpy(din, hin.data(), D * 4, cudaMemcpyHostToDevice));
        if (D == 128) wht_rt_k<4><<<1, 32>>>(din, dout);
        else wht_rt_k<8><<<1, 32>>>(din, dout);
        CHECK(cudaMemcpy(hout.data(), dout, D * 4, cudaMemcpyDeviceToHost));
        cudaFree(din); cudaFree(dout);
        float mx = 0.f;
        for (int i = 0; i < D; ++i) mx = fmaxf(mx, fabsf(hin[i] - hout[i]));
        printf("[RHT D=%d] max roundtrip err = %.3e %s\n", D, mx, mx < 1e-5f ? "PASS" : "FAIL");
        if (mx >= 1e-5f) return false;
    }
    return true;
}

static bool test_attention(int D, int H, int Hkv, int N, int T) {
    const float scale = 1.f / sqrtf((float) D);
    const int pos0 = N - T;

    bnkv::LayerBuf lb;
    CHECK(cudaMalloc(&lb.k_q4, (size_t) N * Hkv * (D / 2)));
    CHECK(cudaMalloc(&lb.v_q4, (size_t) N * Hkv * (D / 2)));
    CHECK(cudaMalloc(&lb.k_sc, (size_t) N * Hkv * sizeof(half)));
    CHECK(cudaMalloc(&lb.v_sc, (size_t) N * Hkv * sizeof(half)));
    CHECK(cudaMalloc(&lb.mu_k, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.mu_v, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.cache_k, (size_t) Hkv * bnkv::kCacheCap * D * sizeof(half)));
    CHECK(cudaMalloc(&lb.cache_v, (size_t) Hkv * bnkv::kCacheCap * D * sizeof(half)));
    CHECK(cudaMalloc(&lb.cache_tag, (size_t) Hkv * bnkv::kCacheCap * sizeof(int32_t)));
    CHECK(cudaMalloc(&lb.cache_stamp, (size_t) Hkv * bnkv::kCacheCap * sizeof(uint32_t)));
    CHECK(cudaHostAlloc(&lb.host_k, (size_t) N * Hkv * D * sizeof(half), cudaHostAllocMapped | cudaHostAllocPortable));
    CHECK(cudaHostAlloc(&lb.host_v, (size_t) N * Hkv * D * sizeof(half), cudaHostAllocMapped | cudaHostAllocPortable));

    half * d_ref_k, * d_ref_v;
    float * d_q, * d_o, * d_oref;
    int * d_pos;
    void * sc_buf;
    CHECK(cudaMalloc(&d_ref_k, (size_t) N * Hkv * D * sizeof(half)));
    CHECK(cudaMalloc(&d_ref_v, (size_t) N * Hkv * D * sizeof(half)));
    CHECK(cudaMalloc(&d_q, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_o, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_oref, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_pos, sizeof(int)));
    const size_t sc_b = bnkv::scratch_bytes(T, H, Hkv, D, N);
    CHECK(cudaMalloc(&sc_buf, sc_b));
    CHECK(cudaMemset(sc_buf, 0, sc_b));
    bnkv::Scratch sc;
    bnkv::scratch_bind(sc, sc_buf, T, H, Hkv, D, N);

    uint32_t rng = 42u + (uint32_t) D;
    auto randf = [&]() { rng = rng * 1664525u + 1013904223u; return ((float) (rng >> 8) / 16777216.f) * 2.f - 1.f; };
    std::vector<float> mean_k(D), mean_v(D), hq((size_t) T * H * D);
    for (int d = 0; d < D; ++d) { mean_k[d] = randf() * 1.5f; mean_v[d] = randf() * 0.8f; }
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = randf() * 1.1f;

    for (int p = 0; p < N; ++p) {
        for (int hk = 0; hk < Hkv; ++hk) {
            const int64_t row = (int64_t) p * Hkv + hk;
            for (int d = 0; d < D; ++d) {
                lb.host_k[row * D + d] = __float2half(mean_k[d] + randf() * 0.5f);
                lb.host_v[row * D + d] = __float2half(mean_v[d] + randf() * 0.5f);
            }
        }
    }
    for (int j = 0; j < 32; ++j) {
        const int p = 500 + j * ((N - 1000) / 32);
        const int h_tgt = j % H;
        const int hk = h_tgt / (H / Hkv);
        const int64_t row = (int64_t) p * Hkv + hk;
        for (int d = 0; d < D; ++d) {
            lb.host_k[row * D + d] = __float2half(hq[h_tgt * D + d] * 2.2f);
            lb.host_v[row * D + d] = __float2half(sinf((float) (j * D + d)) * 3.0f);
        }
    }
    CHECK(cudaMemcpy(d_ref_k, lb.host_k, (size_t) N * Hkv * D * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_ref_v, lb.host_v, (size_t) N * Hkv * D * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice));

    bnkv::layer_reset(lb, Hkv, D);
    bnkv::freeze_mean_and_repack(lb, Hkv, D, bnkv::kSinks, bnkv::kMeanWarmup, N);

    // Capture CUDA graph & replay
    cudaStream_t cap_st;
    CHECK(cudaStreamCreate(&cap_st));
    CHECK(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeGlobal));
    bnkv::attn_decode(d_q, lb, nullptr, d_o, T, H, Hkv, D, d_pos, 0, scale, sc, 1e-3f, cap_st);
    cudaGraph_t g = nullptr;
    CHECK(cudaStreamEndCapture(cap_st, &g));
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    cudaGraphDestroy(g);
    cudaStreamDestroy(cap_st);

    if (D == 128) ref_fp16_k<4><<<dim3(H, T), 32>>>(d_q, d_ref_k, d_ref_v, d_oref, T, H, Hkv, pos0, scale);
    else ref_fp16_k<8><<<dim3(H, T), 32>>>(d_q, d_ref_k, d_ref_v, d_oref, T, H, Hkv, pos0, scale);
    std::vector<float> ho((size_t) T * H * D), hr((size_t) T * H * D);
    CHECK(cudaMemcpy(hr.data(), d_oref, hr.size() * 4, cudaMemcpyDeviceToHost));

    auto eval_step = [&](double & rl2, double & cos_out) {
        CHECK(cudaGraphLaunch(exec, nullptr));
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(ho.data(), d_o, ho.size() * 4, cudaMemcpyDeviceToHost));
        double num = 0, den = 0, dot = 0, an = 0, bn = 0;
        for (size_t i = 0; i < ho.size(); ++i) {
            const double a = ho[i], b = hr[i];
            num += (a - b) * (a - b); den += b * b;
            dot += a * b; an += a * a; bn += b * b;
        }
        rl2 = sqrt(num / (den + 1e-12));
        cos_out = dot / (sqrt(an * bn) + 1e-12);
    };

    // Cold step (cache wiped) -> promotes needles -> warm refill step!
    bnkv::cache_reset(lb, Hkv);
    double rl2_cold = 0, cos_cold = 0, rl2_warm = 0, cos_warm = 0;
    eval_step(rl2_cold, cos_cold);
    eval_step(rl2_warm, cos_warm);

    const double ratio = (double) (4 * D) / (double) (D + 4);
    cudaEvent_t e0, e1;
    CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 5; ++i) CHECK(cudaGraphLaunch(exec, nullptr));
    CHECK(cudaEventRecord(e0));
    for (int i = 0; i < 30; ++i) CHECK(cudaGraphLaunch(exec, nullptr));
    CHECK(cudaEventRecord(e1));
    CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CHECK(cudaEventElapsedTime(&ms, e0, e1));

    const bool ok = (rl2_cold < 0.005 && rl2_warm < 0.003 && cos_warm > 0.99999);
    printf("[bnkv dense D=%d H=%d/%d N=%d T=%d] VRAM=%.2fx | cold L2=%.6f | warm L2=%.6f | cos=%.6f | time=%.1f us | %s\n",
           D, H, Hkv, N, T, ratio, rl2_cold, rl2_warm, cos_warm, (ms / 30.f) * 1000.f, ok ? "PASS" : "FAIL");

    cudaGraphExecDestroy(exec);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(lb.k_q4); cudaFree(lb.v_q4); cudaFree(lb.k_sc); cudaFree(lb.v_sc);
    cudaFree(lb.mu_k); cudaFree(lb.mu_v); cudaFree(lb.cache_k); cudaFree(lb.cache_v);
    cudaFree(lb.cache_tag); cudaFree(lb.cache_stamp);
    cudaFreeHost(lb.host_k); cudaFreeHost(lb.host_v);
    cudaFree(d_ref_k); cudaFree(d_ref_v); cudaFree(d_q); cudaFree(d_o); cudaFree(d_oref);
    cudaFree(d_pos); cudaFree(sc_buf);
    return ok;
}

template <int E>
__global__ void ref_sparse_fp16_k(const float * q, const half * kc, const half * vc, const int32_t * sel,
                                  const int32_t * n_sel, float * out, int T, int H, int Hkv, int ratio, int top_blocks,
                                  bool has_tail, int pos0, float scale) {
    constexpr int D = 32 * E;
    const int h = blockIdx.x, t = blockIdx.y;
    const int hk = h / (H / Hkv);
    const int lane = threadIdx.x & 31;
    const int qpos = pos0 + t;
    const int ns = n_sel[t];
    const int tail_start = has_tail ? ((qpos + 1) / ratio * ratio) : (qpos + 1);
    const int n_keys = (ns == 0) ? (qpos + 1) : (ns * ratio + (has_tail ? (qpos + 1 - tail_start) : 0));
    const int32_t * sl = sel + (int64_t) t * top_blocks;
    float qv[E], acc[E];
    for (int i = 0; i < E; ++i) { qv[i] = q[((int64_t) t * H + h) * D + lane * E + i]; acc[i] = 0.f; }
    float m = -FLT_MAX, l = 0.f;
    for (int idx = 0; idx < n_keys; ++idx) {
        int p = idx;
        if (ns > 0) {
            if (!has_tail) p = sl[idx];
            else if (idx < ns * ratio) p = sl[idx / ratio] * ratio + (idx % ratio);
            else p = tail_start + (idx - ns * ratio);
        }
        const int64_t row = (int64_t) p * Hkv + hk;
        float dot = 0.f;
        for (int i = 0; i < E; ++i) dot += qv[i] * __half2float(kc[row * D + lane * E + i]);
        const float s = bnkv::wsum(dot) * scale;
        const float mn = fmaxf(m, s);
        const float c = (m == -FLT_MAX) ? 0.f : __expf(m - mn);
        const float pr = __expf(s - mn);
        l = l * c + pr;
        for (int i = 0; i < E; ++i) acc[i] = acc[i] * c + pr * __half2float(vc[row * D + lane * E + i]);
        m = mn;
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    for (int i = 0; i < E; ++i) out[((int64_t) t * H + h) * D + lane * E + i] = acc[i] * inv;
}

static bool test_sparse(int D, int H, int Hkv, int N, int T, int ratio, int top_blocks, bool has_tail) {
    const float scale = 1.f / sqrtf((float) D);
    const int pos0 = N - T;

    bnkv::LayerBuf lb;
    CHECK(cudaMalloc(&lb.k_q4, (size_t) N * Hkv * (D / 2)));
    CHECK(cudaMalloc(&lb.v_q4, (size_t) N * Hkv * (D / 2)));
    CHECK(cudaMalloc(&lb.k_sc, (size_t) N * Hkv * sizeof(half)));
    CHECK(cudaMalloc(&lb.v_sc, (size_t) N * Hkv * sizeof(half)));
    CHECK(cudaMalloc(&lb.mu_k, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.mu_v, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.cache_k, (size_t) Hkv * bnkv::kCacheCap * D * sizeof(half)));
    CHECK(cudaMalloc(&lb.cache_v, (size_t) Hkv * bnkv::kCacheCap * D * sizeof(half)));
    CHECK(cudaMalloc(&lb.cache_tag, (size_t) Hkv * bnkv::kCacheCap * sizeof(int32_t)));
    CHECK(cudaMalloc(&lb.cache_stamp, (size_t) Hkv * bnkv::kCacheCap * sizeof(uint32_t)));
    CHECK(cudaHostAlloc(&lb.host_k, (size_t) N * Hkv * D * sizeof(half), cudaHostAllocMapped | cudaHostAllocPortable));
    CHECK(cudaHostAlloc(&lb.host_v, (size_t) N * Hkv * D * sizeof(half), cudaHostAllocMapped | cudaHostAllocPortable));

    half * d_ref_k, * d_ref_v;
    float * d_q, * d_o, * d_oref;
    int * d_pos;
    int32_t * d_sel, * d_nsel;
    void * sc_buf;
    CHECK(cudaMalloc(&d_ref_k, (size_t) N * Hkv * D * sizeof(half)));
    CHECK(cudaMalloc(&d_ref_v, (size_t) N * Hkv * D * sizeof(half)));
    CHECK(cudaMalloc(&d_q, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_o, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_oref, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_pos, sizeof(int)));
    CHECK(cudaMalloc(&d_sel, (size_t) T * top_blocks * sizeof(int32_t)));
    CHECK(cudaMalloc(&d_nsel, (size_t) T * sizeof(int32_t)));
    const size_t sc_b = bnkv::scratch_bytes(T, H, Hkv, D, N);
    CHECK(cudaMalloc(&sc_buf, sc_b));
    CHECK(cudaMemset(sc_buf, 0, sc_b));
    bnkv::Scratch sc;
    bnkv::scratch_bind(sc, sc_buf, T, H, Hkv, D, N);

    uint32_t rng = 1337u + (uint32_t) (H / Hkv);
    auto randf = [&]() { rng = rng * 1664525u + 1013904223u; return ((float) (rng >> 8) / 16777216.f) * 2.f - 1.f; };
    std::vector<float> mean_k(D), mean_v(D), hq((size_t) T * H * D);
    for (int d = 0; d < D; ++d) { mean_k[d] = randf() * 1.2f; mean_v[d] = randf() * 0.7f; }
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = randf() * 1.1f;

    for (int p = 0; p < N; ++p) {
        for (int hk = 0; hk < Hkv; ++hk) {
            const int64_t row = (int64_t) p * Hkv + hk;
            for (int d = 0; d < D; ++d) {
                lb.host_k[row * D + d] = __float2half(mean_k[d] + randf() * 0.5f);
                lb.host_v[row * D + d] = __float2half(mean_v[d] + randf() * 0.5f);
            }
        }
    }

    std::vector<int32_t> hsel((size_t) T * top_blocks), hnsel(T, top_blocks);
    const int n_blocks = (pos0 / ratio) - 1;
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < top_blocks; ++b) {
            hsel[(size_t) t * top_blocks + b] = (b * (n_blocks / top_blocks)) % n_blocks;
        }
    }
    for (int j = 0; j < 16; ++j) {
        const int b = hsel[j * (top_blocks / 16)];
        const int p = has_tail ? (b * ratio + (j % ratio)) : b;
        const int h_tgt = j % H;
        const int hk = h_tgt / (H / Hkv);
        const int64_t row = (int64_t) p * Hkv + hk;
        for (int d = 0; d < D; ++d) {
            lb.host_k[row * D + d] = __float2half(hq[h_tgt * D + d] * 2.1f);
            lb.host_v[row * D + d] = __float2half(cosf((float) (j * D + d)) * 2.5f);
        }
    }

    CHECK(cudaMemcpy(d_ref_k, lb.host_k, (size_t) N * Hkv * D * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_ref_v, lb.host_v, (size_t) N * Hkv * D * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_sel, hsel.data(), hsel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_nsel, hnsel.data(), hnsel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    bnkv::layer_reset(lb, Hkv, D);
    bnkv::freeze_mean_and_repack(lb, Hkv, D, bnkv::kSinks, bnkv::kMeanWarmup, N);

    ref_sparse_fp16_k<8><<<dim3(H, T), 32>>>(d_q, d_ref_k, d_ref_v, d_sel, d_nsel, d_oref, T, H, Hkv, ratio, top_blocks,
                                             has_tail, pos0, scale);
    std::vector<float> ho((size_t) T * H * D), hr((size_t) T * H * D);
    CHECK(cudaMemcpy(hr.data(), d_oref, hr.size() * 4, cudaMemcpyDeviceToHost));

    auto eval_step = [&](double & rl2, double & cos_out) {
        bnkv::sparse_decode(d_q, lb, nullptr, d_sel, d_nsel, d_o, T, H, Hkv, D, ratio, top_blocks, has_tail, d_pos, 0,
                            scale, sc, 1e-3f);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(ho.data(), d_o, ho.size() * 4, cudaMemcpyDeviceToHost));
        double num = 0, den = 0, dot = 0, an = 0, bn = 0;
        for (size_t i = 0; i < ho.size(); ++i) {
            const double a = ho[i], b = hr[i];
            num += (a - b) * (a - b); den += b * b;
            dot += a * b; an += a * a; bn += b * b;
        }
        rl2 = sqrt(num / (den + 1e-12));
        cos_out = dot / (sqrt(an * bn) + 1e-12);
    };

    bnkv::cache_reset(lb, Hkv);
    double rl2_cold = 0, cos_cold = 0, rl2_warm = 0, cos_warm = 0;
    eval_step(rl2_cold, cos_cold);
    eval_step(rl2_warm, cos_warm);

    const bool ok = (rl2_cold < 0.005 && rl2_warm < 0.003 && cos_warm > 0.99999);
    printf("[bnkv sparse D=%d H=%d/%d ratio=%d blocks=%d tail=%d T=%d] cold L2=%.6f | warm L2=%.6f | cos=%.6f | %s\n",
           D, H, Hkv, ratio, top_blocks, has_tail ? 1 : 0, T, rl2_cold, rl2_warm, cos_warm, ok ? "PASS" : "FAIL");

    cudaFree(lb.k_q4); cudaFree(lb.v_q4); cudaFree(lb.k_sc); cudaFree(lb.v_sc);
    cudaFree(lb.mu_k); cudaFree(lb.mu_v); cudaFree(lb.cache_k); cudaFree(lb.cache_v);
    cudaFree(lb.cache_tag); cudaFree(lb.cache_stamp);
    cudaFreeHost(lb.host_k); cudaFreeHost(lb.host_v);
    cudaFree(d_ref_k); cudaFree(d_ref_v); cudaFree(d_q); cudaFree(d_o); cudaFree(d_oref);
    cudaFree(d_pos); cudaFree(d_sel); cudaFree(d_nsel); cudaFree(sc_buf);
    return ok;
}

static bool test_zero_host_dense(int D, int H, int Hkv, int N, int T, int fmt) {
    const float scale = 1.f / sqrtf((float) D);
    const int pos0 = N - T;
    const int k_mode = (fmt == bnkv::FMT_E8_64) ? 64 : 45;
    const int v_mode = (fmt == bnkv::FMT_E8_64) ? 64 : 324;
    const int k_qh_b = bnkv::e8_mode_qh_bytes(k_mode, D);
    const int v_qh_b = bnkv::e8_mode_qh_bytes(v_mode, D);

    bnkv::LayerBuf lb;
    lb.format = fmt;
    lb.cache_cap = bnkv::kCacheZeroHostCap;
    lb.cache_cold_sets = 0;
    CHECK(cudaMalloc(&lb.k_q4, (size_t) N * Hkv * (D / 2)));
    CHECK(cudaMalloc(&lb.v_q4, (size_t) N * Hkv * (D / 2)));
    CHECK(cudaMalloc(&lb.k_qh, (size_t) N * Hkv * k_qh_b));
    CHECK(cudaMalloc(&lb.v_qh, (size_t) N * Hkv * v_qh_b));
    CHECK(cudaMalloc(&lb.k_sc, (size_t) N * Hkv * sizeof(half)));
    CHECK(cudaMalloc(&lb.v_sc, (size_t) N * Hkv * sizeof(half)));
    CHECK(cudaMalloc(&lb.mu_k, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.mu_v, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.bw_k, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.bw_v, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.cache_k, (size_t) Hkv * bnkv::kCacheZeroHostCap * D * sizeof(half)));
    CHECK(cudaMalloc(&lb.cache_v, (size_t) Hkv * bnkv::kCacheZeroHostCap * D * sizeof(half)));
    CHECK(cudaMalloc(&lb.cache_tag, (size_t) Hkv * bnkv::kCacheZeroHostCap * sizeof(int32_t)));
    CHECK(cudaMalloc(&lb.cache_stamp, (size_t) Hkv * bnkv::kCacheZeroHostCap * sizeof(uint32_t)));

    half * d_ref_k, * d_ref_v, * d_deq_k, * d_deq_v;
    float * d_fk, * d_fv, * d_q, * d_o, * d_oref;
    int * d_pos;
    void * sc_buf;
    CHECK(cudaMalloc(&d_ref_k, (size_t) N * Hkv * D * sizeof(half)));
    CHECK(cudaMalloc(&d_ref_v, (size_t) N * Hkv * D * sizeof(half)));
    CHECK(cudaMalloc(&d_deq_k, (size_t) 1024 * Hkv * D * sizeof(half)));
    CHECK(cudaMalloc(&d_deq_v, (size_t) 1024 * Hkv * D * sizeof(half)));
    CHECK(cudaMalloc(&d_fk, (size_t) N * Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&d_fv, (size_t) N * Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&d_q, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_o, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_oref, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_pos, sizeof(int)));
    const size_t sc_b = bnkv::scratch_bytes(T, H, Hkv, D, N, true);
    CHECK(cudaMalloc(&sc_buf, sc_b));
    CHECK(cudaMemset(sc_buf, 0, sc_b));
    bnkv::Scratch sc;
    bnkv::scratch_bind(sc, sc_buf, T, H, Hkv, D, N, true);

    uint32_t rng = 77u + (uint32_t) D + (uint32_t) fmt * 13u;
    auto randf = [&]() { rng = rng * 1664525u + 1013904223u; return ((float) (rng >> 8) / 16777216.f) * 2.f - 1.f; };
    std::vector<float> mean_k(D), mean_v(D), hq((size_t) T * H * D);
    std::vector<float> fk((size_t) N * Hkv * D), fv((size_t) N * Hkv * D);
    std::vector<half> rk(fk.size()), rv(fv.size());
    for (int d = 0; d < D; ++d) { mean_k[d] = randf() * 1.5f; mean_v[d] = randf() * 0.8f; }
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = randf() * 1.1f;
    for (int p = 0; p < N; ++p) {
        for (int hk = 0; hk < Hkv; ++hk) {
            const int64_t row = (int64_t) p * Hkv + hk;
            for (int d = 0; d < D; ++d) {
                fk[row * D + d] = mean_k[d] + randf() * 0.5f;
                fv[row * D + d] = mean_v[d] + randf() * 0.5f;
            }
        }
    }
    for (int j = 0; j < 32; ++j) {
        const int p = 500 + j * ((N - 1000) / 32);
        const int h_tgt = j % H;
        const int hk = h_tgt / (H / Hkv);
        const int64_t row = (int64_t) p * Hkv + hk;
        for (int d = 0; d < D; ++d) {
            fk[row * D + d] = hq[h_tgt * D + d] * 2.2f;
            fv[row * D + d] = sinf((float) (j * D + d)) * 3.0f;
        }
    }
    for (size_t i = 0; i < fk.size(); ++i) { rk[i] = __float2half(fk[i]); rv[i] = __float2half(fv[i]); }
    CHECK(cudaMemcpy(d_fk, fk.data(), fk.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_fv, fv.data(), fv.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_ref_k, rk.data(), rk.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_ref_v, rv.data(), rv.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice));

    bnkv::layer_reset(lb, Hkv, D);
    bnkv::freeze_from_f32(nullptr, d_fk, d_fv, lb, H, Hkv, D, bnkv::kSinks, bnkv::kMeanWarmup);
    bnkv::store_kv(d_fk, d_fv, lb, N, Hkv, D, nullptr, 0);

    // Verify pure-VRAM dequant_to_f16 (used for prefill staging)
    bnkv::dequant_to_f16(lb, Hkv, D, 0, 1024, d_deq_k, d_deq_v);
    std::vector<half> hdk((size_t) 1024 * Hkv * D), hdv((size_t) 1024 * Hkv * D);
    CHECK(cudaMemcpy(hdk.data(), d_deq_k, hdk.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hdv.data(), d_deq_v, hdv.size() * 2, cudaMemcpyDeviceToHost));
    double dn = 0, dd = 0;
    for (size_t i = 0; i < hdk.size(); ++i) {
        double ek = __half2float(hdk[i]) - fk[i], ev = __half2float(hdv[i]) - fv[i];
        dn += ek * ek + ev * ev;
        dd += (double) fk[i] * fk[i] + (double) fv[i] * fv[i];
    }
    const double deq_rel = sqrt(dn / (dd + 1e-12));

    cudaStream_t cap_st;
    CHECK(cudaStreamCreate(&cap_st));
    CHECK(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeGlobal));
    bnkv::attn_decode(d_q, lb, nullptr, d_o, T, H, Hkv, D, d_pos, 0, scale, sc, 0.f, cap_st);
    cudaGraph_t g = nullptr;
    CHECK(cudaStreamEndCapture(cap_st, &g));
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    cudaGraphDestroy(g);
    cudaStreamDestroy(cap_st);

    if (D == 128) ref_fp16_k<4><<<dim3(H, T), 32>>>(d_q, d_ref_k, d_ref_v, d_oref, T, H, Hkv, pos0, scale);
    else ref_fp16_k<8><<<dim3(H, T), 32>>>(d_q, d_ref_k, d_ref_v, d_oref, T, H, Hkv, pos0, scale);
    CHECK(cudaGraphLaunch(exec, nullptr));
    CHECK(cudaDeviceSynchronize());
    std::vector<float> ho((size_t) T * H * D), hr((size_t) T * H * D);
    CHECK(cudaMemcpy(ho.data(), d_o, ho.size() * 4, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hr.data(), d_oref, hr.size() * 4, cudaMemcpyDeviceToHost));
    double num = 0, den = 0, dot = 0, an = 0, bn = 0;
    for (size_t i = 0; i < ho.size(); ++i) {
        double a = ho[i], b = hr[i];
        num += (a - b) * (a - b); den += b * b; dot += a * b; an += a * a; bn += b * b;
    }
    const double rl2 = sqrt(num / (den + 1e-12));
    const double cos_v = dot / (sqrt(an * bn) + 1e-12);

    cudaEvent_t e0, e1;
    CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 5; ++i) CHECK(cudaGraphLaunch(exec, nullptr));
    CHECK(cudaEventRecord(e0));
    for (int i = 0; i < 30; ++i) CHECK(cudaGraphLaunch(exec, nullptr));
    CHECK(cudaEventRecord(e1));
    CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CHECK(cudaEventElapsedTime(&ms, e0, e1));

    const double ratio = (double) (4 * D) / (double) (D + k_qh_b + v_qh_b + 4);
    const double max_l2 = (fmt == bnkv::FMT_E8_64) ? 0.025 : 0.045;
    const double max_deq = (fmt == bnkv::FMT_E8_64) ? 0.022 : 0.035;
    const bool ok = (rl2 < max_l2 && deq_rel < max_deq && cos_v > 0.999);
    const char * tag = (fmt == bnkv::FMT_E8_64) ? "bnkv6 E8-64/64" : "bnkv5 E8-45/32";
    printf("[%s zero-host D=%d H=%d/%d N=%d T=%d] VRAM=%.2fx | Host=0 B | L2=%.6f | deq=%.6f | cos=%.6f | time=%.1f us | %s\n",
           tag, D, H, Hkv, N, T, ratio, rl2, deq_rel, cos_v, (ms / 30.f) * 1000.f, ok ? "PASS" : "FAIL");

    cudaGraphExecDestroy(exec); cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(lb.k_q4); cudaFree(lb.v_q4); cudaFree(lb.k_qh); cudaFree(lb.v_qh);
    cudaFree(lb.k_sc); cudaFree(lb.v_sc); cudaFree(lb.mu_k); cudaFree(lb.mu_v);
    cudaFree(lb.bw_k); cudaFree(lb.bw_v);
    cudaFree(lb.cache_k); cudaFree(lb.cache_v); cudaFree(lb.cache_tag); cudaFree(lb.cache_stamp);
    cudaFree(d_ref_k); cudaFree(d_ref_v); cudaFree(d_deq_k); cudaFree(d_deq_v);
    cudaFree(d_fk); cudaFree(d_fv); cudaFree(d_q); cudaFree(d_o); cudaFree(d_oref);
    cudaFree(d_pos); cudaFree(sc_buf);
    return ok;
}

static bool test_zero_host_sparse(int D, int H, int Hkv, int N, int T, int ratio, int top_blocks, bool has_tail, int fmt) {
    const float scale = 1.f / sqrtf((float) D);
    const int pos0 = N - T;
    const int k_mode = (fmt == bnkv::FMT_E8_64) ? 64 : 45;
    const int v_mode = (fmt == bnkv::FMT_E8_64) ? 64 : 324;
    const int k_qh_b = bnkv::e8_mode_qh_bytes(k_mode, D);
    const int v_qh_b = bnkv::e8_mode_qh_bytes(v_mode, D);

    bnkv::LayerBuf lb;
    lb.format = fmt;
    lb.cache_cap = bnkv::kCacheZeroHostCap;
    lb.cache_cold_sets = 0;
    CHECK(cudaMalloc(&lb.k_q4, (size_t) N * Hkv * (D / 2)));
    CHECK(cudaMalloc(&lb.v_q4, (size_t) N * Hkv * (D / 2)));
    CHECK(cudaMalloc(&lb.k_qh, (size_t) N * Hkv * k_qh_b));
    CHECK(cudaMalloc(&lb.v_qh, (size_t) N * Hkv * v_qh_b));
    CHECK(cudaMalloc(&lb.k_sc, (size_t) N * Hkv * sizeof(half)));
    CHECK(cudaMalloc(&lb.v_sc, (size_t) N * Hkv * sizeof(half)));
    CHECK(cudaMalloc(&lb.mu_k, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.mu_v, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.bw_k, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.bw_v, (size_t) Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&lb.cache_k, (size_t) Hkv * bnkv::kCacheZeroHostCap * D * sizeof(half)));
    CHECK(cudaMalloc(&lb.cache_v, (size_t) Hkv * bnkv::kCacheZeroHostCap * D * sizeof(half)));
    CHECK(cudaMalloc(&lb.cache_tag, (size_t) Hkv * bnkv::kCacheZeroHostCap * sizeof(int32_t)));
    CHECK(cudaMalloc(&lb.cache_stamp, (size_t) Hkv * bnkv::kCacheZeroHostCap * sizeof(uint32_t)));

    half * d_ref_k, * d_ref_v;
    float * d_fk, * d_fv, * d_q, * d_o, * d_oref;
    int * d_pos;
    int32_t * d_sel, * d_nsel;
    void * sc_buf;
    CHECK(cudaMalloc(&d_ref_k, (size_t) N * Hkv * D * sizeof(half)));
    CHECK(cudaMalloc(&d_ref_v, (size_t) N * Hkv * D * sizeof(half)));
    CHECK(cudaMalloc(&d_fk, (size_t) N * Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&d_fv, (size_t) N * Hkv * D * sizeof(float)));
    CHECK(cudaMalloc(&d_q, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_o, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_oref, (size_t) T * H * D * sizeof(float)));
    CHECK(cudaMalloc(&d_pos, sizeof(int)));
    CHECK(cudaMalloc(&d_sel, (size_t) T * top_blocks * sizeof(int32_t)));
    CHECK(cudaMalloc(&d_nsel, (size_t) T * sizeof(int32_t)));
    const size_t sc_b = bnkv::scratch_bytes(T, H, Hkv, D, N, true);
    CHECK(cudaMalloc(&sc_buf, sc_b));
    CHECK(cudaMemset(sc_buf, 0, sc_b));
    bnkv::Scratch sc;
    bnkv::scratch_bind(sc, sc_buf, T, H, Hkv, D, N, true);

    uint32_t rng = 1777u + (uint32_t) (H / Hkv) + (uint32_t) fmt * 29u;
    auto randf = [&]() { rng = rng * 1664525u + 1013904223u; return ((float) (rng >> 8) / 16777216.f) * 2.f - 1.f; };
    std::vector<float> mean_k(D), mean_v(D), hq((size_t) T * H * D);
    std::vector<float> fk((size_t) N * Hkv * D), fv((size_t) N * Hkv * D);
    std::vector<half> rk(fk.size()), rv(fv.size());
    for (int d = 0; d < D; ++d) { mean_k[d] = randf() * 1.2f; mean_v[d] = randf() * 0.7f; }
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = randf() * 1.1f;
    for (int p = 0; p < N; ++p) {
        for (int hk = 0; hk < Hkv; ++hk) {
            const int64_t row = (int64_t) p * Hkv + hk;
            for (int d = 0; d < D; ++d) {
                fk[row * D + d] = mean_k[d] + randf() * 0.5f;
                fv[row * D + d] = mean_v[d] + randf() * 0.5f;
            }
        }
    }
    std::vector<int32_t> hsel((size_t) T * top_blocks), hnsel(T, top_blocks);
    const int n_blocks = (pos0 / ratio) - 1;
    for (int t = 0; t < T; ++t)
        for (int b = 0; b < top_blocks; ++b)
            hsel[(size_t) t * top_blocks + b] = (b * (n_blocks / top_blocks)) % n_blocks;
    for (int j = 0; j < 16; ++j) {
        const int b = hsel[j * (top_blocks / 16)];
        const int p = has_tail ? (b * ratio + (j % ratio)) : b;
        const int h_tgt = j % H;
        const int hk = h_tgt / (H / Hkv);
        const int64_t row = (int64_t) p * Hkv + hk;
        for (int d = 0; d < D; ++d) {
            fk[row * D + d] = hq[h_tgt * D + d] * 2.1f;
            fv[row * D + d] = cosf((float) (j * D + d)) * 2.5f;
        }
    }
    for (size_t i = 0; i < fk.size(); ++i) { rk[i] = __float2half(fk[i]); rv[i] = __float2half(fv[i]); }
    CHECK(cudaMemcpy(d_fk, fk.data(), fk.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_fv, fv.data(), fv.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_ref_k, rk.data(), rk.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_ref_v, rv.data(), rv.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_sel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_nsel, hnsel.data(), hnsel.size() * 4, cudaMemcpyHostToDevice));

    bnkv::layer_reset(lb, Hkv, D);
    bnkv::freeze_from_f32(nullptr, d_fk, d_fv, lb, H, Hkv, D, bnkv::kSinks, bnkv::kMeanWarmup);
    bnkv::store_kv(d_fk, d_fv, lb, N, Hkv, D, nullptr, 0);

    ref_sparse_fp16_k<8><<<dim3(H, T), 32>>>(d_q, d_ref_k, d_ref_v, d_sel, d_nsel, d_oref, T, H, Hkv, ratio, top_blocks,
                                             has_tail, pos0, scale);
    bnkv::sparse_decode(d_q, lb, nullptr, d_sel, d_nsel, d_o, T, H, Hkv, D, ratio, top_blocks, has_tail, d_pos, 0,
                        scale, sc, 0.f);
    CHECK(cudaDeviceSynchronize());
    std::vector<float> ho((size_t) T * H * D), hr((size_t) T * H * D);
    CHECK(cudaMemcpy(ho.data(), d_o, ho.size() * 4, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hr.data(), d_oref, hr.size() * 4, cudaMemcpyDeviceToHost));
    double num = 0, den = 0, dot = 0, an = 0, bn = 0;
    for (size_t i = 0; i < ho.size(); ++i) {
        double a = ho[i], b = hr[i];
        num += (a - b) * (a - b); den += b * b; dot += a * b; an += a * a; bn += b * b;
    }
    const double rl2 = sqrt(num / (den + 1e-12));
    const double cos_v = dot / (sqrt(an * bn) + 1e-12);
    const double max_l2 = (fmt == bnkv::FMT_E8_64) ? 0.025 : 0.045;
    const bool ok = (rl2 < max_l2 && cos_v > 0.999);
    const char * tag = (fmt == bnkv::FMT_E8_64) ? "bnkv6 E8-64/64" : "bnkv5 E8-45/32";
    printf("[%s zero-host sparse D=%d H=%d/%d ratio=%d blocks=%d tail=%d T=%d] Host=0 B | L2=%.6f | cos=%.6f | %s\n",
           tag, D, H, Hkv, ratio, top_blocks, has_tail ? 1 : 0, T, rl2, cos_v, ok ? "PASS" : "FAIL");

    cudaFree(lb.k_q4); cudaFree(lb.v_q4); cudaFree(lb.k_qh); cudaFree(lb.v_qh);
    cudaFree(lb.k_sc); cudaFree(lb.v_sc); cudaFree(lb.mu_k); cudaFree(lb.mu_v);
    cudaFree(lb.bw_k); cudaFree(lb.bw_v);
    cudaFree(lb.cache_k); cudaFree(lb.cache_v); cudaFree(lb.cache_tag); cudaFree(lb.cache_stamp);
    cudaFree(d_ref_k); cudaFree(d_ref_v); cudaFree(d_fk); cudaFree(d_fv);
    cudaFree(d_q); cudaFree(d_o); cudaFree(d_oref);
    cudaFree(d_pos); cudaFree(d_sel); cudaFree(d_nsel); cudaFree(sc_buf);
    return ok;
}

int main() {
    bool ok = true;
    ok &= test_rht();
    ok &= test_attention(128, 16, 1, 32768, 5);
    ok &= test_attention(256, 16, 2, 32768, 5);
    ok &= test_sparse(256, 16, 2, 32768, 5, 4, 512, true);
    ok &= test_sparse(256, 16, 1, 32768, 5, 1, 2048, false);
    ok &= test_zero_host_dense(128, 16, 1, 32768, 5, bnkv::FMT_E8_64);
    ok &= test_zero_host_dense(256, 16, 2, 32768, 5, bnkv::FMT_E8_64);
    ok &= test_zero_host_sparse(256, 16, 2, 32768, 5, 4, 512, true, bnkv::FMT_E8_64);
    ok &= test_zero_host_sparse(256, 16, 1, 32768, 5, 1, 2048, false, bnkv::FMT_E8_64);
    ok &= test_zero_host_dense(128, 16, 1, 32768, 5, bnkv::FMT_E8_4532);
    ok &= test_zero_host_dense(256, 16, 2, 32768, 5, bnkv::FMT_E8_4532);
    ok &= test_zero_host_sparse(256, 16, 2, 32768, 5, 4, 512, true, bnkv::FMT_E8_4532);
    ok &= test_zero_host_sparse(256, 16, 1, 32768, 5, 1, 2048, false, bnkv::FMT_E8_4532);
    return ok ? 0 : 1;
}
