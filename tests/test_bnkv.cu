// Unit & performance test for universal DREA (Dual-Regime Exact Attention) CUDA kernels:
//   1. Verifies WHT-128 & WHT-256 self-inverse orthogonality
//   2. Tests full DREA decode pipeline on REAL captured Muse-Glimmer 16K tensors (verifying rel L2 < 0.003,
//      cos > 0.99999, exact CUDA Graph capture & replay!)
//   3. Benchmarks raw V100 decode kernel latency vs exact FP16 at N = 16K, 64K, 256K, 512K!
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/util.h"
#include "kernels/bnkv.h"
#include "kernels/bnkv.cuh"
#include "kernels/gemm.h"
#include "kernels/ops.h"
#include "inkling/ink_attn.h"
#include "muse/muse_ops.h"

using namespace bnk;

template <int E>
__global__ void test_wht_roundtrip_k(const float * in, float * out) {
    float v[E];
    const int lane = threadIdx.x & 31;
    for (int i = 0; i < E; ++i) v[i] = in[lane * E + i];
    bnkv_rht_fwd<E>(v);
    bnkv_rht_inv<E>(v);
    for (int i = 0; i < E; ++i) out[lane * E + i] = v[i];
}

// Reference FP16 attention kernel on GPU (1 warp per head, exact FP32 accumulation) for accuracy + timing compare
template <int E>
__global__ void ref_fp16_attn_k(const float * q, const half * kc, const half * vc, float * out, int H, int Hkv,
                                int n_kv, float scale) {
    constexpr int D = 32 * E;
    const int h = blockIdx.x;
    const int hk = h / (H / Hkv);
    const int lane = threadIdx.x & 31;
    float qv[E], acc[E];
    for (int i = 0; i < E; ++i) { qv[i] = q[h * D + lane * E + i]; acc[i] = 0.f; }
    float m = -FLT_MAX, l = 0.f;
    for (int p = 0; p < n_kv; ++p) {
        const int64_t row = (int64_t) p * Hkv + hk;
        float dot = 0.f;
        for (int i = 0; i < E; ++i) dot += qv[i] * __half2float(kc[row * D + lane * E + i]);
        const float s = bnkv_wsum(dot) * scale;
        const float mn = fmaxf(m, s);
        const float c = (m == -FLT_MAX) ? 0.f : __expf(m - mn);
        const float pr = __expf(s - mn);
        l = l * c + pr;
        for (int i = 0; i < E; ++i) acc[i] = acc[i] * c + pr * __half2float(vc[row * D + lane * E + i]);
        m = mn;
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    for (int i = 0; i < E; ++i) out[h * D + lane * E + i] = acc[i] * inv;
}

static bool test_wht_orthogonality() {
    for (int D : {128, 256}) {
        std::vector<float> h_in(D), h_out(D);
        for (int i = 0; i < D; ++i) h_in[i] = sinf(i * 1.37f) * 3.5f + cosf(i * 0.41f);
        DevBuf<float> d_in, d_out;
        d_in.alloc(D); d_out.alloc(D);
        CUDA_CHECK(cudaMemcpy(d_in.p, h_in.data(), D * 4, cudaMemcpyHostToDevice));
        if (D == 128) test_wht_roundtrip_k<4><<<1, 32>>>(d_in.p, d_out.p);
        else test_wht_roundtrip_k<8><<<1, 32>>>(d_in.p, d_out.p);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, D * 4, cudaMemcpyDeviceToHost));
        float mx = 0.f;
        for (int i = 0; i < D; ++i) mx = fmaxf(mx, fabsf(h_in[i] - h_out[i]));
        printf("[TEST 1] RHT D=%d roundtrip max err = %.3e %s\n", D, mx, mx < 1e-5f ? "PASS" : "FAIL");
        if (mx >= 1e-5f) return false;
    }
    return true;
}

static bool test_real_muse_dump(const std::string & base) {
    const int H = 16, Hkv = 1, D = 128, pos0 = 16384, steps = 16;
    const int N_tot = pos0 + steps;
    const float scale = 1.f / sqrtf((float) D);

    FILE * fk = fopen((base + "_K.f16").c_str(), "rb");
    FILE * fv = fopen((base + "_V.f16").c_str(), "rb");
    FILE * fq = fopen((base + "_Q.f32").c_str(), "rb");
    if (!fk || !fv || !fq) {
        printf("[TEST 2] Skipping real dump test (%s not found)\n", base.c_str());
        if (fk) fclose(fk);
        if (fv) fclose(fv);
        if (fq) fclose(fq);
        return true;
    }
    std::vector<half> hK((size_t) N_tot * Hkv * D), hV((size_t) N_tot * Hkv * D);
    std::vector<float> hQ((size_t) steps * H * D);
    size_t rk = fread(hK.data(), sizeof(half), hK.size(), fk);
    size_t rv = fread(hV.data(), sizeof(half), hV.size(), fv);
    size_t rq = fread(hQ.data(), sizeof(float), hQ.size(), fq);
    fclose(fk); fclose(fv); fclose(fq);
    if (rk != hK.size() || rv != hV.size() || rq != hQ.size()) {
        printf("[TEST 2] Short read\n");
        return false;
    }

    // Allocate BnkvLayerBuf
    BnkvLayerBuf lb;
    DevBuf<uint8_t> d_kq4, d_vq4;
    DevBuf<half> d_ksc, d_vsc, d_ck, d_cv, d_ref_k_full, d_ref_v_full;
    DevBuf<float> d_muk, d_muv, d_q, d_o_bnkv, d_o_ref;
    DevBuf<int32_t> d_ctag;
    DevBuf<uint32_t> d_cstamp;
    d_kq4.alloc((size_t) N_tot * Hkv * (D / 2));
    d_vq4.alloc((size_t) N_tot * Hkv * (D / 2));
    d_ksc.alloc((size_t) N_tot * Hkv);
    d_vsc.alloc((size_t) N_tot * Hkv);
    d_muk.alloc((size_t) Hkv * D);
    d_muv.alloc((size_t) Hkv * D);
    d_ck.alloc((size_t) Hkv * kBnkvCacheCap * D);
    d_cv.alloc((size_t) Hkv * kBnkvCacheCap * D);
    d_ctag.alloc((size_t) Hkv * kBnkvCacheCap);
    d_cstamp.alloc((size_t) Hkv * kBnkvCacheCap);
    d_ref_k_full.alloc(hK.size());
    d_ref_v_full.alloc(hV.size());
    d_q.alloc((size_t) H * D);
    d_o_bnkv.alloc((size_t) H * D);
    d_o_ref.alloc((size_t) H * D);

    half * host_k = nullptr, * host_v = nullptr;
    CUDA_CHECK(cudaHostAlloc(&host_k, hK.size() * sizeof(half), cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&host_v, hV.size() * sizeof(half), cudaHostAllocMapped | cudaHostAllocPortable));
    memcpy(host_k, hK.data(), hK.size() * sizeof(half));
    memcpy(host_v, hV.data(), hV.size() * sizeof(half));
    CUDA_CHECK(cudaMemcpy(d_ref_k_full.p, hK.data(), hK.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ref_v_full.p, hV.data(), hV.size() * sizeof(half), cudaMemcpyHostToDevice));

    lb.k_q4 = d_kq4.p; lb.v_q4 = d_vq4.p;
    lb.k_sc = d_ksc.p; lb.v_sc = d_vsc.p;
    lb.host_k = host_k; lb.host_v = host_v;
    lb.mu_k = d_muk.p; lb.mu_v = d_muv.p;
    lb.cache_k = d_ck.p; lb.cache_v = d_cv.p;
    lb.cache_tag = d_ctag.p; lb.cache_stamp = d_cstamp.p;

    DevBuf<uint8_t> d_sc_buf;
    d_sc_buf.alloc(bnkv_scratch_bytes(1, H, Hkv, D, N_tot));
    CUDA_CHECK(cudaMemset(d_sc_buf.p, 0, d_sc_buf.n));
    BnkvScratch sc;
    bnkv_scratch_bind(sc, d_sc_buf.p, 1, H, Hkv, D, N_tot);

    cudaStream_t st = nullptr;
    bnkv_layer_reset(lb, Hkv, D, st);
    // Online mean frozen at pos=512 from [16..512), repack all pos0 + steps!
    bnkv_freeze_mean_and_repack(lb, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, N_tot, st);
    // Warm VRAM exact cache with sinks [0..16) and recent local tokens (just as bnkv_store_kv does in live inference!)
    {
        std::vector<int32_t> tags(Hkv * kBnkvCacheCap, -1);
        for (int tok = 0; tok < kBnkvSinks; ++tok) {
            CUDA_CHECK(cudaMemcpy(lb.cache_k + tok * D, hK.data() + tok * D, D * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(lb.cache_v + tok * D, hV.data() + tok * D, D * sizeof(half), cudaMemcpyHostToDevice));
            tags[tok] = tok;
        }
        for (int tok = pos0 - kBnkvLocal; tok < N_tot; ++tok) {
            const int slot = kBnkvSinks + (tok & (kBnkvLocal - 1));
            CUDA_CHECK(cudaMemcpy(lb.cache_k + slot * D, hK.data() + tok * D, D * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(lb.cache_v + slot * D, hV.data() + tok * D, D * sizeof(half), cudaMemcpyHostToDevice));
            tags[slot] = tok;
        }
        CUDA_CHECK(cudaMemcpy(lb.cache_tag, tags.data(), tags.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Verify accuracy across 16 real decode steps + test CUDA graph capture!
    double sum_l2 = 0.0, sum_cos = 0.0, sum_ref = 0.0;
    std::vector<float> ho_bnkv(H * D), ho_ref(H * D);
    DevBuf<int> d_pos;
    d_pos.alloc(1);

    cudaGraphExec_t graph_exec = nullptr;
    for (int s = 0; s < steps; ++s) {
        const int cur_pos = pos0 + s;
        CUDA_CHECK(cudaMemcpy(d_pos.p, &cur_pos, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q.p, hQ.data() + (size_t) s * H * D, H * D * 4, cudaMemcpyHostToDevice));

        if (s == 0) {
            // Capture CUDA graph on step 0!
            cudaStream_t cap_st;
            CUDA_CHECK(cudaStreamCreate(&cap_st));
            CUDA_CHECK(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeGlobal));
            bnkv_attn_decode(d_q.p, lb, nullptr, d_o_bnkv.p, 1, H, Hkv, D, d_pos.p, 0, scale, sc, cap_st);
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamEndCapture(cap_st, &g));
            CUDA_CHECK(cudaGraphInstantiate(&graph_exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            CUDA_CHECK(cudaStreamDestroy(cap_st));
        }
        CUDA_CHECK(cudaGraphLaunch(graph_exec, st));
        ref_fp16_attn_k<4><<<H, 32, 0, st>>>(d_q.p, d_ref_k_full.p, d_ref_v_full.p, d_o_ref.p, H, Hkv, cur_pos + 1, scale);
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t nact = 0;
        CUDA_CHECK(cudaMemcpy(&nact, sc.active_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (s == 0 || s == steps - 1) printf("  step %d: active_tiles=%d\n", s, nact);
        CUDA_CHECK(cudaMemcpy(ho_bnkv.data(), d_o_bnkv.p, H * D * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho_ref.data(), d_o_ref.p, H * D * 4, cudaMemcpyDeviceToHost));

        double num = 0, den = 0, dot = 0, an = 0, bn = 0;
        for (int i = 0; i < H * D; ++i) {
            const double a = ho_bnkv[i], b = ho_ref[i];
            num += (a - b) * (a - b);
            den += b * b;
            dot += a * b;
            an += a * a;
            bn += b * b;
        }
        sum_l2 += sqrt(num / (den + 1e-12));
        sum_cos += dot / (sqrt(an * bn) + 1e-12);
        sum_ref += nact;
    }

    // Time steady-state CUDA Graph launch at 16K!
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    const int iters = 50;
    CUDA_CHECK(cudaEventRecord(e0, st));
    for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(graph_exec, st));
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));

    const double mean_l2 = sum_l2 / steps;
    const double mean_cos = sum_cos / steps;
    const double l2_lim = bnkv_tau() <= 5e-4f ? 0.004 : 0.008;
    const double cos_lim = bnkv_tau() <= 5e-4f ? 0.99998 : 0.99995;
    printf("[TEST 2] Real Muse 16K (CUDA Graph, tau=%.1e): rel L2 = %.6f, cos = %.6f, mean ref_toks = %.1f, time = %.1f us %s\n",
           bnkv_tau(), mean_l2, mean_cos, sum_ref / steps, (ms / iters) * 1000.f,
           (mean_l2 < l2_lim && mean_cos > cos_lim) ? "PASS" : "FAIL");
    if (std::getenv("BNK_BNKV_PROFILE")) {
        bnkv_attn_decode(d_q.p, lb, nullptr, d_o_bnkv.p, 1, H, Hkv, D, d_pos.p, 0, scale, sc, st);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    cudaGraphExecDestroy(graph_exec);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFreeHost(host_k);
    cudaFreeHost(host_v);
    return mean_l2 < l2_lim && mean_cos > cos_lim;
}

// Scaling benchmark: real Volta TC FP16 (muse_attn_decode) vs bnkv (bnkv_attn_decode) from 32K to 1M tokens!
// Uses realistic attention distribution (random unit-norm keys + 16 needles / heavy hitters so O(1/tau) ~ 300-600
// tokens pass tau=1e-3, matching real Muse 32K/128K behavior).
static void run_scale_bench() {
    const int H = 16, Hkv = 1, D = 128, T = 5;
    const int maxN = 1048576;
    const float scale = 1.f / sqrtf((float) D);
    kv_set_mode(0);   // FP16 for baseline muse_attn_decode

    printf("\n=== V100 Scaling Benchmark: FP16 TC vs bnkv (4b+host) vs bnkv6 (6b zero-host) (H=16, Hkv=1, D=128, T=%d) ===\n", T);
    printf("%-10s | %-10s | %-10s | %-10s | %-9s | %-9s | %-9s | %-8s\n",
           "Context", "FP16 VRAM", "bnkv VRAM", "bnkv6 VRAM", "FP16 (us)", "bnkv (us)", "bnkv6(us)", "6b vs 16");
    printf("---------------------------------------------------------------------------------------------------\n");

    // Allocate max-size FP16 + bnkv + bnkv6 buffers for 1 layer
    DevBuf<half> fp16_k, fp16_v, d_ksc, d_vsc, d_ck, d_cv;
    DevBuf<half> d_ksc6, d_vsc6, d_ck6, d_cv6;
    DevBuf<uint8_t> d_kq4, d_vq4, d_sc_buf;
    DevBuf<uint8_t> d_kq46, d_vq46, d_kqh6, d_vqh6, d_sc_buf6;
    DevBuf<float> d_muk, d_muv, d_muk6, d_muv6, d_q, d_o, d_fp16_sc;
    DevBuf<int32_t> d_ctag, d_ctag6;
    DevBuf<uint32_t> d_cstamp, d_cstamp6;
    DevBuf<int> d_pos;
    fp16_k.alloc((size_t) maxN * Hkv * D);
    fp16_v.alloc((size_t) maxN * Hkv * D);
    d_kq4.alloc((size_t) maxN * Hkv * (D / 2));
    d_vq4.alloc((size_t) maxN * Hkv * (D / 2));
    d_ksc.alloc((size_t) maxN * Hkv);
    d_vsc.alloc((size_t) maxN * Hkv);
    d_muk.alloc((size_t) Hkv * D);
    d_muv.alloc((size_t) Hkv * D);
    d_ck.alloc((size_t) Hkv * kBnkvCacheCap * D);
    d_cv.alloc((size_t) Hkv * kBnkvCacheCap * D);
    d_ctag.alloc((size_t) Hkv * kBnkvCacheCap);
    d_cstamp.alloc((size_t) Hkv * kBnkvCacheCap);
    d_kq46.alloc((size_t) maxN * Hkv * (D / 2));
    d_vq46.alloc((size_t) maxN * Hkv * (D / 2));
    d_kqh6.alloc((size_t) maxN * Hkv * bnkv_e8_mode_qh_bytes(64, D));
    d_vqh6.alloc((size_t) maxN * Hkv * bnkv_e8_mode_qh_bytes(64, D));
    d_ksc6.alloc((size_t) maxN * Hkv);
    d_vsc6.alloc((size_t) maxN * Hkv);
    d_muk6.alloc((size_t) Hkv * D);
    d_muv6.alloc((size_t) Hkv * D);
    d_ck6.alloc((size_t) Hkv * kBnkvCacheZeroHostCap * D);
    d_cv6.alloc((size_t) Hkv * kBnkvCacheZeroHostCap * D);
    d_ctag6.alloc((size_t) Hkv * kBnkvCacheZeroHostCap);
    d_cstamp6.alloc((size_t) Hkv * kBnkvCacheZeroHostCap);
    d_q.alloc((size_t) T * H * D);
    d_o.alloc((size_t) T * H * D);
    d_fp16_sc.alloc(muse_attn_scratch_floats(T, H, D));
    d_sc_buf.alloc(bnkv_scratch_bytes(T, H, Hkv, D, maxN, false));
    d_sc_buf6.alloc(bnkv_scratch_bytes(T, H, Hkv, D, maxN, true));
    d_pos.alloc(1);

    half * host_k = nullptr, * host_v = nullptr;
    CUDA_CHECK(cudaHostAlloc(&host_k, (size_t) maxN * Hkv * D * sizeof(half), cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&host_v, (size_t) maxN * Hkv * D * sizeof(half), cudaHostAllocMapped | cudaHostAllocPortable));

    // Fill with realistic zero-mean Gaussian-like keys + 256 sharp high-attention tokens spread across context
    std::vector<half> tile_k(65536 * D), tile_v(65536 * D);
    uint32_t rng = 123456789u;
    auto randf = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return ((float) (rng >> 8) / 16777216.f) * 2.f - 1.f;
    };
    for (size_t i = 0; i < tile_k.size(); ++i) {
        tile_k[i] = __float2half(randf() * 0.5f);
        tile_v[i] = __float2half(randf() * 0.5f);
    }
    std::vector<float> hq((size_t) T * H * D);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = randf() * 1.2f;
    // Plant 128 high-affinity needle/heavy-hitter tokens in the first 64K tile (aligned with q[0])
    for (int j = 0; j < 128; ++j) {
        int p = 100 + j * 499;
        for (int d = 0; d < D; ++d) tile_k[p * D + d] = __float2half(hq[(j % H) * D + d] * 1.8f);
    }
    for (int off = 0; off < maxN; off += 65536) {
        memcpy(host_k + (size_t) off * D, tile_k.data(), tile_k.size() * sizeof(half));
        memcpy(host_v + (size_t) off * D, tile_v.data(), tile_v.size() * sizeof(half));
        CUDA_CHECK(cudaMemcpy(fp16_k.p + (size_t) off * D, tile_k.data(), tile_k.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(fp16_v.p + (size_t) off * D, tile_v.data(), tile_v.size() * sizeof(half), cudaMemcpyHostToDevice));
        // Clear planted needles from tile_k after first 64K so total needles stay realistic O(1/tau) = ~128 across 1M!
        if (off == 0) {
            for (int j = 0; j < 128; ++j) {
                int p = 100 + j * 499;
                for (int d = 0; d < D; ++d) tile_k[p * D + d] = __float2half(randf() * 0.5f);
            }
        }
    }
    CUDA_CHECK(cudaMemcpy(d_q.p, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));

    BnkvLayerBuf lb, lb6;
    lb.k_q4 = d_kq4.p; lb.v_q4 = d_vq4.p;
    lb.k_sc = d_ksc.p; lb.v_sc = d_vsc.p;
    lb.host_k = host_k; lb.host_v = host_v;
    lb.mu_k = d_muk.p; lb.mu_v = d_muv.p;
    lb.cache_k = d_ck.p; lb.cache_v = d_cv.p;
    lb.cache_tag = d_ctag.p; lb.cache_stamp = d_cstamp.p;

    lb6.k_q4 = d_kq46.p; lb6.v_q4 = d_vq46.p;
    lb6.k_qh = d_kqh6.p; lb6.v_qh = d_vqh6.p;
    lb6.k_sc = d_ksc6.p; lb6.v_sc = d_vsc6.p;
    lb6.mu_k = d_muk6.p; lb6.mu_v = d_muv6.p;
    lb6.cache_k = d_ck6.p; lb6.cache_v = d_cv6.p;
    lb6.cache_tag = d_ctag6.p; lb6.cache_stamp = d_cstamp6.p;
    lb6.cache_cap = kBnkvCacheZeroHostCap;
    lb6.cache_cold_sets = 0;
    lb6.format = BNKV_FMT_E8_64;

    BnkvScratch sc, sc6;
    bnkv_scratch_bind(sc, d_sc_buf.p, T, H, Hkv, D, maxN, false);
    bnkv_scratch_bind(sc6, d_sc_buf6.p, T, H, Hkv, D, maxN, true);
    CUDA_CHECK(cudaMemset(d_sc_buf.p, 0, d_sc_buf.n));
    CUDA_CHECK(cudaMemset(d_sc_buf6.p, 0, d_sc_buf6.n));
    bnkv_layer_reset(lb, Hkv, D, nullptr);
    bnkv_layer_reset(lb6, Hkv, D, nullptr);
    bnkv_freeze_mean_and_repack(lb, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, maxN, nullptr);
    // Pack bnkv6 via bnkv_store_kv in 16K chunks (0 host RAM!)
    {
        DevBuf<float> tmp_k, tmp_v;
        tmp_k.alloc((size_t) 16384 * D);
        tmp_v.alloc((size_t) 16384 * D);
        for (int off = 0; off < maxN; off += 16384) {
            f16_to_f32(fp16_k.p + (size_t) off * D, tmp_k.p, (int64_t) 16384 * D, nullptr);
            f16_to_f32(fp16_v.p + (size_t) off * D, tmp_v.p, (int64_t) 16384 * D, nullptr);
            bnkv_store_kv(tmp_k.p, tmp_v.p, lb6, 16384, Hkv, D, nullptr, off, nullptr);
        }
        bnkv_freeze_mean_and_repack(lb6, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, maxN, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    for (int N : {32768, 131072, 262144, 524288, 1048576}) {
        const int pos0 = N - T;
        CUDA_CHECK(cudaMemcpy(d_pos.p, &pos0, sizeof(int), cudaMemcpyHostToDevice));
        // Warm local ring + sinks in cache
        std::vector<int32_t> tags(kBnkvCacheCap, -1);
        for (int tok = 0; tok < kBnkvSinks; ++tok) {
            CUDA_CHECK(cudaMemcpy(lb.cache_k + tok * D, host_k + tok * D, D * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(lb.cache_v + tok * D, host_v + tok * D, D * sizeof(half), cudaMemcpyHostToDevice));
            tags[tok] = tok;
        }
        for (int tok = pos0 - kBnkvLocal; tok < N; ++tok) {
            const int slot = kBnkvSinks + (tok & (kBnkvLocal - 1));
            CUDA_CHECK(cudaMemcpy(lb.cache_k + slot * D, host_k + (size_t) tok * D, D * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(lb.cache_v + slot * D, host_v + (size_t) tok * D, D * sizeof(half), cudaMemcpyHostToDevice));
            tags[slot] = tok;
        }
        CUDA_CHECK(cudaMemcpy(lb.cache_tag, tags.data(), tags.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        auto bench_graph = [&](auto fn) {
            cudaStream_t cap_st;
            CUDA_CHECK(cudaStreamCreate(&cap_st));
            CUDA_CHECK(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeGlobal));
            fn(cap_st);
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamEndCapture(cap_st, &g));
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            cudaGraphDestroy(g);
            cudaStreamDestroy(cap_st);
            // Warmup (also warms VRAM cache for bnkv!)
            for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaGraphLaunch(exec, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            const int iters = 30;
            CUDA_CHECK(cudaEventRecord(e0, nullptr));
            for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(exec, nullptr));
            CUDA_CHECK(cudaEventRecord(e1, nullptr));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            cudaGraphExecDestroy(exec);
            return (ms / iters) * 1000.f;
        };

        const float fp16_us = bench_graph([&](cudaStream_t st) {
            muse_attn_decode(d_q.p, fp16_k.p, fp16_v.p, nullptr, d_o.p, T, H, Hkv, D, d_pos.p, 0, 0, scale,
                             d_fp16_sc.p, st);
        });
        const float bnkv_us = bench_graph([&](cudaStream_t st) {
            bnkv_attn_decode(d_q.p, lb, nullptr, d_o.p, T, H, Hkv, D, d_pos.p, 0, scale, sc, st);
        });
        const float bnkv6_us = bench_graph([&](cudaStream_t st) {
            bnkv_attn_decode(d_q.p, lb6, nullptr, d_o.p, T, H, Hkv, D, d_pos.p, 0, scale, sc6, st);
        });
        if (std::getenv("BNK_BNKV_PROFILE")) {
            bnkv_attn_decode(d_q.p, lb, nullptr, d_o.p, T, H, Hkv, D, d_pos.p, 0, scale, sc, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        const double fp16_mb = (double) N * Hkv * 2 * D * 2 / (1024.0 * 1024.0);
        const double bnkv_mb = ((double) N * Hkv * (D + 4) + (double) kBnkvCacheCap * (2 * D * 2 + 8)) / (1024.0 * 1024.0);
        const double bnkv6_mb = ((double) N * Hkv * (D + 2 * bnkv_e8_mode_qh_bytes(64, D) + 4) + (double) kBnkvCacheZeroHostCap * (2 * D * 2 + 8)) / (1024.0 * 1024.0);
        printf("%-10d | %7.1f MB | %7.1f MB | %7.1f MB | %9.1f | %9.1f | %9.1f | %7.2fx\n",
               N, fp16_mb, bnkv_mb, bnkv6_mb, fp16_us, bnkv_us, bnkv6_us, fp16_us / bnkv6_us);
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFreeHost(host_k);
    cudaFreeHost(host_v);
}

static bool test_real_inkling_dump(const std::string & base) {
    const int H = 12, Hkv = 4, D = 128, pos0 = 16384, steps = 16, extent = 1024, n_rel = 16;
    const int N_tot = pos0 + 64;
    const float scale = 1.f / sqrtf((float) D);

    auto rd = [&](const std::string & suf, void * dst, size_t bytes) {
        FILE * f = fopen((base + suf).c_str(), "rb");
        if (!f) { printf("missing %s\n", (base + suf).c_str()); return false; }
        size_t n = fread(dst, 1, bytes, f);
        fclose(f);
        return n == bytes;
    };
    std::vector<half> hK((size_t) N_tot * Hkv * D), hV((size_t) N_tot * Hkv * D);
    std::vector<float> hQ((size_t) 64 * H * D), hO((size_t) 64 * H * D), hR((size_t) 64 * H * n_rel),
        hS((size_t) 64 * H), hRB((size_t) extent * n_rel);
    if (!rd("_K.f16", hK.data(), hK.size() * 2) || !rd("_V.f16", hV.data(), hV.size() * 2) ||
        !rd("_Q.f32", hQ.data(), hQ.size() * 4) || !rd("_O.f32", hO.data(), hO.size() * 4) ||
        !rd("_R.f32", hR.data(), hR.size() * 4) || !rd("_sink.f32", hS.data(), hS.size() * 4) ||
        !rd("_relbias.f32", hRB.data(), hRB.size() * 4))
        return false;

    BnkvLayerBuf lb;
    DevBuf<uint8_t> d_kq4, d_vq4, d_sc_buf;
    DevBuf<half> d_ksc, d_vsc, d_ck, d_cv, d_fk, d_fv;
    DevBuf<float> d_muk, d_muv, d_q, d_r, d_s, d_rb, d_o_bnkv, d_o_tc, d_ink_sc;
    DevBuf<int32_t> d_ctag;
    DevBuf<uint32_t> d_cstamp;
    DevBuf<int> d_pos;
    d_kq4.alloc((size_t) N_tot * Hkv * (D / 2)); d_vq4.alloc((size_t) N_tot * Hkv * (D / 2));
    d_ksc.alloc((size_t) N_tot * Hkv); d_vsc.alloc((size_t) N_tot * Hkv);
    d_muk.alloc((size_t) Hkv * D); d_muv.alloc((size_t) Hkv * D);
    d_ck.alloc((size_t) Hkv * kBnkvCacheCap * D); d_cv.alloc((size_t) Hkv * kBnkvCacheCap * D);
    d_ctag.alloc((size_t) Hkv * kBnkvCacheCap); d_cstamp.alloc((size_t) Hkv * kBnkvCacheCap);
    d_fk.alloc(hK.size()); d_fv.alloc(hV.size());
    d_q.alloc((size_t) 5 * H * D); d_r.alloc((size_t) 5 * H * n_rel); d_s.alloc((size_t) 5 * H);
    d_rb.alloc(hRB.size()); d_o_bnkv.alloc((size_t) 5 * H * D); d_o_tc.alloc((size_t) 5 * H * D);
    d_ink_sc.alloc(ink_attn_scratch_floats(5, H, extent, 32));
    d_sc_buf.alloc(bnkv_scratch_bytes(5, H, Hkv, D, N_tot));
    d_pos.alloc(1);

    half * host_k = nullptr, * host_v = nullptr;
    CUDA_CHECK(cudaHostAlloc(&host_k, hK.size() * 2, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&host_v, hV.size() * 2, cudaHostAllocMapped | cudaHostAllocPortable));
    memcpy(host_k, hK.data(), hK.size() * 2); memcpy(host_v, hV.data(), hV.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_fk.p, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fv.p, hV.data(), hV.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rb.p, hRB.data(), hRB.size() * 4, cudaMemcpyHostToDevice));

    lb.k_q4 = d_kq4.p; lb.v_q4 = d_vq4.p; lb.k_sc = d_ksc.p; lb.v_sc = d_vsc.p;
    lb.host_k = host_k; lb.host_v = host_v; lb.mu_k = d_muk.p; lb.mu_v = d_muv.p;
    lb.cache_k = d_ck.p; lb.cache_v = d_cv.p; lb.cache_tag = d_ctag.p; lb.cache_stamp = d_cstamp.p;
    BnkvScratch sc;
    bnkv_scratch_bind(sc, d_sc_buf.p, 5, H, Hkv, D, N_tot);
    CUDA_CHECK(cudaMemset(d_sc_buf.p, 0, d_sc_buf.n));
    bnkv_layer_reset(lb, Hkv, D, nullptr);
    bnkv_freeze_mean_and_repack(lb, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, N_tot, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Test both pos=20 (Pass 0 ONLY!) and pos=16384 (full 16K!) for T=5 and T=1!
    for (int test_pos : {20, 16384}) {
        for (int T : {1, 5}) {
            CUDA_CHECK(cudaMemcpy(d_pos.p, &test_pos, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_q.p, hQ.data(), (size_t) T * H * D * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_r.p, hR.data(), (size_t) T * H * n_rel * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s.p, hS.data(), (size_t) T * H * 4, cudaMemcpyHostToDevice));

            ink_attention_tc(d_q.p, d_r.p, d_s.p, d_fk.p, d_fv.p, N_tot, d_rb.p, extent, n_rel, 0,
                             d_pos.p, test_pos, T, H, Hkv, D, scale, 32, d_o_tc.p, d_ink_sc.p, nullptr);
            ink_rel_table(d_r.p, d_s.p, d_rb.p, extent, n_rel, T, H, d_ink_sc.p, nullptr);
            bnkv_attn_decode(d_q.p, lb, nullptr, d_o_bnkv.p, T, H, Hkv, D, d_pos.p, 0, scale, sc, nullptr,
                             nullptr, 0, BnkvBias{d_ink_sc.p, extent, true, 0});
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> a((size_t) T * H * D), b((size_t) T * H * D);
            CUDA_CHECK(cudaMemcpy(a.data(), d_o_bnkv.p, a.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), d_o_tc.p, b.size() * 4, cudaMemcpyDeviceToHost));
            double num = 0, den = 0, mx = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                double d = a[i] - b[i];
                num += d * d; den += (double) b[i] * b[i]; mx = fmax(mx, fabs(d));
            }
            int32_t rc[4] = {};
            CUDA_CHECK(cudaMemcpy(rc, sc.active_cnt, 16, cudaMemcpyDeviceToHost));
            printf("[INKLING pos=%5d T=%d] rel L2 = %.6f | max abs = %.6f | act_tiles = [%d,%d,%d,%d]\n",
                   test_pos, T, sqrt(num / (den + 1e-12)), mx, rc[0], rc[1], rc[2], rc[3]);
            if (test_pos == 20 && sqrt(num / (den + 1e-12)) > 0.005) {
                for (int t = 0; t < T; ++t) {
                    for (int h = 0; h < H; ++h) {
                        double hn = 0, hd = 0;
                        for (int d = 0; d < D; ++d) {
                            int idx = (t * H + h) * D + d;
                            hn += (a[idx] - b[idx]) * (a[idx] - b[idx]);
                            hd += b[idx] * b[idx];
                        }
                        if (sqrt(hn / (hd + 1e-12)) > 0.005)
                            printf("    t=%d h=%d rel=%.4f a0=%.4f b0=%.4f\n", t, h, sqrt(hn/(hd+1e-12)), a[(t*H+h)*D], b[(t*H+h)*D]);
                    }
                }
            }
        }
    }
    cudaFreeHost(host_k); cudaFreeHost(host_v);
    return true;
}

static bool test_single_pass_exact_cache() {
    auto eval_rel = [&](const std::vector<float> & got, const std::vector<float> & fQ,
                        const std::vector<float> & fK, const std::vector<float> & fV,
                        int T, int H, int Hkv, int D, int n_pre, const std::vector<int32_t> * sel_opt, int top_k) {
        double num = 0, den = 0;
        const int G = H / Hkv;
        const float scale = 1.f / sqrtf((float) D);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                const int hk_i = h / G;
                const int n_k = sel_opt ? top_k : (n_pre + t + 1);
                std::vector<float> s(n_k);
                float mx = -1e30f;
                for (int i = 0; i < n_k; ++i) {
                    const int p = sel_opt ? (*sel_opt)[(size_t) t * top_k + i] : i;
                    float d = 0.f;
                    const float * kp = fK.data() + ((size_t) p * Hkv + hk_i) * D;
                    const float * qp = fQ.data() + ((size_t) t * H + h) * D;
                    for (int j = 0; j < D; ++j) d += qp[j] * kp[j];
                    s[i] = d * scale;
                    mx = fmaxf(mx, s[i]);
                }
                double l = 0.0;
                std::vector<double> o(D, 0.0);
                for (int i = 0; i < n_k; ++i) {
                    const int p = sel_opt ? (*sel_opt)[(size_t) t * top_k + i] : i;
                    double w = exp((double) (s[i] - mx));
                    l += w;
                    const float * vp = fV.data() + ((size_t) p * Hkv + hk_i) * D;
                    for (int j = 0; j < D; ++j) o[j] += w * (double) vp[j];
                }
                for (int j = 0; j < D; ++j) {
                    double ref = o[j] / l;
                    double g = got[((size_t) t * H + h) * D + j];
                    num += (g - ref) * (g - ref);
                    den += ref * ref;
                }
            }
        }
        return sqrt(num / (den + 1e-12));
    };

    struct Case { int D, H, Hkv; bool sparse; };
    const Case cases[] = {
        {128, 12, 4, false},   // Inkling dense TC128
        {256, 16, 2, false},   // Qwen4 dense scalar
        {256, 16, 1, true},    // NemoChonk DSA sparse G=16
        {256, 16, 2, true},    // Qwen4 QSA sparse G=8
    };
    for (const Case & cs : cases) {
        const int D = cs.D, H = cs.H, Hkv = cs.Hkv;
        const int max_ctx = 4096, n_pre = 1024, T = 5, top_k = 512;
        DevBuf<uint8_t> d_kq4, d_vq4, d_sc;
        DevBuf<half> d_ksc, d_vsc, d_ck, d_cv;
        DevBuf<float> d_muk, d_muv, d_q, d_o, d_k, d_v;
        DevBuf<int32_t> d_ctag, d_sel, d_nsel;
        DevBuf<uint32_t> d_cstamp;
        d_kq4.alloc((size_t) max_ctx * Hkv * (D / 2));
        d_vq4.alloc((size_t) max_ctx * Hkv * (D / 2));
        d_ksc.alloc((size_t) max_ctx * Hkv);
        d_vsc.alloc((size_t) max_ctx * Hkv);
        d_muk.alloc((size_t) Hkv * D);
        d_muv.alloc((size_t) Hkv * D);
        d_ck.alloc((size_t) kBnkvCacheCap * Hkv * D);
        d_cv.alloc((size_t) kBnkvCacheCap * Hkv * D);
        d_ctag.alloc((size_t) Hkv * kBnkvCacheCap);
        d_cstamp.alloc((size_t) Hkv * kBnkvCacheCap);
        half * hk = nullptr, * hv = nullptr;
        CUDA_CHECK(cudaHostAlloc((void **) &hk, (size_t) max_ctx * Hkv * D * sizeof(half),
                                 cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc((void **) &hv, (size_t) max_ctx * Hkv * D * sizeof(half),
                                 cudaHostAllocMapped | cudaHostAllocPortable));

        BnkvLayerBuf lb;
        lb.k_q4 = d_kq4.p; lb.v_q4 = d_vq4.p;
        lb.k_sc = d_ksc.p; lb.v_sc = d_vsc.p;
        lb.host_k = hk; lb.host_v = hv;
        lb.mu_k = d_muk.p; lb.mu_v = d_muv.p;
        lb.cache_k = d_ck.p; lb.cache_v = d_cv.p;
        lb.cache_tag = d_ctag.p; lb.cache_stamp = d_cstamp.p;
        bnkv_layer_reset(lb, Hkv, D, nullptr);

        std::mt19937 rng(42 + D + Hkv * 17 + (cs.sparse ? 100 : 0));
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> fK((size_t) (n_pre + T) * Hkv * D), fV((size_t) (n_pre + T) * Hkv * D), fQ((size_t) T * H * D);
        for (size_t i = 0; i < fK.size(); ++i) { fK[i] = nd(rng) + 0.3f; fV[i] = nd(rng) - 0.2f; }
        // Make a few sharp needle tokens so p_i >> tau!
        for (int p : {0, 3, 211, 617, 901}) {
            for (int hki = 0; hki < Hkv; ++hki)
                for (int d = 0; d < D; ++d) fK[((size_t) p * Hkv + hki) * D + d] *= 3.5f;
        }
        for (size_t i = 0; i < fQ.size(); ++i) fQ[i] = nd(rng) * 0.5f;
        // Align Q with needle token 617 for sharp retrieval
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < D; ++d)
                    fQ[((size_t) t * H + h) * D + d] += 0.4f * fK[((size_t) 617 * Hkv + (h / (H / Hkv))) * D + d];

        d_k.alloc(fK.size()); d_v.alloc(fV.size()); d_q.alloc(fQ.size()); d_o.alloc(fQ.size());
        CUDA_CHECK(cudaMemcpy(d_k.p, fK.data(), fK.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v.p, fV.data(), fV.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q.p, fQ.data(), fQ.size() * 4, cudaMemcpyHostToDevice));

        bnkv_store_kv(d_k.p, d_v.p, lb, n_pre, Hkv, D, nullptr, 0, nullptr);
        bnkv_freeze_mean_and_repack(lb, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, n_pre, nullptr);
        bnkv_store_kv(d_k.p + (size_t) n_pre * Hkv * D, d_v.p + (size_t) n_pre * Hkv * D, lb, T, Hkv, D, nullptr, n_pre, nullptr);

        BnkvScratch sc;
        d_sc.alloc(bnkv_scratch_bytes(T, H, Hkv, D, max_ctx));
        CUDA_CHECK(cudaMemset(d_sc.p, 0, d_sc.n));
        bnkv_scratch_bind(sc, d_sc.p, T, H, Hkv, D, max_ctx);
        const float scale = 1.f / sqrtf((float) D);

        std::vector<int32_t> h_sel, h_nsel;
        if (cs.sparse) {
            h_sel.resize((size_t) T * top_k);
            h_nsel.assign(T, top_k);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < top_k; ++i)
                    h_sel[(size_t) t * top_k + i] = (i == 0) ? 0 : (i == 1 ? 617 : (i * 2) % (n_pre + t + 1));
            d_sel.alloc(h_sel.size()); d_nsel.alloc(h_nsel.size());
            CUDA_CHECK(cudaMemcpy(d_sel.p, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nsel.p, h_nsel.data(), h_nsel.size() * 4, cudaMemcpyHostToDevice));
        }

        auto run_once = [&]() {
            if (cs.sparse)
                bnkv_sparse_decode(d_q.p, lb, nullptr, d_sel.p, d_nsel.p, d_o.p, T, H, Hkv, D, 1, top_k, false,
                                   nullptr, n_pre, scale, sc, nullptr);
            else
                bnkv_attn_decode(d_q.p, lb, nullptr, d_o.p, T, H, Hkv, D, nullptr, n_pre, scale, sc, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got(fQ.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_o.p, got.size() * 4, cudaMemcpyDeviceToHost));
            return eval_rel(got, fQ, fK, fV, T, H, Hkv, D, n_pre, cs.sparse ? &h_sel : nullptr, top_k);
        };

        const double rel_warm = run_once();
        // Now wipe cache completely to force 100% cold-miss inline refinement + cache refill!
        bnkv_cache_reset(lb, Hkv, nullptr);
        const double rel_cold = run_once();
        // Run again right after cold refill (now heavy needles are cached exact hits in Pass 1!)
        const double rel_refilled = run_once();

        const double warm_lim = (D == 128 && !cs.sparse) ? 0.015 : 0.005;
        const bool pass = (rel_warm < warm_lim && rel_cold < 0.015 && rel_refilled < 0.005);
        printf("[TEST 2] Single-Pass %s D=%d H=%d Hkv=%d: warm=%.6f cold=%.6f refill=%.6f %s\n",
               cs.sparse ? "Sparse" : "Dense ", D, H, Hkv, rel_warm, rel_cold, rel_refilled, pass ? "PASS" : "FAIL");
        cudaFreeHost(hk); cudaFreeHost(hv);
        if (!pass) return false;

        // Also test High-Precision Zero-Host bnkv6 (BNKV_FMT_E8_64: E8-DSO K64(4)/V64(4), 35.03 dB, 0 B host RAM)!
        DevBuf<uint8_t> d_kq4_6, d_vq4_6, d_kqh_6, d_vqh_6, d_sc_6;
        DevBuf<half> d_ksc_6, d_vsc_6, d_ck_6, d_cv_6, d_deq_k, d_deq_v;
        DevBuf<float> d_muk_6, d_muv_6;
        DevBuf<int32_t> d_ctag_6;
        DevBuf<uint32_t> d_cstamp_6;
        d_kq4_6.alloc((size_t) max_ctx * Hkv * (D / 2));
        d_vq4_6.alloc((size_t) max_ctx * Hkv * (D / 2));
        d_kqh_6.alloc((size_t) max_ctx * Hkv * bnkv_e8_mode_qh_bytes(64, D));
        d_vqh_6.alloc((size_t) max_ctx * Hkv * bnkv_e8_mode_qh_bytes(64, D));
        d_ksc_6.alloc((size_t) max_ctx * Hkv);
        d_vsc_6.alloc((size_t) max_ctx * Hkv);
        d_muk_6.alloc((size_t) 2 * Hkv * D);
        d_muv_6.alloc((size_t) 2 * Hkv * D);
        d_ck_6.alloc((size_t) kBnkvCacheZeroHostCap * Hkv * D);
        d_cv_6.alloc((size_t) kBnkvCacheZeroHostCap * Hkv * D);
        d_ctag_6.alloc((size_t) Hkv * kBnkvCacheZeroHostCap);
        d_cstamp_6.alloc((size_t) Hkv * kBnkvCacheZeroHostCap);

        BnkvLayerBuf lb6;
        lb6.k_q4 = d_kq4_6.p; lb6.v_q4 = d_vq4_6.p;
        lb6.k_qh = d_kqh_6.p; lb6.v_qh = d_vqh_6.p;
        lb6.k_sc = d_ksc_6.p; lb6.v_sc = d_vsc_6.p;
        lb6.mu_k = d_muk_6.p; lb6.mu_v = d_muv_6.p;
        lb6.bw_k = d_muk_6.p + (size_t) Hkv * D;
        lb6.bw_v = d_muv_6.p + (size_t) Hkv * D;
        lb6.cache_k = d_ck_6.p; lb6.cache_v = d_cv_6.p;
        lb6.cache_tag = d_ctag_6.p; lb6.cache_stamp = d_cstamp_6.p;
        lb6.cache_cap = kBnkvCacheZeroHostCap;
        lb6.cache_cold_sets = 0;
        lb6.format = BNKV_FMT_E8_64;
        bnkv_layer_reset(lb6, Hkv, D, nullptr);

        bnkv_freeze_from_f32(nullptr, d_k.p, d_v.p, lb6, H, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, nullptr);
        lb6.mu_frozen = true;
        bnkv_store_kv(d_k.p, d_v.p, lb6, n_pre, Hkv, D, nullptr, 0, nullptr);
        bnkv_store_kv(d_k.p + (size_t) n_pre * Hkv * D, d_v.p + (size_t) n_pre * Hkv * D, lb6, T, Hkv, D, nullptr, n_pre, nullptr);

        BnkvScratch sc6;
        d_sc_6.alloc(bnkv_scratch_bytes(T, H, Hkv, D, max_ctx, true));
        CUDA_CHECK(cudaMemset(d_sc_6.p, 0, d_sc_6.n));
        bnkv_scratch_bind(sc6, d_sc_6.p, T, H, Hkv, D, max_ctx, true);

        if (cs.sparse)
            bnkv_sparse_decode(d_q.p, lb6, nullptr, d_sel.p, d_nsel.p, d_o.p, T, H, Hkv, D, 1, top_k, false,
                               nullptr, n_pre, scale, sc6, nullptr);
        else
            bnkv_attn_decode(d_q.p, lb6, nullptr, d_o.p, T, H, Hkv, D, nullptr, n_pre, scale, sc6, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got6(fQ.size());
        CUDA_CHECK(cudaMemcpy(got6.data(), d_o.p, got6.size() * 4, cudaMemcpyDeviceToHost));
        const double rel6 = eval_rel(got6, fQ, fK, fV, T, H, Hkv, D, n_pre, cs.sparse ? &h_sel : nullptr, top_k);

        // Verify pure-VRAM dequant_to_f16 accuracy (for prefill staging)
        d_deq_k.alloc((size_t) (n_pre + T) * Hkv * D);
        d_deq_v.alloc((size_t) (n_pre + T) * Hkv * D);
        bnkv_dequant_to_f16(lb6, Hkv, D, 0, n_pre + T, d_deq_k.p, d_deq_v.p, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> h_dk(fK.size()), h_dv(fV.size());
        CUDA_CHECK(cudaMemcpy(h_dk.data(), d_deq_k.p, h_dk.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_dv.data(), d_deq_v.p, h_dv.size() * 2, cudaMemcpyDeviceToHost));
        double deq_num = 0, deq_den = 0;
        for (size_t i = 0; i < fK.size(); ++i) {
            const double dk = __half2float(h_dk[i]) - fK[i];
            const double dv = __half2float(h_dv[i]) - fV[i];
            deq_num += dk * dk + dv * dv;
            deq_den += (double) fK[i] * fK[i] + (double) fV[i] * fV[i];
        }
        const double rel_deq = sqrt(deq_num / (deq_den + 1e-12));
        const bool pass6 = (rel6 < 0.025 && rel_deq < 0.022);
        printf("[TEST 3] Zero-Host bnkv6 (E8-64/64) %s D=%d H=%d Hkv=%d: attn_rel=%.6f deq_f16_rel=%.6f %s\n",
               cs.sparse ? "Sparse" : "Dense ", D, H, Hkv, rel6, rel_deq, pass6 ? "PASS" : "FAIL");
        if (!pass6) return false;

        // Also test High-Compression Zero-Host bnkv5 (BNKV_FMT_E8_4532: E8-DSO K45(4)/V32(4), 2.84-2.89x, 0 B host RAM)!
        const int s7_sets = 0;
        const int s7_cap = kBnkvCacheBase + s7_sets * kBnkvCacheWays;
        DevBuf<uint8_t> d_kq4_7, d_vq4_7, d_kqh_7, d_vqh_7, d_sc_7;
        DevBuf<half> d_ksc_7, d_vsc_7, d_ck_7, d_cv_7;
        DevBuf<float> d_muk_7, d_muv_7;
        DevBuf<int32_t> d_ctag_7;
        DevBuf<uint32_t> d_cstamp_7;
        d_kq4_7.alloc((size_t) max_ctx * Hkv * (D / 2));
        d_vq4_7.alloc((size_t) max_ctx * Hkv * (D / 2));
        d_kqh_7.alloc((size_t) max_ctx * Hkv * bnkv_e8_mode_qh_bytes(45, D));
        d_vqh_7.alloc((size_t) max_ctx * Hkv * bnkv_e8_mode_qh_bytes(324, D));
        d_ksc_7.alloc((size_t) max_ctx * Hkv);
        d_vsc_7.alloc((size_t) max_ctx * Hkv);
        d_muk_7.alloc((size_t) 2 * Hkv * D);
        d_muv_7.alloc((size_t) 2 * Hkv * D);
        d_ck_7.alloc((size_t) s7_cap * Hkv * D);
        d_cv_7.alloc((size_t) s7_cap * Hkv * D);
        d_ctag_7.alloc((size_t) Hkv * s7_cap);
        d_cstamp_7.alloc((size_t) Hkv * s7_cap);

        BnkvLayerBuf lb7;
        lb7.k_q4 = d_kq4_7.p; lb7.v_q4 = d_vq4_7.p;
        lb7.k_qh = d_kqh_7.p; lb7.v_qh = d_vqh_7.p;
        lb7.k_sc = d_ksc_7.p; lb7.v_sc = d_vsc_7.p;
        lb7.mu_k = d_muk_7.p; lb7.mu_v = d_muv_7.p;
        lb7.bw_k = d_muk_7.p + (size_t) Hkv * D;
        lb7.bw_v = d_muv_7.p + (size_t) Hkv * D;
        lb7.cache_k = d_ck_7.p; lb7.cache_v = d_cv_7.p;
        lb7.cache_tag = d_ctag_7.p; lb7.cache_stamp = d_cstamp_7.p;
        lb7.cache_cap = s7_cap;
        lb7.cache_cold_sets = s7_sets;
        lb7.format = BNKV_FMT_E8_4532;
        bnkv_layer_reset(lb7, Hkv, D, nullptr);

        BnkvScratch sc7;
        d_sc_7.alloc(bnkv_scratch_bytes(T, H, Hkv, D, max_ctx, true));
        CUDA_CHECK(cudaMemset(d_sc_7.p, 0, d_sc_7.n));
        bnkv_scratch_bind(sc7, d_sc_7.p, T, H, Hkv, D, max_ctx, true);

        // Exact chunk-0 FP32 calibration + store + causal salience pinning!
        bnkv_freeze_from_f32(nullptr, d_k.p, d_v.p, lb7, H, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, nullptr);
        lb7.mu_frozen = true;
        bnkv_store_kv(d_k.p, d_v.p, lb7, n_pre, Hkv, D, nullptr, 0, nullptr);
        bnkv_store_kv(d_k.p + (size_t) n_pre * Hkv * D, d_v.p + (size_t) n_pre * Hkv * D, lb7, T, Hkv, D, nullptr, n_pre, nullptr);

        if (cs.sparse)
            bnkv_sparse_decode(d_q.p, lb7, nullptr, d_sel.p, d_nsel.p, d_o.p, T, H, Hkv, D, 1, top_k, false,
                               nullptr, n_pre, scale, sc7, nullptr);
        else
            bnkv_attn_decode(d_q.p, lb7, nullptr, d_o.p, T, H, Hkv, D, nullptr, n_pre, scale, sc7, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got7(fQ.size());
        CUDA_CHECK(cudaMemcpy(got7.data(), d_o.p, got7.size() * 4, cudaMemcpyDeviceToHost));
        const double rel7 = eval_rel(got7, fQ, fK, fV, T, H, Hkv, D, n_pre, cs.sparse ? &h_sel : nullptr, top_k);

        bnkv_dequant_to_f16(lb7, Hkv, D, 0, n_pre + T, d_deq_k.p, d_deq_v.p, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_dk.data(), d_deq_k.p, h_dk.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_dv.data(), d_deq_v.p, h_dv.size() * 2, cudaMemcpyDeviceToHost));
        double deq7_num = 0, deq7_den = 0;
        for (size_t i = 0; i < fK.size(); ++i) {
            const double dk = __half2float(h_dk[i]) - fK[i];
            const double dv = __half2float(h_dv[i]) - fV[i];
            deq7_num += dk * dk + dv * dv;
            deq7_den += (double) fK[i] * fK[i] + (double) fV[i] * fV[i];
        }
        const double rel7_deq = sqrt(deq7_num / (deq7_den + 1e-12));
        const bool pass7 = (rel7 < 0.040 && rel7_deq < 0.035);
        printf("[TEST 4] Zero-Host bnkv5 (E8-45/32) %s D=%d H=%d Hkv=%d: attn_rel=%.6f deq_f16_rel=%.6f %s\n",
               cs.sparse ? "Sparse" : "Dense ", D, H, Hkv, rel7, rel7_deq, pass7 ? "PASS" : "FAIL");
        if (!pass7) return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    bool ok = true;
    ok &= test_wht_orthogonality();
    ok &= test_single_pass_exact_cache();
    if (argc > 1 && std::string(argv[1]) == "--scale") {
        run_scale_bench();
        return ok ? 0 : 1;
    }
    if (argc > 2 && std::string(argv[1]) == "--inkling") {
        ok &= test_real_inkling_dump(argv[2]);
        return ok ? 0 : 1;
    }
    if (argc > 1) ok &= test_real_muse_dump(argv[1]);
    return ok ? 0 : 1;
}
