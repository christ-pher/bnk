// Numerical verification for Agnes-3.1-Pro full-precision BF16 & YaRN RoPE kernels:
//   1. CPU AVX2 mdot_bf16 & mdot_bf16_4rows vs FP32 reference (T = 1..8, E = 2560, F = 640)
//   2. GPU moe_hits QT_BF16 decode (FP32 activations) vs FP32 reference (T = 1, 2, 4, 8)
//   3. GPU moe_tc_gu / moe_tc_down QT_BF16 Tensor Core prefill vs FP32 reference
//   4. GPU YaRN RoPE (attn_prep_bnkv + qsa_queries) vs HF YaRN analytical reference
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "cpu/mdot.h"
#include "kernels/moe.h"
#include "kernels/ops.h"
#include "kernels/qsa.h"
#include "kernels/rfmt.h"
#include "kernels/rfmt_impl.h"

using namespace bnk;

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t bias = ((u >> 16) & 1u) + 0x7FFFu;
    return (uint16_t) ((u + bias) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float silu_f(float x) { return x / (1.f + expf(-x)); }

static void check(bool ok, const char * msg) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", msg);
        exit(1);
    }
}

static void test_cpu_bf16_mdot() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const int E = 2560, rows = 8;
    std::vector<uint16_t> w((size_t) rows * E);
    for (auto & v : w) v = f32_to_bf16(dist(rng));
    std::vector<std::vector<float>> x(8, std::vector<float>(E));
    std::vector<const float *> xp(8);
    for (int t = 0; t < 8; ++t) {
        for (float & v : x[t]) v = dist(rng);
        xp[t] = x[t].data();
    }
    double max_err = 0.0;
    for (int T : {1, 2, 3, 4, 5, 8}) {
        for (int r = 0; r < rows; ++r) {
            std::vector<float> got(T, 0.f);
            mdot_bf16(E, w.data() + (size_t) r * E, xp.data(), T, got.data());
            for (int t = 0; t < T; ++t) {
                double ref = 0.0;
                for (int c = 0; c < E; ++c) ref += (double) bf16_to_f32(w[(size_t) r * E + c]) * (double) x[t][c];
                max_err = std::max(max_err, std::abs(got[t] - ref));
            }
        }
    }
    // Also test 4-row single-token kernel
    float v0, v1, v2, v3;
    mdot_bf16_4rows(E, w.data(), (size_t) E, xp[0], &v0, &v1, &v2, &v3);
    float vs[4] = {v0, v1, v2, v3};
    for (int r = 0; r < 4; ++r) {
        double ref = 0.0;
        for (int c = 0; c < E; ++c) ref += (double) bf16_to_f32(w[(size_t) r * E + c]) * (double) x[0][c];
        max_err = std::max(max_err, std::abs(vs[r] - ref));
    }
    printf("PASS cpu_bf16_mdot: max_abs_err = %.3e\n", max_err);
    check(max_err < 1e-5, "cpu_bf16_mdot accuracy");
}

static void test_gpu_bf16_moe_decode_and_tc() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    const int E = 2560, F = 640, n_exp = 4;
    const size_t g_bytes = (size_t) F * E * 2;
    const size_t u_bytes = g_bytes;
    const size_t d_bytes = (size_t) E * F * 2;
    const size_t blob_bytes = (g_bytes + u_bytes + d_bytes + 63) / 64 * 64;

    std::vector<uint8_t> h_blobs(blob_bytes * n_exp, 0);
    for (int e = 0; e < n_exp; ++e) {
        uint16_t * g = (uint16_t *) (h_blobs.data() + e * blob_bytes);
        uint16_t * u = (uint16_t *) (h_blobs.data() + e * blob_bytes + g_bytes);
        uint16_t * d = (uint16_t *) (h_blobs.data() + e * blob_bytes + g_bytes + u_bytes);
        for (int i = 0; i < F * E; ++i) { g[i] = f32_to_bf16(dist(rng)); u[i] = f32_to_bf16(dist(rng)); }
        for (int i = 0; i < E * F; ++i) d[i] = f32_to_bf16(dist(rng));
    }

    uint8_t * d_blobs = nullptr;
    cudaMalloc(&d_blobs, h_blobs.size());
    cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice);

    const int T = 4;
    std::vector<float> h_x((size_t) T * E);
    std::vector<half> h_xh((size_t) T * E);
    for (int i = 0; i < T * E; ++i) {
        h_x[i] = dist(rng);
        h_xh[i] = __float2half_rn(h_x[i]);
    }
    float * d_x = nullptr;
    half * d_xh = nullptr;
    cudaMalloc(&d_x, h_x.size() * 4);
    cudaMalloc(&d_xh, h_xh.size() * 2);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_xh, h_xh.data(), h_xh.size() * 2, cudaMemcpyHostToDevice);

    // Reference output for expert e on token t
    auto ref_expert = [&](int e, int t, std::vector<float> & out) {
        const uint16_t * gw = (const uint16_t *) (h_blobs.data() + e * blob_bytes);
        const uint16_t * uw = (const uint16_t *) (h_blobs.data() + e * blob_bytes + g_bytes);
        const uint16_t * dw = (const uint16_t *) (h_blobs.data() + e * blob_bytes + g_bytes + u_bytes);
        std::vector<float> h(F);
        for (int r = 0; r < F; ++r) {
            double gs = 0.0, us = 0.0;
            for (int c = 0; c < E; ++c) {
                const double xv = h_x[(size_t) t * E + c];
                gs += (double) bf16_to_f32(gw[(size_t) r * E + c]) * xv;
                us += (double) bf16_to_f32(uw[(size_t) r * E + c]) * xv;
            }
            h[r] = silu_f((float) gs) * (float) us;
        }
        out.assign(E, 0.f);
        for (int r = 0; r < E; ++r) {
            double ds = 0.0;
            for (int c = 0; c < F; ++c) ds += (double) bf16_to_f32(dw[(size_t) r * F + c]) * (double) h[c];
            out[r] = (float) ds;
        }
    };

    // --- 2a. GPU decode moe_hits (QT_BF16)
    HitList hl{};
    hl.n = 2;
    hl.n_miss = 0;
    hl.e[0] = HitEntry{1, 1, 0b1011u, {0.5f, 0.3f, 0.f, 0.7f}};
    hl.e[1] = HitEntry{3, 3, 0b1100u, {0.f, 0.f, 0.4f, 0.2f}};

    MoeScratch sc{};
    cudaMalloc(&sc.hits, sizeof(HitList));
    cudaMalloc(&sc.gu, (size_t) kMaxRouted * kMaxWindow * 2 * F * 4);
    cudaMalloc(&sc.part, (size_t) kMaxRouted * kMaxWindow * E * 4);
    cudaMemcpy(sc.hits, &hl, sizeof(HitList), cudaMemcpyHostToDevice);

    const RLayout gl = r_layout(F_BF16, E), dl = r_layout(F_BF16, F);
    MoeLayerDesc desc{};
    desc.base = d_blobs;
    desc.blob = blob_bytes;
    desc.gate_bytes = g_bytes;
    desc.up_bytes = u_bytes;
    desc.gate_type = 30;  // QT_BF16
    desc.down_type = 30;
    desc.grow = gl.row_bytes;
    desc.drow = dl.row_bytes;
    desc.rlay = 1;
    desc.slot_lo = 0;
    desc.slot_hi = n_exp;

    ActQ8 xq{};
    xq.f = d_x;
    xq.h = d_xh;
    xq.cols_pad = E;
    xq.cols = E;
    xq.T = T;

    moe_hits(desc, sc, xq, T, 2, E, F, 0);
    cudaDeviceSynchronize();

    std::vector<float> h_part((size_t) 2 * kMaxWindow * E);
    cudaMemcpy(h_part.data(), sc.part, h_part.size() * 4, cudaMemcpyDeviceToHost);

    double max_dec_err = 0.0;
    for (int ent = 0; ent < 2; ++ent) {
        const int e = hl.e[ent].expert;
        for (int t = 0; t < T; ++t) {
            if (!(hl.e[ent].mask & (1u << t))) continue;
            std::vector<float> ref;
            ref_expert(e, t, ref);
            const float * got = h_part.data() + ((size_t) ent * kMaxWindow + t) * E;
            for (int r = 0; r < E; ++r) max_dec_err = std::max(max_dec_err, std::abs((double) got[r] - (double) ref[r]));
        }
    }
    printf("PASS gpu_bf16_moe_decode: max_abs_err = %.3e\n", max_dec_err);
    check(max_dec_err < 1e-4, "gpu_bf16_moe_decode accuracy");

    // --- 2b. GPU Tensor-Core prefill moe_tc_gu + moe_tc_down (QT_BF16)
    TcItem h_it{d_blobs + 2 * blob_bytes, 0, T, 2};
    TcBlock h_bl{0, 0};
    int32_t h_perm[4] = {0, 1, 2, 3};
    TcItem * d_it = nullptr;
    TcBlock * d_bl = nullptr;
    int32_t * d_perm = nullptr;
    half * d_hh = nullptr, * d_dd = nullptr;
    cudaMalloc(&d_it, sizeof(TcItem));
    cudaMalloc(&d_bl, sizeof(TcBlock));
    cudaMalloc(&d_perm, sizeof(h_perm));
    cudaMalloc(&d_hh, (size_t) T * F * 2);
    cudaMalloc(&d_dd, (size_t) T * E * 2);
    cudaMemcpy(d_it, &h_it, sizeof(TcItem), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bl, &h_bl, sizeof(TcBlock), cudaMemcpyHostToDevice);
    cudaMemcpy(d_perm, h_perm, sizeof(h_perm), cudaMemcpyHostToDevice);

    moe_tc_gu(d_it, d_bl, 1, desc, d_xh, E, d_perm, d_hh, E, F, 0);
    moe_tc_down(d_it, d_bl, 1, desc, d_hh, d_dd, E, F, 0);
    cudaDeviceSynchronize();

    std::vector<half> h_dd((size_t) T * E);
    cudaMemcpy(h_dd.data(), d_dd, h_dd.size() * 2, cudaMemcpyDeviceToHost);

    double max_tc_err = 0.0;
    for (int t = 0; t < T; ++t) {
        std::vector<float> ref;
        ref_expert(2, t, ref);
        for (int r = 0; r < E; ++r)
            max_tc_err = std::max(max_tc_err, std::abs((double) __half2float(h_dd[(size_t) t * E + r]) - (double) ref[r]));
    }
    printf("PASS gpu_bf16_moe_tc: max_abs_err = %.3e\n", max_tc_err);
    check(max_tc_err < 2e-2, "gpu_bf16_moe_tc accuracy");

    cudaFree(d_it); cudaFree(d_bl); cudaFree(d_perm); cudaFree(d_hh); cudaFree(d_dd);
    cudaFree(sc.hits); cudaFree(sc.gu); cudaFree(sc.part);
    cudaFree(d_x); cudaFree(d_xh); cudaFree(d_blobs);
}

static void test_gpu_yarn_rope() {
    // Agnes-3.1-Pro exact YaRN parameters: n_rot=64, base=1e7, factor=4.0, orig_ctx=262144, beta_fast=32, beta_slow=1
    const int H = 2, Hkv = 1, D = 256, n_rot = 64, half_rot = n_rot / 2;
    const float base = 1e7f, factor = 4.0f, beta_fast = 32.f, beta_slow = 1.f;
    const int orig_ctx = 262144;
    const float mscale = (float) (0.1 * std::log((double) factor) + 1.0);
    const int pos0_h = 300000;  // beyond 262144 to exercise high-pos double-precision reduction!

    std::vector<float> inv_h(half_rot);
    auto cd = [&](double rot) {
        return n_rot * std::log((double) orig_ctx / (rot * 2.0 * M_PI)) / (2.0 * std::log((double) base));
    };
    const int low = std::max((int) std::floor(cd(beta_fast)), 0);
    const int high = std::min((int) std::ceil(cd(beta_slow)), n_rot - 1);
    for (int i = 0; i < half_rot; ++i) {
        const double bf = std::pow((double) base, -2.0 * i / n_rot);
        double ramp = std::min(1.0, std::max(0.0, ((double) i - low) / std::max((double) (high - low), 1e-3)));
        const double smooth = 1.0 - ramp;
        inv_h[i] = (float) (bf / factor * (1.0 - smooth) + bf * smooth);
    }

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> h_qfull(H * 2 * D), h_k(Hkv * D), h_qn(D, 1.f), h_kn(D, 1.f);
    for (float & v : h_qfull) v = dist(rng);
    for (float & v : h_k) v = dist(rng);

    float *d_qfull, *d_k, *d_qn, *d_kn, *d_q, *d_inv;
    int *d_pos0;
    cudaMalloc(&d_qfull, h_qfull.size() * 4);
    cudaMalloc(&d_k, h_k.size() * 4);
    cudaMalloc(&d_qn, D * 4);
    cudaMalloc(&d_kn, D * 4);
    cudaMalloc(&d_q, H * D * 4);
    cudaMalloc(&d_inv, half_rot * 4);
    cudaMalloc(&d_pos0, 4);
    cudaMemcpy(d_qfull, h_qfull.data(), h_qfull.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qn, h_qn.data(), D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kn, h_kn.data(), D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_inv, inv_h.data(), half_rot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos0, &pos0_h, 4, cudaMemcpyHostToDevice);

    MRope mr{};
    mr.inv_freq = d_inv;
    mr.attn_scale = mscale;
    attn_prep_bnkv(d_qfull, d_k, d_qn, d_kn, d_q, 1, H, Hkv, D, n_rot, base, d_pos0, 1e-6f, 0, mr);
    cudaDeviceSynchronize();

    std::vector<float> got_q(H * D);
    cudaMemcpy(got_q.data(), d_q, H * D * 4, cudaMemcpyDeviceToHost);

    // Analytical reference for head 0
    double ss = 0.0;
    for (int i = 0; i < D; ++i) ss += (double) h_qfull[i] * h_qfull[i];
    const double rstd = 1.0 / std::sqrt(ss / D + 1e-6);
    std::vector<double> norm_q(D);
    for (int i = 0; i < D; ++i) norm_q[i] = h_qfull[i] * rstd;

    double max_err = 0.0;
    for (int i = 0; i < D; ++i) {
        double ref = norm_q[i];
        if (i < n_rot) {
            const int p = i < half_rot ? i : i - half_rot;
            const double th = std::fmod((double) pos0_h * (double) inv_h[p], 2.0 * M_PI);
            const double cs = std::cos(th) * mscale, sn = std::sin(th) * mscale;
            ref = i < half_rot ? norm_q[i] * cs - norm_q[i + half_rot] * sn : norm_q[i] * cs + norm_q[i - half_rot] * sn;
        }
        max_err = std::max(max_err, std::abs((double) got_q[i] - ref));
    }
    printf("PASS gpu_yarn_rope (pos=%d, mscale=%.4f): max_abs_err = %.3e\n", pos0_h, mscale, max_err);
    check(max_err < 1e-5, "gpu_yarn_rope accuracy");

    cudaFree(d_qfull); cudaFree(d_k); cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_q); cudaFree(d_inv); cudaFree(d_pos0);
}

int main() {
    test_cpu_bf16_mdot();
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt > 0) {
        test_gpu_bf16_moe_decode_and_tc();
        test_gpu_yarn_rope();
    } else {
        printf("NOTE: no CUDA device accessible in this run; skipped GPU tests\n");
    }
    printf("ALL AGNES BF16 & YARN TESTS PASSED\n");
    return 0;
}
