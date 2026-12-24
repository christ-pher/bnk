// Microbenchmark + accuracy check for Muse-Glimmer-1.5-30B prefill kernels on V100 (TP=2 per-GPU shapes):
//   1. muse_attn_prefill (H=16, Hkv=1, D=128): global causal @ 4K..128K, 70K follow-ups (N=64..1541), SWA w=2048
//   2. TP=2 P2P exchange + down GEMM (M=6656, K=9984, N=2048): FP32+read vs FP16+posted-write vs N-sliced overlap
//   3. Attention Q/Gate/K/V GEMMs (4 separate vs wq_gate+wkv vs 4-way) and FP32 vs FP16 gu + SwiGLU
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "dense/dense_dflash_ops.h"
#include "kernels/gemm.h"
#include "kernels/ops.h"
#include "muse/muse_ops.h"

using namespace bnk;

#define CK(x)                                                                                 \
    do {                                                                                      \
        auto e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                              \
            fprintf(stderr, "%s:%d CUDA error %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            exit(1);                                                                          \
        }                                                                                     \
    } while (0)

#define CKB(x)                                                                     \
    do {                                                                           \
        auto s_ = (x);                                                             \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                         \
            fprintf(stderr, "%s:%d cuBLAS error %d\n", __FILE__, __LINE__, (int) s_); \
            exit(1);                                                               \
        }                                                                          \
    } while (0)

// Exact CPU reference for a few sample (t, h) rows to verify accuracy against FP64
static void verify_attn(const std::vector<float> & hq, const std::vector<float> & hg, const std::vector<half> & hk,
                        const std::vector<half> & hv, const std::vector<half> & ho16, int N, int H, int Hkv, int D,
                        int pos0, int window, int ring, float scale, const char * label) {
    double max_abs = 0.0, sq_err = 0.0, sq_ref = 0.0;
    const int step_t = std::max(1, N / 16);
    for (int t = 0; t < N; t += step_t) {
        const int qpos = pos0 + t;
        const int lo = window > 0 ? std::max(0, qpos - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int hk_idx = h / (H / Hkv);
            const float * qr = hq.data() + ((size_t) t * H + h) * D;
            const float * gr = hg.data() + ((size_t) t * H + h) * D;
            std::vector<double> scores(qpos - lo + 1);
            double mx = -1e300;
            for (int k = lo; k <= qpos; ++k) {
                const int cell = ring > 0 ? (k % ring) : k;
                const half * kr = hk.data() + ((size_t) cell * Hkv + hk_idx) * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += (double) qr[d] * (double) __half2float(kr[d]);
                dot *= (double) scale;
                scores[k - lo] = dot;
                if (dot > mx) mx = dot;
            }
            double sum = 0.0;
            for (double & s : scores) {
                s = std::exp(s - mx);
                sum += s;
            }
            std::vector<double> acc(D, 0.0);
            for (int k = lo; k <= qpos; ++k) {
                const int cell = ring > 0 ? (k % ring) : k;
                const half * vr = hv.data() + ((size_t) cell * Hkv + hk_idx) * D;
                const double w = scores[k - lo] / sum;
                for (int d = 0; d < D; ++d) acc[d] += w * (double) __half2float(vr[d]);
            }
            for (int d = 0; d < D; ++d) {
                const double sig = 1.0 / (1.0 + std::exp(-(double) gr[d]));
                const double ref = acc[d] * sig;
                const double got = (double) __half2float(ho16[((size_t) t * H + h) * D + d]);
                const double err = std::fabs(got - ref);
                if (err > max_abs) max_abs = err;
                sq_err += err * err;
                sq_ref += ref * ref;
            }
        }
    }
    const double rel_rms = std::sqrt(sq_err / (sq_ref + 1e-30));
    printf("  verify %-28s max_abs=%.4e  rel_rms=%.4e  %s\n", label, max_abs, rel_rms,
           rel_rms < 5e-3 ? "PASS" : "FAIL");
    if (rel_rms >= 5e-3) exit(2);
}

static void bench_attention() {
    printf("=== 1. Muse Prefill Attention (H=16, Hkv=1, D=128, FP16 KV, gated -> FP16) ===\n");
    const int H = 16, Hkv = 1, D = 128;
    const float scale = 1.f / sqrtf((float) D);
    const int maxN = 2048, maxCtx = 131072;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 0.5f);

    std::vector<float> hq((size_t) maxN * H * D), hg((size_t) maxN * H * D);
    for (auto & x : hq) x = nd(rng);
    for (auto & x : hg) x = nd(rng);
    std::vector<half> hk((size_t) maxCtx * Hkv * D), hv((size_t) maxCtx * Hkv * D);
    for (size_t i = 0; i < hk.size(); ++i) {
        hk[i] = __float2half(nd(rng));
        hv[i] = __float2half(nd(rng));
    }

    float *dq, *dg, *dscr;
    half *dk, *dv, *do16;
    const size_t scr_floats = 16ull << 20;  // 64 MB (MuseEngine reuses pf_.sgu = 163 MB)
    CK(cudaMalloc(&dq, hq.size() * sizeof(float)));
    CK(cudaMalloc(&dg, hg.size() * sizeof(float)));
    CK(cudaMalloc(&dscr, scr_floats * sizeof(float)));
    CK(cudaMalloc(&dk, hk.size() * sizeof(half)));
    CK(cudaMalloc(&dv, hv.size() * sizeof(half)));
    CK(cudaMalloc(&do16, (size_t) maxN * H * D * sizeof(half)));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dg, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(half), cudaMemcpyHostToDevice));

    // Accuracy checks
    struct VCase { const char * name; int N, pos0, win, ring; };
    const VCase vcases[] = {
        {"global N=257 pos0=513", 257, 513, 0, 0},
        {"global N=662 pos0=4096", 662, 4096, 0, 0},
        {"global N=64  pos0=8192", 64, 8192, 0, 0},
        {"SWA    N=300 pos0=4000", 300, 4000, 2048, 4160},
    };
    for (const auto & vc : vcases) {
        CK(cudaMemset(do16, 0, (size_t) vc.N * H * D * sizeof(half)));
        muse_attn_prefill(dq, dk, dv, dg, nullptr, vc.N, H, Hkv, D, vc.pos0, vc.win, vc.ring, scale, 0, do16, dscr, scr_floats);
        CK(cudaDeviceSynchronize());
        std::vector<half> ho16((size_t) vc.N * H * D);
        CK(cudaMemcpy(ho16.data(), do16, ho16.size() * sizeof(half), cudaMemcpyDeviceToHost));
        verify_attn(hq, hg, hk, hv, ho16, vc.N, H, Hkv, D, vc.pos0, vc.win, vc.ring, scale, vc.name);
    }

    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    auto run_case = [&](const char * label, int N, int pos0, int win, int ring, int reps) {
        muse_attn_prefill(dq, dk, dv, dg, nullptr, N, H, Hkv, D, pos0, win, ring, scale, 0, do16, dscr, scr_floats);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(a));
        for (int r = 0; r < reps; ++r)
            muse_attn_prefill(dq, dk, dv, dg, nullptr, N, H, Hkv, D, pos0, win, ring, scale, 0, do16, dscr, scr_floats);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, a, b));
        ms /= reps;
        double pairs = 0.0;
        for (int t = 0; t < N; ++t) {
            const int qpos = pos0 + t;
            const int lo = win > 0 ? std::max(0, qpos - win + 1) : 0;
            pairs += (double) (qpos - lo + 1);
        }
        const double tflops = 4.0 * D * H * pairs / (ms * 1e9);
        printf("  %-30s %7.2f ms  %5.1f TFLOPS  (13 layers: %6.1f ms)\n", label, ms, tflops,
               ms * (win > 0 ? 39 : 13));
    };

    run_case("SWA    N=2048 w=2048 r=4160", 2048, 4096, 2048, 4160, 10);
    run_case("Global N=2048 ctx=4K", 2048, 2048, 0, 0, 10);
    run_case("Global N=2048 ctx=16K", 2048, 14336, 0, 0, 5);
    run_case("Global N=2048 ctx=64K", 2048, 63488, 0, 0, 3);
    run_case("Global N=2048 ctx=128K", 2048, 129024, 0, 0, 3);
    run_case("Follow N=64   pos0=67584", 64, 67584, 0, 0, 5);
    run_case("Follow N=256  pos0=67584", 256, 67584, 0, 0, 5);
    run_case("Follow N=662  pos0=67584", 662, 67584, 0, 0, 5);
    run_case("Follow N=1075 pos0=67584", 1075, 67584, 0, 0, 5);
    run_case("Follow N=1541 pos0=67584", 1541, 67584, 0, 0, 5);

    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaFree(dq); cudaFree(dg); cudaFree(dscr); cudaFree(dk); cudaFree(dv); cudaFree(do16);
}

static void bench_tp_p2p_overlap() {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) return;
    int ab = 0, ba = 0;
    CK(cudaDeviceCanAccessPeer(&ab, 0, 1));
    CK(cudaDeviceCanAccessPeer(&ba, 1, 0));
    if (!ab || !ba) return;

    printf("\n=== 2. TP=2 P2P Exchange + down GEMM (M=6656, K=9984, N=2048) ===\n");
    const int M = 6656, K = 9984, N = 2048;
    const size_t n_out = (size_t) N * M;
    const size_t bytes16 = n_out * sizeof(half);

    cudaStream_t st[2], cst[2];
    cudaEvent_t ev[2], cev[2][4], t0, t1;
    cublasHandle_t h[2];
    half *w[2], *x[2], *mine16[2], *peer16[2];
    float *y32[2];
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d));
        cudaError_t pe = cudaDeviceEnablePeerAccess(1 - d, 0);
        if (pe == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else CK(pe);
        CK(cudaStreamCreateWithFlags(&st[d], cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&cst[d], cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev[d], cudaEventDisableTiming));
        for (int s = 0; s < 4; ++s) CK(cudaEventCreateWithFlags(&cev[d][s], cudaEventDisableTiming));
        CKB(cublasCreate(&h[d]));
        CKB(cublasSetStream(h[d], st[d]));
        CKB(cublasSetMathMode(h[d], CUBLAS_TENSOR_OP_MATH));
        CK(cudaMalloc(&w[d], (size_t) M * K * sizeof(half)));
        CK(cudaMalloc(&x[d], (size_t) N * K * sizeof(half)));
        CK(cudaMalloc(&mine16[d], bytes16));
        CK(cudaMalloc(&peer16[d], bytes16));
        CK(cudaMalloc(&y32[d], n_out * sizeof(float)));
        CK(cudaMemset(w[d], 0, (size_t) M * K * sizeof(half)));
        CK(cudaMemset(x[d], 0, (size_t) N * K * sizeof(half)));
    }
    CK(cudaSetDevice(0));
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    const float alpha = 1.f, beta = 0.f;

    auto sync_both = [&]() {
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(st[d])); CK(cudaStreamSynchronize(cst[d])); }
        CK(cudaSetDevice(0));
    };

    auto bench_fn = [&](const char * label, auto && fn) {
        for (int i = 0; i < 3; ++i) fn();
        sync_both();
        CK(cudaSetDevice(0));
        CK(cudaEventRecord(t0, st[0]));
        const int reps = 10;
        for (int i = 0; i < reps; ++i) fn();
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaEventRecord(ev[d], st[d]));
        }
        CK(cudaSetDevice(0));
        CK(cudaStreamWaitEvent(st[0], ev[1], 0));
        CK(cudaEventRecord(t1, st[0]));
        CK(cudaEventSynchronize(t1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, t0, t1));
        ms /= reps;
        printf("  %-40s %6.2f ms/layer  (52 layers: %5.1f ms)\n", label, ms, ms * 52.0);
    };

    // Baseline: FP32 GEMM + f32_to_f16 + remote P2P read on st_
    bench_fn("Baseline: FP32 GEMM + f2h + P2P READ", [&]() {
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CKB(cublasGemmEx(h[d], CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, w[d], CUDA_R_16F, K, x[d], CUDA_R_16F, K,
                             &beta, y32[d], CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            f32_to_f16(y32[d], mine16[d], (int64_t) n_out, st[d]);
            CK(cudaEventRecord(ev[d], st[d]));
        }
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaStreamWaitEvent(st[d], ev[1 - d], 0));
            CK(cudaMemcpyAsync(peer16[d], mine16[1 - d], bytes16, cudaMemcpyDeviceToDevice, st[d]));
        }
    });

    // FP16 GEMM + serial posted P2P write
    bench_fn("FP16 GEMM + serial posted P2P WRITE", [&]() {
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CKB(cublasGemmEx(h[d], CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, w[d], CUDA_R_16F, K, x[d], CUDA_R_16F, K,
                             &beta, mine16[d], CUDA_R_16F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CK(cudaMemcpyPeerAsync(peer16[1 - d], 1 - d, mine16[d], d, bytes16, st[d]));
            CK(cudaEventRecord(ev[d], st[d]));
        }
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaStreamWaitEvent(st[d], ev[1 - d], 0));
        }
    });

    // Overlapped N-sliced FP16 GEMM + posted P2P WRITE on copy stream
    for (int ns : {2, 4}) {
        char buf[64];
        snprintf(buf, sizeof(buf), "FP16 GEMM + %d-slice overlapped P2P WRITE", ns);
        bench_fn(buf, [&]() {
            const int chunk = N / ns;
            const size_t cbytes = (size_t) chunk * M * sizeof(half);
            for (int s = 0; s < ns; ++s) {
                for (int d = 0; d < 2; ++d) {
                    CK(cudaSetDevice(d));
                    CKB(cublasGemmEx(h[d], CUBLAS_OP_T, CUBLAS_OP_N, M, chunk, K, &alpha, w[d], CUDA_R_16F, K,
                                     x[d] + (size_t) s * chunk * K, CUDA_R_16F, K, &beta,
                                     mine16[d] + (size_t) s * chunk * M, CUDA_R_16F, M, CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    CK(cudaEventRecord(cev[d][s], st[d]));
                    CK(cudaStreamWaitEvent(cst[d], cev[d][s], 0));
                    CK(cudaMemcpyPeerAsync(peer16[1 - d] + (size_t) s * chunk * M, 1 - d,
                                           mine16[d] + (size_t) s * chunk * M, d, cbytes, cst[d]));
                    if (s == ns - 1) CK(cudaEventRecord(ev[d], cst[d]));
                }
            }
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaStreamWaitEvent(st[d], ev[1 - d], 0));
            }
        });
    }

    sync_both();
    CK(cudaSetDevice(0));
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d));
        cublasDestroy(h[d]);
        for (int s = 0; s < 4; ++s) cudaEventDestroy(cev[d][s]);
        cudaEventDestroy(ev[d]);
        cudaStreamDestroy(st[d]); cudaStreamDestroy(cst[d]);
        cudaFree(w[d]); cudaFree(x[d]); cudaFree(mine16[d]); cudaFree(peer16[d]); cudaFree(y32[d]);
    }
    CK(cudaSetDevice(0));
}

static void bench_qkv_and_swiglu() {
    printf("\n=== 3. Prefill Q/Gate/K/V Stacking & FP16 gu + SwiGLU (N=2048, E=6656, FF=9984) ===\n");
    const int N = 2048, E = 6656, HD = 2048, KVD = 128, FF = 9984;
    cublasHandle_t h;
    CKB(cublasCreate(&h));
    CKB(cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH));
    half *x, *w, *y16, *out16;
    float *y32;
    CK(cudaMalloc(&x, (size_t) N * std::max(E, FF) * sizeof(half)));
    CK(cudaMalloc(&w, (size_t) (2 * FF) * E * sizeof(half)));
    CK(cudaMalloc(&y32, (size_t) N * (2 * FF) * sizeof(float)));
    CK(cudaMalloc(&y16, (size_t) N * (2 * FF) * sizeof(half)));
    CK(cudaMalloc(&out16, (size_t) N * FF * sizeof(half)));
    CK(cudaMemset(x, 0, (size_t) N * std::max(E, FF) * sizeof(half)));
    CK(cudaMemset(w, 0, (size_t) (2 * FF) * E * sizeof(half)));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const float alpha = 1.f, beta = 0.f;
    auto bench = [&](const char * label, auto && fn) {
        for (int i = 0; i < 3; ++i) fn();
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(a));
        const int reps = 10;
        for (int i = 0; i < reps; ++i) fn();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, a, b));
        ms /= reps;
        printf("  %-42s %6.2f ms/layer  (52 layers: %5.1f ms)\n", label, ms, ms * 52.0);
    };

    bench("QKV: 4 separate GEMMs (q,gate,k,v)", [&]() {
        CKB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, HD, N, E, &alpha, w, CUDA_R_16F, E, x, CUDA_R_16F, E, &beta, y32, CUDA_R_32F, HD, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CKB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, HD, N, E, &alpha, w, CUDA_R_16F, E, x, CUDA_R_16F, E, &beta, y32, CUDA_R_32F, HD, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CKB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, KVD, N, E, &alpha, w, CUDA_R_16F, E, x, CUDA_R_16F, E, &beta, y32, CUDA_R_32F, KVD, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CKB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, KVD, N, E, &alpha, w, CUDA_R_16F, E, x, CUDA_R_16F, E, &beta, y32, CUDA_R_32F, KVD, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    });
    bench("QKV: 2 stacked GEMMs (wq_gate + wkv)", [&]() {
        CKB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 2 * HD, N, E, &alpha, w, CUDA_R_16F, E, x, CUDA_R_16F, E, &beta, y32, CUDA_R_32F, 2 * HD, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CKB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 2 * KVD, N, E, &alpha, w, CUDA_R_16F, E, x, CUDA_R_16F, E, &beta, y32, CUDA_R_32F, 2 * KVD, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    });
    bench("FFN gu (FP32 out) + swiglu_strided_f16", [&]() {
        CKB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 2 * FF, N, E, &alpha, w, CUDA_R_16F, E, x, CUDA_R_16F, E, &beta, y32, CUDA_R_32F, 2 * FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        muse_swiglu_strided_f16(y32, out16, N, FF, 0);
    });
    bench("FFN gu (FP16 out) + swiglu_strided_h16", [&]() {
        CKB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 2 * FF, N, E, &alpha, w, CUDA_R_16F, E, x, CUDA_R_16F, E, &beta, y16, CUDA_R_16F, 2 * FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        muse_swiglu_strided_h16(y16, out16, N, FF, 0);
    });
    cudaEventDestroy(a); cudaEventDestroy(b);
    cublasDestroy(h);
    cudaFree(x); cudaFree(w); cudaFree(y32); cudaFree(y16); cudaFree(out16);

    // 4. Verify muse_dflash_pf_kv_store bit-exact match vs dflash_headnorm_rope + dflash_kv_store
    printf("\n=== 4. Verify muse_dflash_pf_kv_store vs dflash_headnorm_rope + dflash_kv_store ===\n");
    const int dN = 256, HKV = 8, D = 128, ring = 4096, pos0 = 137;
    const float theta = 500000.f, eps = 1e-5f;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hkv((size_t) dN * 2 * HKV * D), hk_c((size_t) dN * HKV * D), hv_c((size_t) dN * HKV * D), hkn(D);
    for (int r = 0; r < dN; ++r) {
        for (int i = 0; i < HKV * D; ++i) {
            float kv = nd(rng), vv = nd(rng);
            hkv[(size_t) r * 2 * HKV * D + i] = kv;
            hkv[(size_t) r * 2 * HKV * D + HKV * D + i] = vv;
            hk_c[(size_t) r * HKV * D + i] = kv;
            hv_c[(size_t) r * HKV * D + i] = vv;
        }
    }
    for (auto & v : hkn) v = 1.f + 0.1f * nd(rng);
    float *dkv, *dkc, *dvc, *dkn;
    half *kr1, *vr1, *kr2, *vr2;
    int *dpos0;
    CK(cudaMalloc(&dkv, hkv.size() * 4)); CK(cudaMalloc(&dkc, hk_c.size() * 4));
    CK(cudaMalloc(&dvc, hv_c.size() * 4)); CK(cudaMalloc(&dkn, D * 4));
    CK(cudaMalloc(&kr1, (size_t) ring * HKV * D * 2)); CK(cudaMalloc(&vr1, (size_t) ring * HKV * D * 2));
    CK(cudaMalloc(&kr2, (size_t) ring * HKV * D * 2)); CK(cudaMalloc(&vr2, (size_t) ring * HKV * D * 2));
    CK(cudaMalloc(&dpos0, 4));
    CK(cudaMemset(kr1, 0, (size_t) ring * HKV * D * 2)); CK(cudaMemset(vr1, 0, (size_t) ring * HKV * D * 2));
    CK(cudaMemset(kr2, 0, (size_t) ring * HKV * D * 2)); CK(cudaMemset(vr2, 0, (size_t) ring * HKV * D * 2));
    CK(cudaMemcpy(dkv, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dkc, hk_c.data(), hk_c.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dvc, hv_c.data(), hv_c.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dkn, hkn.data(), D * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dpos0, &pos0, 4, cudaMemcpyHostToDevice));

    dflash_headnorm_rope(dkc, dN, HKV, D, dkn, dpos0, theta, eps, 0);
    dflash_kv_store(dkc, dvc, kr1, vr1, dN, HKV * D, ring, dpos0, 0);
    muse_dflash_pf_kv_store(dkv, dkn, kr2, vr2, dN, HKV, D, ring, pos0, theta, eps, 0);
    CK(cudaDeviceSynchronize());

    std::vector<uint16_t> a1((size_t) ring * HKV * D), a2(a1.size()), b1(a1.size()), b2(a1.size());
    CK(cudaMemcpy(a1.data(), kr1, a1.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(a2.data(), kr2, a2.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b1.data(), vr1, b1.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b2.data(), vr2, b2.size() * 2, cudaMemcpyDeviceToHost));
    int kdiff = 0, vdiff = 0;
    for (size_t i = 0; i < a1.size(); ++i) { kdiff += (a1[i] != a2[i]); vdiff += (b1[i] != b2[i]); }
    printf("  muse_dflash_pf_kv_store bit-exact check: k_diffs=%d v_diffs=%d  %s\n", kdiff, vdiff,
           (kdiff == 0 && vdiff == 0) ? "PASS" : "FAIL");
    if (kdiff || vdiff) exit(3);
    cudaFree(dkv); cudaFree(dkc); cudaFree(dvc); cudaFree(dkn);
    cudaFree(kr1); cudaFree(vr1); cudaFree(kr2); cudaFree(vr2); cudaFree(dpos0);
}

int main() {
    bench_attention();
    bench_tp_p2p_overlap();
    bench_qkv_and_swiglu();
    return 0;
}
