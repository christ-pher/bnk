// Unit test and micro-benchmark for hot-loadable rank-1 abliteration projection kernels.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "core/util.h"
#include "kernels/ops.h"

using namespace bnk;

static void check_case(int T, int E, float alpha, bool per_row) {
    std::mt19937 rng(42 + T * 17 + E * 3 + (per_row ? 100 : 0));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> h_u(E), h_y((size_t) T * E), h_ref((size_t) T * E), h_out((size_t) T * E);
    double norm2 = 0;
    for (int i = 0; i < E; ++i) { h_u[i] = nd(rng); norm2 += (double) h_u[i] * h_u[i]; }
    const double inv = 1.0 / std::sqrt(norm2);
    for (int i = 0; i < E; ++i) h_u[i] = (float) (h_u[i] * inv);
    for (float & v : h_y) v = nd(rng);

    std::vector<float> h_alphas(T, alpha);
    if (per_row) {
        for (int t = 0; t < T; ++t) h_alphas[t] = (t % 3 == 0) ? 0.f : (t % 3 == 1 ? alpha : 1.0f);
    }

    // fp64 reference
    for (int t = 0; t < T; ++t) {
        const double a = h_alphas[t];
        if (a == 0.0) {
            memcpy(&h_ref[(size_t) t * E], &h_y[(size_t) t * E], (size_t) E * sizeof(float));
            continue;
        }
        double dot = 0.0;
        for (int i = 0; i < E; ++i) dot += (double) h_y[(size_t) t * E + i] * (double) h_u[i];
        const double sc = a * dot;
        for (int i = 0; i < E; ++i) h_ref[(size_t) t * E + i] = (float) ((double) h_y[(size_t) t * E + i] - sc * (double) h_u[i]);
    }

    float * d_y = nullptr, * d_u = nullptr, * d_a = nullptr;
    CUDA_CHECK(cudaMalloc(&d_y, h_y.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u, h_u.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, h_alphas.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), h_y.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_alphas.data(), h_alphas.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (per_row) project_out_rows_per_row(d_y, d_u, d_a, T, E, nullptr);
    else project_out_rows(d_y, d_u, T, E, alpha, nullptr);

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double max_err = 0.0;
    for (int t = 0; t < T; ++t) {
        if (h_alphas[t] == 0.f) {
            if (memcmp(&h_out[(size_t) t * E], &h_y[(size_t) t * E], (size_t) E * sizeof(float)) != 0) {
                fprintf(stderr, "FAIL: alpha=0 row %d was modified (T=%d E=%d per_row=%d)\n", t, T, E, per_row);
                exit(1);
            }
            continue;
        }
        for (int i = 0; i < E; ++i) {
            const double e = std::fabs((double) h_out[(size_t) t * E + i] - (double) h_ref[(size_t) t * E + i]);
            if (e > max_err) max_err = e;
        }
    }
    if (max_err > 1e-5) {
        fprintf(stderr, "FAIL: max_err=%.3e (T=%d E=%d alpha=%.2f per_row=%d)\n", max_err, T, E, alpha, per_row);
        exit(1);
    }
    printf("PASS T=%4d E=%4d alpha=%.2f %-7s max_err=%.2e\n", T, E, alpha, per_row ? "per_row" : "scalar", max_err);
    cudaFree(d_y);
    cudaFree(d_u);
    cudaFree(d_a);
}

int main() {
    check_case(1, 2048, 1.6f, false);
    check_case(5, 2048, 1.6f, false);
    check_case(513, 2048, 1.6f, false);
    check_case(8, 2048, 0.0f, false);
    check_case(7, 2049, 1.6f, false);
    check_case(16, 2048, 1.6f, true);
    check_case(9, 2049, 1.6f, true);

    // Quick timing: 58 launches (29 layers x 2) at T=5, E=2048
    float * d_y = nullptr, * d_u = nullptr, * d_a = nullptr;
    const int T = 5, E = 2048;
    std::vector<float> a(T, 1.6f);
    CUDA_CHECK(cudaMalloc(&d_y, (size_t) T * E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u, (size_t) E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, (size_t) T * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_y, 0, (size_t) T * E * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_u, 0, (size_t) E * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 10; ++i) project_out_rows_per_row(d_y, d_u, d_a, T, E, nullptr);
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < 100; ++it)
        for (int k = 0; k < 58; ++k) project_out_rows_per_row(d_y, d_u, d_a, T, E, nullptr);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    printf("BENCH 58 launches (T=%d, E=%d): %.3f ms total (%.2f us/launch)\n", T, E, ms / 100.f, (ms / 100.f) * 1000.f / 58.f);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_y);
    cudaFree(d_u);
    cudaFree(d_a);
    return 0;
}
