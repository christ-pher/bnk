// K/V cell formats (kernels/kvq.cuh): rows written by kv_store (a warp per 32 values, as attn_prep) and read back by
// kv_load8 must equal an independent host reference (nearest representable value found by search over every code),
// and the relative error per format is printed.
//   test_kvq
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include <cuda_fp16.h>

#include "kernels/kvq.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

using namespace bnk;

template <int M>
__global__ void store_k(const float * x, half * c, int D) {
    const int row = blockIdx.x, i = threadIdx.x;
    kv_store<M>(c, row, D, i, x[(int64_t) row * D + i]);
}
template <int M>
__global__ void load_k(const half * c, float * y, int D) {
    const int row = blockIdx.x, d8 = threadIdx.x * 8;
    const uint4 v = kv_load8<M>(c, row, D, d8);
    const half * h = (const half *) &v;
    for (int j = 0; j < 8; ++j) y[(int64_t) row * D + d8 + j] = __half2float(h[j]);
}

// every non-negative E4M3 value (codes 0..0x7e) and the E2M1 grid
static std::vector<double> e4m3_values() {
    std::vector<double> v;
    for (int c = 0; c <= 0x7e; ++c) {
        const int e = c >> 3, m = c & 7;
        v.push_back(e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1 + m / 8.0) * std::ldexp(1.0, e - 7));
    }
    return v;
}
static const double kE2M1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};

// nearest of the grid to |x| (with the sign); `tie` set when two grid points are equally near
static double nearest(const std::vector<double> & g, double x, bool * tie) {
    const double a = std::fabs(x);
    double best = g[0], bd = 1e300;
    *tie = false;
    for (double v : g) {
        const double d = std::fabs(v - a);
        if (d < bd - 1e-12 * a) { bd = d; best = v; *tie = false; }
        else if (std::fabs(d - bd) <= 1e-12 * a && v != best) *tie = true;
    }
    if (a > g.back()) best = g.back();
    return x < 0 ? -best : best;
}

template <int M>
static int run(const char * name, const std::vector<float> & x, int rows, int D) {
    float * dx; half * dc; float * dy;
    const size_t rh = kv_row_halves_of(M, D);
    CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dc, rows * rh * 2)); CK(cudaMalloc(&dy, x.size() * 4));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    store_k<M><<<rows, D>>>(dx, dc, D);
    load_k<M><<<rows, D / 8>>>(dc, dy, D);
    CK(cudaGetLastError());
    std::vector<float> y(x.size());
    CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    cudaFree(dx); cudaFree(dc); cudaFree(dy);

    static const std::vector<double> e4 = e4m3_values();
    static const std::vector<double> e2(kE2M1, kE2M1 + 8);
    double se = 0, sx = 0;
    int bad = 0, ties = 0;
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < D; ++i) {
            const size_t k = (size_t) r * D + i;
            double ref = x[k];
            bool tie = false;
            if (M == KV_FP8) {
                ref = nearest(e4, x[k], &tie);
            } else if (M == KV_NVFP4) {
                const int b0 = i / 16 * 16;
                double amax = 0;
                for (int j = 0; j < 16; ++j) amax = std::max(amax, (double) std::fabs(x[(size_t) r * D + b0 + j]));
                bool t1 = false;
                const double s = nearest(e4, amax / 6.0, &t1);
                ref = s > 0 ? nearest(e2, x[k] / s, &tie) * s : 0.0;
                tie = tie || t1;
            }
            se += (y[k] - x[k]) * (double) (y[k] - x[k]);
            sx += (double) x[k] * x[k];
            if (M == KV_FP8 || M == KV_NVFP4) {
                // the decode is exact (one fp16 rounding of the product with the scale for NVFP4)
                const double tol = std::fabs(ref) * (M == KV_NVFP4 ? 1e-3 : 1e-6) + 1e-7;
                if (std::fabs(y[k] - ref) > tol) {
                    if (tie) ++ties;
                    else if (++bad <= 5) printf("  %s row %d [%d]: x %.6g got %.6g want %.6g\n", name, r, i, x[k], y[k], ref);
                }
            }
        }
    }
    printf("%-6s %6.2f bytes/value  rel RMS error %.4f  mismatches %d (ties %d)\n", name, rh * 2.0 / D,
           std::sqrt(se / sx), bad, ties);
    return bad;
}

int main() {
    const int D = 256, rows = 4096;
    std::mt19937 g(7);
    std::normal_distribution<float> n(0.f, 1.f);
    std::vector<float> x((size_t) rows * D);
    // rows of different scales (1e-3 .. 1e2) and a few outliers, as K after norm and RoPE and V can be
    for (int r = 0; r < rows; ++r) {
        const float sc = std::pow(10.f, -3.f + 5.f * (r % 64) / 63.f);
        for (int i = 0; i < D; ++i) x[(size_t) r * D + i] = n(g) * sc * (i % 37 == 0 ? 8.f : 1.f);
    }
    int bad = 0;
    bad += run<KV_F16>("f16", x, rows, D);
    bad += run<KV_Q8>("q8", x, rows, D);
    bad += run<KV_FP8>("fp8", x, rows, D);
    bad += run<KV_NVFP4>("nvfp4", x, rows, D);
    // unit scale (typical post-norm K): the error the formats really give
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < D; ++i) x[(size_t) r * D + i] = n(g);
    printf("unit-scale rows:\n");
    bad += run<KV_Q8>("q8", x, rows, D);
    bad += run<KV_FP8>("fp8", x, rows, D);
    bad += run<KV_NVFP4>("nvfp4", x, rows, D);
    printf(bad ? "FAIL\n" : "OK\n");
    return bad ? 1 : 0;
}
