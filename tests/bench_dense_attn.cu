// bnk's tensor-core prompt attention (dense_attn.cu) on the 27B's per-GPU shape: 12 query heads, 2 KV heads, D 256,
// a chunk of M query rows at the end of N keys (fp16 cache). Prints ms and TFLOPS (causal pairs only).
//   bench_dense_attn [M=4096]
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstring>
#include <random>
#include <vector>
#include "dense/dense_attn.h"
using namespace bnk;
int main(int argc, char ** argv) {
    const int H = 12, HKV = 2, D = 256, M = argc > 1 ? atoi(argv[1]) : 4096;
    for (int N : {8192, 32768, 65536}) {
        float *q, *qf, *o; half *k, *v;
        cudaMalloc(&q, (size_t) M * H * D * 4); cudaMalloc(&qf, (size_t) M * H * 2 * D * 4); cudaMalloc(&o, (size_t) M * H * D * 4);
        cudaMalloc(&k, (size_t) N * HKV * D * 2); cudaMalloc(&v, (size_t) N * HKV * D * 2);
        {   // deterministic pseudo-random data: the output hash compares kernel variants bit for bit
            std::mt19937 rng(N);
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> hq((size_t) M * H * D), hqf((size_t) M * H * 2 * D);
            for (auto & x : hq) x = nd(rng);
            for (auto & x : hqf) x = nd(rng);
            std::vector<half> hk((size_t) N * HKV * D), hv(hk.size());
            for (size_t i = 0; i < hk.size(); ++i) { hk[i] = __float2half(nd(rng)); hv[i] = __float2half(nd(rng)); }
            cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(qf, hqf.data(), hqf.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(k, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(v, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        }
        const int pos0 = N - M;
        attention_prefill_tc(q, k, v, qf, o, M, H, HKV, D, pos0, 1.f / 16, 0);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a);
        for (int r = 0; r < 3; ++r) attention_prefill_tc(q, k, v, qf, o, M, H, HKV, D, pos0, 1.f / 16, 0);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); ms /= 3;
        const double pairs = (double) M * (N - M) + (double) M * (M + 1) / 2;
        std::vector<float> ho((size_t) M * H * D);
        cudaMemcpy(ho.data(), o, ho.size() * 4, cudaMemcpyDeviceToHost);
        uint64_t hsh = 1469598103934665603ull;
        for (float x : ho) { uint32_t u; memcpy(&u, &x, 4); hsh = (hsh ^ u) * 1099511628211ull; }
        printf("bnk attn_tc_k  N %6d: %8.2f ms  %5.1f TFLOPS  hash %016llx  (%s)\n", N, ms, 4.0 * D * H * pairs / (ms * 1e9),
               (unsigned long long) hsh, cudaGetErrorString(cudaGetLastError()));
        cudaFree(q); cudaFree(qf); cudaFree(o); cudaFree(k); cudaFree(v);
    }
}
