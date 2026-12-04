// moe_route_plan at Qwen4-35B-A3B's shape (256 experts, top 8, E 2048): its time with the mailbox in host-mapped
// memory (as the engine has it) against device memory, and with / without routing counts.
//   bench_moe_plan
#include <cstdio>
#include <random>
#include <vector>

#include "core/util.h"
#include "kernels/moe.h"

using namespace bnk;

int main() {
    const int n_exp = 256, k = 8, E = 2048;
    float * logits; int32_t * ids; float * w; int32_t * slot_of; uint32_t * seq; uint32_t * counts; float * x;
    CUDA_CHECK(cudaMalloc(&logits, kMaxWindow * n_exp * 4));
    CUDA_CHECK(cudaMalloc(&ids, kMaxRouted * 4));
    CUDA_CHECK(cudaMalloc(&w, kMaxRouted * 4));
    CUDA_CHECK(cudaMalloc(&slot_of, n_exp * 4));
    CUDA_CHECK(cudaMalloc(&seq, 4));
    CUDA_CHECK(cudaMalloc(&counts, n_exp * 4));
    CUDA_CHECK(cudaMalloc(&x, kMaxWindow * E * 4));
    CUDA_CHECK(cudaMemset(seq, 0, 4));
    std::vector<float> hl(kMaxWindow * n_exp);
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    for (auto & v : hl) v = nd(rng);
    CUDA_CHECK(cudaMemcpy(logits, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice));
    std::vector<int32_t> so(n_exp);
    for (int e = 0; e < n_exp; ++e) so[e] = e;   // every expert resident
    CUDA_CHECK(cudaMemcpy(slot_of, so.data(), n_exp * 4, cudaMemcpyHostToDevice));
    MoeScratch s{};
    CUDA_CHECK(cudaMalloc(&s.hits, sizeof(HitList)));
    MoeMsg * mh; MoeMsg * md;
    CUDA_CHECK(cudaHostAlloc((void **) &mh, MoeMsg::bytes(E), cudaHostAllocMapped));
    CUDA_CHECK(cudaMalloc(&md, MoeMsg::bytes(E)));
    MoeLayerDesc d{};
    d.slot_of = slot_of;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int T : {1, 4}) {
        for (int mode = 0; mode < 4; ++mode) {
            MoeMsg * m = (mode & 1) ? md : mh;
            uint32_t * cn = (mode & 2) ? nullptr : counts;
            for (int i = 0; i < 20; ++i) moe_route_plan(logits, n_exp, 1.f, ids, w, T, k, d, s, m, x, E, seq, cn, 0);
            const int reps = 2000;
            cudaEventRecord(e0);
            for (int i = 0; i < reps; ++i) moe_route_plan(logits, n_exp, 1.f, ids, w, T, k, d, s, m, x, E, seq, cn, 0);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            printf("T=%d mailbox %-6s counts %-3s  %.2f us a launch\n", T, (mode & 1) ? "device" : "host", (mode & 2) ? "off" : "on",
                   ms * 1e3 / reps);
        }
    }
    return 0;
}
