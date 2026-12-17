// test_chonk_dsa: the NemoChonk sparse-attention kernels (chonk_dsa.cu) against a CPU computation on random data:
// the indexer's top-k sets (ties included) for a window of queries past top-k keys, and the attention over them
// (one block per query and split into 16 blocks per query, as decode runs it).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk/chonk_ops.h"

using namespace bnk;

int main() {
    const int H = 4, D = 128, K = 2048, AH = 16, AD = 256;
    const int pos0 = 3000, T = 12, n = pos0 + T;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) T * H * D), w((size_t) T * H);
    std::vector<half> ik((size_t) n * D);
    std::vector<float> ikf((size_t) n * D);
    for (auto & v : q) v = nd(rng);
    for (auto & v : w) v = nd(rng);
    for (size_t i = 0; i < ikf.size(); ++i) {
        ik[i] = __float2half(nd(rng) * (i / D % 7 == 0 ? 0.f : 1.f));   // every 7th key all zero: score ties at 0
        ikf[i] = __half2float(ik[i]);
    }
    const float wscale = 0.0625f;
    // CPU: scores, the top-K by (score desc, index asc)
    std::vector<std::vector<int>> ref_sel(T);
    for (int t = 0; t < T; ++t) {
        const int nk = pos0 + t + 1;
        std::vector<std::pair<float, int>> sc(nk);
        for (int s = 0; s < nk; ++s) {
            float tot = 0.f;
            for (int h = 0; h < H; ++h) {
                float d = 0.f;
                for (int i = 0; i < D; ++i) d += q[((size_t) t * H + h) * D + i] * ikf[(size_t) s * D + i];
                tot += w[t * H + h] * wscale * std::max(d, 0.f);
            }
            sc[s] = {tot, s};
        }
        std::sort(sc.begin(), sc.end(), [](auto & a, auto & b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        for (int i = 0; i < std::min(K, nk); ++i) ref_sel[t].push_back(sc[i].second);
        std::sort(ref_sel[t].begin(), ref_sel[t].end());
    }
    float * dq, * dw, * dscore;
    half * dik;
    int32_t * didx;
    int * dcnt;
    cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dw, w.size() * 4); cudaMalloc(&dik, ik.size() * 2);
    cudaMalloc(&dscore, (size_t) T * n * 4); cudaMalloc(&didx, (size_t) T * K * 4); cudaMalloc(&dcnt, T * 4);
    cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dik, ik.data(), ik.size() * 2, cudaMemcpyHostToDevice);
    chonk_dsa_select(dq, dw, wscale, dik, T, H, D, pos0, K, dscore, n, didx, dcnt, 0);
    std::vector<int32_t> sel((size_t) T * K);
    std::vector<int> cnt(T);
    cudaMemcpy(sel.data(), didx, sel.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(cnt.data(), dcnt, T * 4, cudaMemcpyDeviceToHost);
    int bad_sets = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<int> g(sel.begin() + (size_t) t * K, sel.begin() + (size_t) t * K + cnt[t]);
        std::sort(g.begin(), g.end());
        if (g != ref_sel[t]) {
            ++bad_sets;
            int diff = 0;
            for (size_t i = 0; i < std::min(g.size(), ref_sel[t].size()); ++i) diff += g[i] != ref_sel[t][i];
            printf("row %d: selection differs (%zu vs %zu, %d positions)\n", t, g.size(), ref_sel[t].size(), diff);
        }
    }
    printf("selection: %d of %d rows differ\n", bad_sets, T);
    // attention over the selection: random fp16 K/V, q [T][16][256]
    std::vector<half> kc((size_t) n * AD), vc((size_t) n * AD);
    std::vector<float> aq((size_t) T * AH * AD);
    for (auto & v : kc) v = __float2half(nd(rng));
    for (auto & v : vc) v = __float2half(nd(rng));
    for (auto & v : aq) v = nd(rng);
    half * dk, * dv;
    float * daq, * dout, * dscr;
    cudaMalloc(&dk, kc.size() * 2); cudaMalloc(&dv, vc.size() * 2); cudaMalloc(&daq, aq.size() * 4);
    cudaMalloc(&dout, aq.size() * 4);
    cudaMalloc(&dscr, chonk_sparse_attn_scratch_floats(T, AH, 16) * 4);
    cudaMemcpy(dk, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(daq, aq.data(), aq.size() * 4, cudaMemcpyHostToDevice);
    const float scale = 1.f / 16.f;
    for (int ns : {1, 16}) {
        chonk_sparse_attn(daq, dk, dv, didx, dcnt, K, T, AH, AD, scale, dout, dscr, ns, 0);
        std::vector<float> out(aq.size());
        cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost);
        double num = 0, den = 0;
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < AH; ++h) {
                std::vector<double> sc;
                double mx = -1e30;
                for (int i = 0; i < cnt[t]; ++i) {
                    const int s = sel[(size_t) t * K + i];
                    double d = 0;
                    for (int j = 0; j < AD; ++j) d += aq[((size_t) t * AH + h) * AD + j] * __half2float(kc[(size_t) s * AD + j]);
                    sc.push_back(d * scale);
                    mx = std::max(mx, d * scale);
                }
                double z = 0;
                for (double & x : sc) { x = std::exp(x - mx); z += x; }
                for (int j = 0; j < AD; ++j) {
                    double o = 0;
                    for (int i = 0; i < cnt[t]; ++i) o += sc[i] / z * __half2float(vc[(size_t) sel[(size_t) t * K + i] * AD + j]);
                    const double g = out[((size_t) t * AH + h) * AD + j];
                    num += (g - o) * (g - o);
                    den += o * o;
                }
            }
        printf("sparse attention (%2d splits): rel. RMS error %.2e\n", ns, std::sqrt(num / den));
    }
    cudaError_t e = cudaDeviceSynchronize();
    printf("%s\n", e == cudaSuccess ? "ok" : cudaGetErrorString(e));
    return bad_sets ? 1 : 0;
}
