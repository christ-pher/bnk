// test_chonk_dsa: the NemoChonk sparse-attention kernels (chonk_dsa.cu) against a CPU computation on random data:
// the indexer's top-k sets (ties included) for a window of queries past top-k keys, and the attention over them
// (one block per query and split into 16 blocks per query, as decode runs it).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk/chonk_cache.h"
#include "chonk/chonk_ops.h"
#include "kernels/gemm.h"

using namespace bnk;

// Independent reference: 32 signed bytes per half scale, scales at the end of each row.
static void pack_index(std::vector<half> & x, std::vector<float> & ref) {
    std::vector<half> packed(x.size() / 32 * 17);
    for (size_t r = 0; r < x.size()/128; ++r) {
        half * row = packed.data() + r*68;
        for (int b = 0; b < 4; ++b) {
            const size_t start = r*128 + b*32;
            float m = 0;
            for (int i = 0; i < 32; ++i) m = std::max(m, std::abs(ref[start+i]));
            row[64+b] = __float2half(m/127.f);
            for (int i = 0; i < 32; ++i) {
                int8_t v = m ? std::nearbyint(ref[start+i]*127.f/m) : 0;
                reinterpret_cast<int8_t *>(row)[b*32+i] = v;
                ref[start+i] = __half2float(__float2half(v*__half2float(row[64+b])));
            }
        }
    }
    x.swap(packed);
}

int main() {
    const bool q8 = chonk_q8();
    const int H = 4, D = 128, K = 2048, AH = 16, AD = 256;
    const int pos0 = 3000, T = 12, n = pos0 + T;
    for (int rows : {0, K - 1, K, K + 1, n, 262144}) {
        const int dense = q8 ? std::min(rows, K) : rows;
        if (chonk_cache_bytes(rows, AD) != size_t(dense * 512 + (rows - dense) * 272) ||
            chonk_cache_bytes(rows, D) != size_t(rows * (q8 ? 136 : 256))) {
            printf("incorrect cache size at %d rows\n", rows);
            return 7;
        }
    }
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
    if (q8) pack_index(ik, ikf);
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
    if (q8) {
        int32_t * scratch;
        half * qh;
        cudaMalloc(&scratch, chonk_dsa_topk_scratch_ints(T)*sizeof(int32_t));
        cudaMalloc(&qh, q.size()*sizeof(half));
        Gemm gemm;
        for (int tc : {0, 1}) {
            cudaMemset(didx, 0xff, sel.size() * 4);
            cudaMemset(dcnt, 0, T * 4);
            if (tc)
                chonk_dsa_select_tc(gemm, dq, dw, wscale, dik, T, H, D, pos0, K, dscore, n, qh,
                                    nullptr, 0, didx, dcnt, 0);
            else
                chonk_dsa_select(dq, dw, wscale, dik, T, H, D, pos0, K, dscore, n, didx, dcnt, 0,
                                 nullptr, n, scratch);
            std::vector<int32_t> actual(sel.size());
            std::vector<int> counts(T);
            if (cudaMemcpy(actual.data(), didx, actual.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(counts.data(), dcnt, T * 4, cudaMemcpyDeviceToHost) != cudaSuccess || counts != cnt) return 3;
            for (int t = 0; t < T; ++t) {
                auto first = actual.begin() + t * K;
                std::sort(first, first + K);
                if (*first < 0 || first[K - 1] > pos0 + t || std::adjacent_find(first, first + K) != first + K)
                    return 4;
                int missing = 0;
                for (int j = 0; j < K; ++j)
                    missing += !std::binary_search(ref_sel[t].begin(), ref_sel[t].end(), actual[t*K+j]);
                // Tensor-core scoring rounds q to half, so a boundary swap is possible.
                if (missing > (tc ? 4 : 0)) { printf("idx tc=%d row=%d missing=%d\n", tc,t,missing); return 4; }
            }
        }
        cudaMemcpy(didx, sel.data(), sel.size()*4, cudaMemcpyHostToDevice);
        cudaFree(scratch);
        cudaFree(qh);
    }
    // attention over the selection: random fp16 K/V, q [T][16][256]
    std::vector<half> kc((size_t) n * AD), vc((size_t) n * AD);
    std::vector<float> aq((size_t) T * AH * AD);
    for (auto & v : kc) v = __float2half(nd(rng));
    for (auto & v : vc) v = __float2half(nd(rng));
    for (auto & v : aq) v = nd(rng);
    half * dk, * dv;
    float * daq, * dout, * dscr;
    const size_t kv_bytes = chonk_cache_bytes(n, AD);
    cudaMalloc(&dk, kv_bytes); cudaMalloc(&dv, kv_bytes); cudaMalloc(&daq, aq.size() * 4);
    cudaMalloc(&dout, aq.size() * 4);
    cudaMalloc(&dscr, chonk_sparse_attn_scratch_floats(T, AH, 16) * 4);
    if (!q8) {
        cudaMemcpy(dk, kc.data(), kv_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, vc.data(), kv_bytes, cudaMemcpyHostToDevice);
    } else {
        std::vector<float> rows(n*2*AD);
        for (int r = 0; r < n; ++r)
            for (int j = 0; j < AD; ++j) {
                rows[r*2*AD+j] = __half2float(kc[r*AD+j]);
                rows[r*2*AD+AD+j] = __half2float(vc[r*AD+j]);
            }
        float * src;
        cudaMalloc(&src, rows.size()*4);
        cudaMemcpy(src, rows.data(), rows.size()*4, cudaMemcpyHostToDevice);
        chonk_mqa_kv_ik_store(src, 2*AD, dk, dv, nullptr, nullptr, nullptr, 0, nullptr, 0, n, AD, D, 0);
        cudaFree(src);
    }
    cudaMemcpy(daq, aq.data(), aq.size() * 4, cudaMemcpyHostToDevice);
    const float scale = 1.f / 16.f;
    for (int ns : {1, 16}) {
        chonk_sparse_attn(daq, dk, dv, didx, dcnt, K, T, AH, AD, scale, dout, dscr, ns, 0, 0, nullptr, nullptr, q8);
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
        if (!(std::sqrt(num / den) < (q8 ? 0.02 : 0.005))) return 2;
    }
    if (q8) {
        // A saturated projection must not unpack to infinity. A constant
        // IK input normalizes to zero, so its packed result is just the bias.
        std::vector<float> row(2*AD+3*D,0.f);
        row[0] = 65504.f;
        row[2*AD+2*D] = -12.7f;
        float * src;
        cudaMalloc(&src, row.size()*4);
        cudaMemcpy(src,row.data(),row.size()*4,cudaMemcpyHostToDevice);
        chonk_mqa_kv_ik_store(src, 2*AD+D, dk,dv,dik,src+2*AD+D,src+2*AD+2*D,1e-6f,nullptr,2048,1,AD,D,0);
        half scale;
        signed char code;
        if (cudaMemcpy(&scale, dk+2048*AD+AD/2, 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(&code, dik+2048*68, 1, cudaMemcpyDeviceToHost) != cudaSuccess) return 5;
        if (code != -127 || __half2float(scale)*127.f > 65504.f || __half2float(scale)<515.f) {
            printf("IK byte=%d saturated K scale=%g\n", (int)code,__half2float(scale));
            return 6;
        }
        cudaFree(src);
    }
    cudaError_t e = cudaDeviceSynchronize();
    printf("%s\n", e == cudaSuccess ? "ok" : cudaGetErrorString(e));
    return bad_sets || e != cudaSuccess ? 1 : 0;
}
