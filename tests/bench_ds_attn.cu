// The DeepSeek attention kernel on a prompt chunk's shape: T queries x 64 heads over a 128-key window plus 512 selected
// compressed rows (random indices), fp16 keys. Prints ms per call.   bench_ds_attn [T=2048] [reps=5]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <string>
#include <cuda_fp16.h>
#include "deepseek/ds_ops.h"
#include "kernels/bnkv.cuh"
#include "core/util.h"
using namespace bnk;

__global__ void bench_quant_comp_k(const half * comp, uint8_t * q4, half * sc, int n_comp) {
    const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (row >= n_comp || warp >= 2) return;
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = __half2float(comp[(int64_t) row * 512 + warp * 256 + lane * 8 + i]);
    bnkv_rht_fwd<8>(x);
    bnkv_quant_pack_warp<8>(x, q4 + (int64_t) row * 256 + warp * 128, sc + (int64_t) row * 2 + warp);
}
int main(int argc, char ** argv) {
    const int T = argc > 1 ? atoi(argv[1]) : 2048, reps = argc > 2 ? atoi(argv[2]) : 5;
    const int H = 64, D = 512, W = 128, R = 64, k_sel = 512, n_comp = 4096;
    const bool decode_ring = env_int("BNK_BENCH_ATTN_DECODE", 0) != 0;
    if (T <= 0 || reps <= 0 || (decode_ring && T > kDsRing - W)) return 2;
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) T * H * D), sinks(H, 0.f);
    for (auto & v : q) v = nd(rng);
    std::vector<half> win((size_t) (decode_ring ? kDsRing : T + W) * D), comp((size_t) n_comp * D);
    for (auto & v : win) v = __float2half(nd(rng));
    for (auto & v : comp) v = __float2half(nd(rng));
    std::vector<int32_t> idx((size_t) T * k_sel);
    for (int t = 0; t < T; ++t) for (int j = 0; j < k_sel; ++j) idx[(size_t) t * k_sel + j] = rng() % n_comp;
    float * d_q, * d_out, * d_sinks, * d_freq; half * d_win, * d_comp; int32_t * d_idx; int * d_pos0;
    CUDA_CHECK(cudaMalloc(&d_q, q.size() * 4)); CUDA_CHECK(cudaMalloc(&d_out, q.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sinks, H * 4)); CUDA_CHECK(cudaMalloc(&d_freq, R / 2 * 4));
    CUDA_CHECK(cudaMalloc(&d_win, win.size() * 2)); CUDA_CHECK(cudaMalloc(&d_comp, comp.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_idx, idx.size() * 4)); CUDA_CHECK(cudaMalloc(&d_pos0, 4));
    CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sinks, sinks.data(), H * 4, cudaMemcpyHostToDevice));
    auto fr = ds_rope_inv_freq(R, 1e4f, 1.f, 0, 32.f, 1.f);
    CUDA_CHECK(cudaMemcpy(d_freq, fr.data(), fr.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_win, win.data(), win.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_comp, comp.data(), comp.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
    const int pos0 = 8192, origin = decode_ring ? -1 : pos0 - W;
    CUDA_CHECK(cudaMemcpy(d_pos0, &pos0, 4, cudaMemcpyHostToDevice));
    cudaStream_t st; CUDA_CHECK(cudaStreamCreate(&st));
    const bool compact = env_int("BNK_BENCH_ATTN_I8", 0) != 0;
    const bool bench_bnkv = env_int("BNK_BENCH_ATTN_BNKV", 0) != 0;
    DevBuf<int8_t> d_comp_i8;
    DevBuf<float> d_comp_scale;
    DevBuf<uint8_t> d_ckc_q4;
    DevBuf<half> d_ckc_sc, d_cache_data;
    DevBuf<int32_t> d_cache_tag, d_miss_tok, d_miss_cnt;
    DevBuf<uint32_t> d_cache_stamp, d_miss_bits, d_step_ctr;
    DevBuf<float> d_part_o, d_part_ml, d_s_hist;
    half * h_ckc = nullptr, * d_ckc_host = nullptr;
    DsBnkvCache dcache{};
    if (bench_bnkv) {
        d_ckc_q4.alloc((size_t) n_comp * 256);
        d_ckc_sc.alloc((size_t) n_comp * 2);
        d_cache_data.alloc((size_t) kDsBnkvCacheCap * D);
        d_cache_tag.alloc(kDsBnkvCacheCap);
        d_cache_stamp.alloc(kDsBnkvCacheCap);
        d_miss_tok.alloc(kDsBnkvMissCap);
        d_miss_cnt.alloc(1);
        d_miss_bits.alloc(kDsBnkvMissBitWords);
        d_step_ctr.alloc(1);
        d_part_o.alloc((size_t) kDsBnkvMaxSplits * std::max(T, kMaxWindow) * H * D);
        d_part_ml.alloc((size_t) kDsBnkvMaxSplits * std::max(T, kMaxWindow) * H * 2);
        d_s_hist.alloc((size_t) std::max(T, kMaxWindow) * H * 512);
        CUDA_CHECK(cudaMemset(d_miss_cnt.p, 0, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_miss_bits.p, 0, kDsBnkvMissBitWords * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_step_ctr.p, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaHostAlloc(&h_ckc, (size_t) n_comp * D * sizeof(half), cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_ckc_host, h_ckc, 0));
        memcpy(h_ckc, comp.data(), comp.size() * sizeof(half));
        bench_quant_comp_k<<<n_comp, 64, 0, st>>>(d_comp, d_ckc_q4.p, d_ckc_sc.p, n_comp);
        dcache = DsBnkvCache{d_cache_data.p, d_cache_tag.p, d_cache_stamp.p, d_miss_tok.p, d_miss_cnt.p, d_miss_bits.p,
                             d_step_ctr.p, d_part_o.p, d_part_ml.p, d_s_hist.p};
        ds_bnkv_cache_reset(dcache, st);
    }
    std::vector<float> reference;
    if (compact) {
        std::vector<int8_t> quant(comp.size());
        std::vector<float> scales(n_comp);
        for (int row = 0; row < n_comp; ++row) {
            const size_t at = (size_t) row * D;
            float peak = 0.f;
            for (int col = 0; col < D; ++col) peak = std::max(peak, std::abs(__half2float(comp[at + col])));
            const float scale = peak > 0.f ? peak / 127.f : 1.f;
            scales[row] = scale;
            for (int col = 0; col < D; ++col)
                quant[at + col] = (int8_t) std::clamp((int) std::lround(__half2float(comp[at + col]) / scale), -127, 127);
        }
        d_comp_i8.alloc(quant.size());
        d_comp_scale.alloc(scales.size());
        CUDA_CHECK(cudaMemcpy(d_comp_i8.p, quant.data(), quant.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_comp_scale.p, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    for (int pass = 0; pass < (bench_bnkv ? 3 : (compact ? 3 : 2)); ++pass) {
        const bool sel = pass != 0;
        auto launch = [&]() {
            if (pass == 2 && bench_bnkv)
                ds_attention_bnkv(d_q, d_win, d_ckc_q4.p, d_ckc_sc.p, d_ckc_host, d_idx, k_sel, d_sinks, d_out,
                                  T, H, D, W, R, d_pos0, d_freq, 1.f / sqrtf((float) D), st, origin, dcache);
            else if (pass == 2)
                ds_attention_tc_i8(d_q, d_win, d_comp_i8, d_comp_scale, d_idx, k_sel, d_sinks, d_out, T, H, W, R,
                                   d_pos0, d_freq, 1.f / sqrtf((float) D), st, origin);
            else
                ds_attention(d_q, d_win, sel ? d_comp : nullptr, sel ? d_idx : nullptr, sel ? k_sel : 0, d_sinks,
                             d_out, T, H, D, W, R, d_pos0, d_freq, 1.f / sqrtf((float) D), st, origin);
        };
        launch();
        launch();
        CUDA_CHECK(cudaStreamSynchronize(st));
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, st);
        for (int i = 0; i < reps; ++i) launch();
        cudaEventRecord(e1, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        const double keys = sel ? W + k_sel : W, flops = 2.0 * 2 * T * H * keys * D;
        // BNK_BENCH_ATTN_DUMP=prefix: this pass's output to prefix.<pass> (compare kernels with another run)
        if (const char * dump = getenv("BNK_BENCH_ATTN_DUMP")) {
            std::vector<float> values(q.size());
            CUDA_CHECK(cudaMemcpy(values.data(), d_out, values.size() * sizeof(float), cudaMemcpyDeviceToHost));
            FILE * f = fopen((std::string(dump) + "." + std::to_string(pass)).c_str(), "wb");
            if (f) { fwrite(values.data(), 4, values.size(), f); fclose(f); }
        }
        printf("T=%d, %s: %.3f ms per call (%.1f TFLOPS)\n", T,
               (pass == 2 && bench_bnkv) ? "window + 512 selected bnkv"
               : pass == 2 ? "window + 512 selected int8"
               : sel ? "window + 512 selected" : "window only",
               ms / reps, flops / (ms / reps / 1000) / 1e12);
        if ((compact || bench_bnkv) && sel) {
            std::vector<float> values(q.size());
            CUDA_CHECK(cudaMemcpy(values.data(), d_out, values.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (pass == 1) reference = std::move(values);
            else {
                double error = 0, norm = 0;
                for (size_t i = 0; i < values.size(); ++i) {
                    if (!std::isfinite(values[i]) || !std::isfinite(reference[i])) return 3;
                    const double d = values[i] - reference[i];
                    error += d * d;
                    norm += (double) reference[i] * reference[i];
                }
                printf("%s attention output relative L2 %.6g\n", bench_bnkv ? "bnkv" : "compact", sqrt(error / norm));
            }
        }
    }
    return 0;
}
