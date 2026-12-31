// Compare dense and candidate-aware index scoring on the same masks and score tiles.
// bench_ds_index [depth=84000] [rows=8] [repetitions=8]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#include "core/util.h"
#include "deepseek/ds_ops.h"
#include "kernels/gemm.h"

using namespace bnk;

int main(int argc, char ** argv) {
    const int depth = argc > 1 ? std::atoi(argv[1]) : 84000;
    const int rows = argc > 2 ? std::atoi(argv[2]) : 8;
    const int repetitions = argc > 3 ? std::atoi(argv[3]) : 8;
    if (depth < 1 || depth > 262144 || rows < 1 || rows > 2048 || repetitions < 1) {
        std::fprintf(stderr, "usage: bench_ds_index [depth=1..262144] [rows=1..2048] [repetitions>=1]\n");
        return 2;
    }
    constexpr int heads = 32, width = 128, block_size = 8, max_blocks = 2048, topk = 512;
    const int n_max = depth + rows;
    const int blocks = (n_max + block_size - 1) / block_size;
    std::mt19937 rng(7);
    std::normal_distribution<float> random;

    std::vector<float> query((size_t) rows * heads * width), weight((size_t) rows * heads);
    std::vector<half> keys((size_t) n_max * width);
    for (float & v : query) v = random(rng);
    for (float & v : weight) v = random(rng);
    for (half & v : keys) v = __float2half(random(rng));

    const int64_t words = ds_candidate_words(blocks);
    std::vector<uint32_t> mask((size_t) rows * words);
    std::vector<int> block_ids(blocks);
    std::iota(block_ids.begin(), block_ids.end(), 0);
    for (int row = 0; row < rows; ++row) {
        const int visible_blocks = (depth + row + 1 + block_size - 1) / block_size;
        uint32_t * mark = mask.data() + (size_t) row * words;
        std::shuffle(block_ids.begin(), block_ids.begin() + visible_blocks, rng);
        int remaining = std::min(max_blocks, visible_blocks) - 1;
        for (int j = 0; remaining > 0; ++j) {
            const int id = block_ids[j];
            if (id == visible_blocks - 1) continue;
            mark[id / 32] |= 1u << (id % 32);
            --remaining;
        }
        const int newest = visible_blocks - 1;
        mark[newest / 32] |= 1u << (newest % 32);
    }

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    DevBuf<float> d_query, d_weight, d_scores;
    DevBuf<half> d_keys;
    DevBuf<uint32_t> d_mask;
    DevBuf<int> d_depth, d_indices;
    d_query.alloc(query.size());
    d_weight.alloc(weight.size());
    d_scores.alloc((size_t) rows * n_max);
    d_keys.alloc(keys.size());
    d_mask.alloc(mask.size());
    d_depth.alloc(1);
    d_indices.alloc((size_t) rows * topk);
    auto upload = [&](auto & dst, const auto & src) {
        CUDA_CHECK(cudaMemcpy(dst.p, src.data(), src.size() * sizeof(src[0]), cudaMemcpyHostToDevice));
    };
    upload(d_query, query);
    upload(d_weight, weight);
    upload(d_keys, keys);
    upload(d_mask, mask);
    const bool test_i8 = env_int("BNK_BENCH_I8_INDEX", 0) != 0;
    DevBuf<int8_t> d_i8;
    DevBuf<float> d_scale;
    if (test_i8) {
        std::vector<int8_t> quant(keys.size());
        std::vector<float> scale(n_max);
        for (int row = 0; row < n_max; ++row) {
            const size_t offset = (size_t) row * width;
            float peak = 0;
            for (int i = 0; i < width; ++i) peak = std::max(peak, std::abs(__half2float(keys[offset + i])));
            scale[row] = peak > 0.f ? peak / 127.f : 1.f;
            for (int i = 0; i < width; ++i)
                quant[offset + i] = (int8_t) std::clamp((int) std::lround(__half2float(keys[offset + i]) / scale[row]), -127, 127);
        }
        d_i8.alloc(quant.size());
        d_scale.alloc(scale.size());
        upload(d_i8, quant);
        upload(d_scale, scale);
    }
    CUDA_CHECK(cudaMemcpy(d_depth.p, &depth, sizeof depth, cudaMemcpyHostToDevice));
    const bool test_tc = env_int("BNK_BENCH_TC_INDEX", 0) != 0;
    const int key_tile = std::clamp(env_int("BNK_BENCH_TC_INDEX_TILE", 2048), 128, 8192);
    Gemm gemm;
    DevBuf<half> d_query_half;
    DevBuf<float> d_dots;
    if (test_tc) {
        d_query_half.alloc(query.size());
        d_dots.alloc((size_t) key_tile * rows * heads);
        gemm.init(stream, 1, 1);
    }

    cudaEvent_t start, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    auto time = [&](auto && launch) {
        launch();
        CUDA_CHECK(cudaEventRecord(start, stream));
        for (int i = 0; i < repetitions; ++i) launch();
        CUDA_CHECK(cudaEventRecord(end, stream));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
        return ms / repetitions;
    };
    const int capacity = std::min(max_blocks, blocks);
    const int64_t lds_c = (int64_t) max_blocks * block_size;
    std::vector<int32_t> h_cand_ids((size_t) rows * max_blocks, 0), h_cand_cnt(rows, 0);
    for (int row = 0; row < rows; ++row) {
        const uint32_t * mark = mask.data() + (size_t) row * words;
        int cnt = 0;
        for (int b = 0; b < blocks && cnt < max_blocks; ++b)
            if ((mark[b / 32] >> (b & 31)) & 1u) h_cand_ids[(size_t) row * max_blocks + cnt++] = b;
        h_cand_cnt[row] = cnt;
    }
    DevBuf<int> d_compact, d_counts, d_cand_ids, d_cand_cnt;
    DevBuf<float> d_scores_c;
    d_compact.alloc((size_t) rows * capacity);
    d_counts.alloc(rows);
    d_cand_ids.alloc(h_cand_ids.size());
    d_cand_cnt.alloc(h_cand_cnt.size());
    d_scores_c.alloc((size_t) rows * lds_c);
    upload(d_cand_ids, h_cand_ids);
    upload(d_cand_cnt, h_cand_cnt);
    std::vector<int> reference(d_indices.n), observed(d_indices.n);
    for (int mode = 0; mode < 7; ++mode) {
        if ((mode == 3 || mode == 4) && !test_i8) continue;
        if (mode == 5 && !test_tc) continue;
        CUDA_CHECK(cudaMemsetAsync(d_scores.p, 0xff, d_scores.n * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_scores_c.p, 0xff, d_scores_c.n * sizeof(float), stream));
        auto score = [&]() {
            if (mode == 6) {
                ds_index_scores_cand_compact(d_query.p, d_keys.p, d_weight.p, d_scores_c.p, lds_c, rows, heads, width,
                                             1, block_size, max_blocks, d_depth.p, d_cand_ids.p, d_cand_cnt.p, stream);
            } else if (mode == 5) {
                ds_index_scores_tc(gemm, d_query.p, d_keys.p, d_weight.p, d_scores.p, rows, heads, width, 1,
                                   depth, n_max, n_max, key_tile, d_query_half, d_dots, stream);
            } else if (mode >= 3)
                ds_index_scores_i8(d_query.p, d_i8.p, d_scale.p, d_weight.p, d_scores.p, rows, heads, 1, n_max,
                                   n_max, d_depth.p, mode == 4 ? d_mask.p : nullptr, stream);
            else if (mode == 2)
                ds_index_scores_compact8(d_query.p, d_keys.p, d_weight.p, d_scores.p, rows, heads, 1, n_max, n_max,
                                         d_depth.p, d_mask.p, capacity, d_compact.p, d_counts.p, stream);
            else
                ds_index_scores(d_query.p, d_keys.p, d_weight.p, d_scores.p, rows, heads, width, 1, n_max,
                                n_max, d_depth.p, stream, mode == 1 ? d_mask.p : nullptr, block_size);
        };
        const float scoring = time(score);
        const float combined = time([&]() {
            score();
            if (mode == 6)
                ds_topk_select_cand_compact(d_scores_c.p, lds_c, rows, 1, block_size, max_blocks, topk, d_depth.p,
                                            d_cand_ids.p, d_cand_cnt.p, d_indices.p, stream);
            else
                ds_topk_select(d_scores.p, n_max, rows, 1, topk, d_depth.p, d_mask.p, block_size, d_indices.p, stream);
        });
        constexpr const char * labels[] = {"dense", "masked", "compact", "int8 dense", "int8 masked",
                                           "tensor-core dense", "compact-cand TC"};
        std::printf("depth=%d rows=%d %-17s score=%.3f ms score+topk=%.3f ms\n",
                    depth, rows, labels[mode], scoring, combined);
        CUDA_CHECK(cudaMemcpy(observed.data(), d_indices.p, observed.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int row = 0; row < rows; ++row)
            std::sort(observed.begin() + row * topk, observed.begin() + (row + 1) * topk);
        if (mode == 0) reference = observed;
        else if (mode < 3 && observed != reference) {
            std::fprintf(stderr, "%s selected different keys\n", labels[mode]);
            return 3;
        }
        if (mode >= 3) {
            int hits = 0, eligible = 0;
            for (int row = 0; row < rows; ++row) {
                const auto first = reference.begin() + row * topk;
                const auto got = observed.begin() + row * topk;
                for (auto it = first; it < first + topk; ++it) if (*it >= 0) {
                    ++eligible;
                    hits += std::binary_search(got, got + topk, *it);
                }
            }
            std::printf("%s selected-key agreement %.2f%% (%d/%d)\n", labels[mode], 100.0 * hits / eligible, hits, eligible);
        }
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaStreamDestroy(stream));
}
