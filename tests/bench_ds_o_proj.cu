// Real-weight DeepSeek grouped output projection: separate GEMMs versus one strided batch.
// bench_ds_o_proj MODEL.gguf [layer=10] [tokens=127] [reps=20]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/gguf_model.h"
#include "core/util.h"
#include "deepseek/ds_model.h"
#include "ggml.h"
#include "kernels/gemm.h"

using namespace bnk;

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    const int layer = argc > 2 ? atoi(argv[2]) : 10;
    const int N = argc > 3 ? atoi(argv[3]) : 127;
    const int reps = argc > 4 ? atoi(argv[4]) : 20;
    GgufModel g;
    g.open(argv[1]);
    const auto c = load_ds_config(g);
    if (layer < 0 || layer >= c.n_layer || N < 1 || reps < 1) return 2;
    const auto & w = g.get("blk." + std::to_string(layer) + ".attn_output_a.weight");
    const int G = c.o_groups, M = c.o_lora, K = c.n_head * c.head_dim / G;
    QMat W;
    W.type = w.type;
    W.rows = G * M;
    W.cols = K;
    W.row_bytes = ggml_row_size(w.type, K);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    DevBuf<uint8_t> weights;
    DevBuf<float> input, output;
    DevBuf<half> scratch;
    weights.alloc(w.nbytes);
    input.alloc((size_t) N * G * K);
    output.alloc((size_t) N * G * M);
    scratch.alloc(input.n);
    W.data = weights.p;
    std::mt19937 prng(4);
    std::normal_distribution<float> normal;
    std::vector<float> host(input.n);
    for (auto & x : host) x = normal(prng);
    CUDA_CHECK(cudaMemcpy(weights.p, w.data, w.nbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(input.p, host.data(), input.n * sizeof(float), cudaMemcpyHostToDevice));
    Gemm gemm;
    gemm.init(stream, (size_t) G * M * K, (size_t) N * K);
    cudaEvent_t start, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    std::vector<float> baseline(output.n), grouped(output.n);
    for (const bool batch : {false, true}) {
        auto project = [&] {
            if (batch) gemm.project_groups(W, input, N, G, output, scratch);
            else for (int j = 0; j < G; ++j)
                gemm.run(qmat_rows(W, j * M, M), input.p + j * K, G * K, N, output.p + j * M, G * M);
        };
        project();
        CUDA_CHECK(cudaEventRecord(start, stream));
        for (int i = 0; i < reps; ++i) project();
        CUDA_CHECK(cudaEventRecord(end, stream));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
        printf("layer %d %s, %d tokens, %s: %.3f ms\n", layer, ggml_type_name(w.type), N,
               batch ? "grouped" : "separate", ms / reps);
        CUDA_CHECK(cudaMemcpy(batch ? grouped.data() : baseline.data(), output.p, output.n * sizeof(float),
                              cudaMemcpyDeviceToHost));
    }
    double ref2 = 0, err2 = 0, max_abs = 0;
    for (size_t i = 0; i < grouped.size(); ++i) {
        if (!std::isfinite(grouped[i]) || !std::isfinite(baseline[i])) return 3;
        const double error = grouped[i] - baseline[i];
        max_abs = std::max(max_abs, std::abs(error));
        err2 += error * error;
        ref2 += (double) baseline[i] * baseline[i];
    }
    printf("relative L2 %.6g, max absolute %.6g\n", std::sqrt(err2 / ref2), max_abs);
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
