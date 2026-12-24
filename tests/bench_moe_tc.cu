// Timing of the prompt path's tensor-core expert GEMM (moe_tc_gu + moe_tc_down) on a real layer's experts in the
// cache's R layout (raw GGUF for MXFP4), routed as a prompt group routes them: N tokens x k slots over NE experts, uniform at random.
//   build/bench_moe_tc MODEL.gguf [layer=3] [tokens=8192] [experts=256] [k=6] [reps=10]
// Set BNK_BENCH_SWIGLU_LIMIT=10 to match the DeepSeek V4.1 target device.
// Prints the time of each kernel and its rate in TFLOPS (2 flops a weight a token).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/gguf_model.h"
#include "core/util.h"
#include "ggml.h"
#include "kernels/gemv.h"
#include "kernels/moe.h"
#include "kernels/rfmt.h"

using namespace bnk;

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: bench_moe_tc MODEL.gguf [layer] [tokens] [experts] [k] [reps]\n"); return 1; }
    if (const char * clamp = getenv("BNK_BENCH_SWIGLU_LIMIT")) {
        const float limit = strtof(clamp, nullptr);
        quantize_set_swiglu_limit(limit);
        moe_tc_set_swiglu_limit(limit);
    }
    GgufModel g;
    g.open(argv[1]);
    const int il = argc > 2 ? atoi(argv[2]) : 3, N = argc > 3 ? atoi(argv[3]) : 8192, NE = argc > 4 ? atoi(argv[4]) : 256;
    const int k = argc > 5 ? atoi(argv[5]) : 6, reps = argc > 6 ? atoi(argv[6]) : 10;
    const std::string b = "blk." + std::to_string(il) + ".";
    const TensorRef & gt = g.get(b + "ffn_gate_exps.weight");
    const TensorRef & ut = g.get(b + "ffn_up_exps.weight");
    const TensorRef & dt = g.get(b + "ffn_down_exps.weight");
    if (N <= 0 || NE <= 0 || NE > gt.ne[2] || k <= 0 || k > NE || reps <= 0) {
        fprintf(stderr, "invalid token, expert, route or repetition count\n");
        return 1;
    }
    const int E = (int) gt.ne[0], F = (int) gt.ne[1];
    const size_t g_rb = ggml_row_size(gt.type, E), d_rb = ggml_row_size(dt.type, F);
    const size_t gsz = g_rb * F, dsz = d_rb * E, src_blob = 2 * gsz + dsz;
    const bool raw = (gt.type == GGML_TYPE_MXFP4 || dt.type == GGML_TYPE_MXFP4) || (getenv("BNK_BENCH_RAW") && atoi(getenv("BNK_BENCH_RAW")) != 0);
    const RLayout gl = raw ? RLayout{} : r_layout((int) gt.type, E);
    const RLayout dl = raw ? RLayout{} : r_layout((int) dt.type, F);
    const size_t blob = raw ? src_blob : ((size_t) 2 * F * gl.row_bytes + (size_t) E * dl.row_bytes + 63) / 64 * 64;
    uint8_t * src, * base;
    CUDA_CHECK(cudaMalloc(&src, src_blob));
    CUDA_CHECK(cudaMalloc(&base, blob * NE));
    uint8_t ** ddst;
    CUDA_CHECK(cudaMalloc(&ddst, sizeof(void *)));
    std::vector<uint8_t> h(src_blob);
    for (int e = 0; e < NE; ++e) {   // one expert at a time through the source buffer
        memcpy(h.data(), gt.data + (size_t) e * gsz, gsz);
        memcpy(h.data() + gsz, ut.data + (size_t) e * gsz, gsz);
        memcpy(h.data() + 2 * gsz, dt.data + (size_t) e * dsz, dsz);
        uint8_t * dst = base + e * blob;
        if (raw) {
            CUDA_CHECK(cudaMemcpy(dst, h.data(), src_blob, cudaMemcpyHostToDevice));
            continue;
        }
        CUDA_CHECK(cudaMemcpy(src, h.data(), src_blob, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ddst, &dst, sizeof(void *), cudaMemcpyHostToDevice));
        moe_repack_blobs(src, src_blob, ddst, 1, F, E, (int) gt.type, g_rb, (int) dt.type, d_rb, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    MoeLayerDesc d;
    d.base = base;
    d.blob = blob;
    d.gate_bytes = d.up_bytes = raw ? gsz : (size_t) F * gl.row_bytes;
    d.gate_type = (int) gt.type;
    d.down_type = (int) dt.type;
    d.grow = raw ? g_rb : gl.row_bytes;
    d.drow = raw ? d_rb : dl.row_bytes;
    d.rlay = !raw;
    const uint32_t g5[5] = {gl.off_a, gl.off_b, gl.off_c, gl.off_d, gl.off_e}, d5[5] = {dl.off_a, dl.off_b, dl.off_c, dl.off_d, dl.off_e};
    for (int i = 0; i < 5; ++i) { d.go[i] = g5[i]; d.dof[i] = d5[i]; }
    // routing: k distinct experts a token, uniform
    std::mt19937 rng(7);
    const int P = N * k;
    std::vector<int> ids(P);
    for (int t = 0; t < N; ++t)
        for (int s = 0; s < k; ++s) {
            int e;
            bool dup;
            do {
                e = (int) (rng() % NE);
                dup = false;
                for (int q = 0; q < s; ++q) dup = dup || ids[t * k + q] == e;
            } while (dup);
            ids[t * k + s] = e;
        }
    std::vector<int> cnt(NE, 0), off(NE + 1, 0);
    for (int i = 0; i < P; ++i) cnt[ids[i]]++;
    for (int e = 0; e < NE; ++e) off[e + 1] = off[e] + cnt[e];
    std::vector<int> fill(off.begin(), off.end() - 1), perm(P);
    for (int i = 0; i < P; ++i) perm[fill[ids[i]]++] = i / k;
    std::vector<TcItem> items;
    std::vector<TcBlock> blocks;
    for (int e = 0; e < NE; ++e) {
        if (!cnt[e]) continue;
        items.push_back(TcItem{base + e * blob, off[e], cnt[e], e});
        for (int t0 = 0; t0 < cnt[e]; t0 += kTcTile) blocks.push_back(TcBlock{(int) items.size() - 1, t0});
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<half> hx((size_t) N * E);
    for (auto & v : hx) v = __float2half(nd(rng));
    half * dx, * dh, * dD; int32_t * dperm; TcItem * dit; TcBlock * dbl;
    CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
    CUDA_CHECK(cudaMalloc(&dperm, P * 4));
    CUDA_CHECK(cudaMalloc(&dh, (size_t) P * F * 2));
    CUDA_CHECK(cudaMalloc(&dD, (size_t) P * E * 2));
    CUDA_CHECK(cudaMalloc(&dit, items.size() * sizeof(TcItem)));
    CUDA_CHECK(cudaMalloc(&dbl, blocks.size() * sizeof(TcBlock)));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dperm, perm.data(), P * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dit, items.data(), items.size() * sizeof(TcItem), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dbl, blocks.data(), blocks.size() * sizeof(TcBlock), cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1, e2;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1)); CUDA_CHECK(cudaEventCreate(&e2));
    auto measure = [&](bool narrow_gate, bool narrow_down) {
        double tg = 0, td = 0;
        for (int r = 0; r <= reps; ++r) {   // rep 0 warms up
            CUDA_CHECK(cudaEventRecord(e0));
            moe_tc_gu(dit, dbl, (int) blocks.size(), d, dx, E, dperm, dh, E, F, 0, narrow_gate);
            CUDA_CHECK(cudaEventRecord(e1));
            moe_tc_down(dit, dbl, (int) blocks.size(), d, dh, dD, E, F, 0, narrow_down);
            CUDA_CHECK(cudaEventRecord(e2));
            CUDA_CHECK(cudaEventSynchronize(e2));
            float a, c;
            CUDA_CHECK(cudaEventElapsedTime(&a, e0, e1));
            CUDA_CHECK(cudaEventElapsedTime(&c, e1, e2));
            if (r) { tg += a; td += c; }
        }
        tg /= reps; td /= reps;
        const double fl_g = 2.0 * P * 2.0 * F * E, fl_d = 2.0 * P * (double) F * E;
        printf("layer %d (%s gate/up, %s down, E %d F %d): %d tokens x %d over %d experts, %zu tiles\n", il, ggml_type_name(gt.type),
               ggml_type_name(dt.type), E, F, N, k, NE, blocks.size());
        printf("tiles %d/%d: gate/up %.2f ms (%.1f TFLOPS), down %.2f ms (%.1f TFLOPS), total %.2f ms (%.1f TFLOPS)\n",
               narrow_gate ? kTcNarrowTile : kTcTile, narrow_down ? kTcNarrowTile : kTcTile, tg, fl_g / tg / 1e9, td,
               fl_d / td / 1e9, tg + td, (fl_g + fl_d) / (tg + td) / 1e9);
    };
    std::vector<float> gemv_pairs;
    if (gt.type == GGML_TYPE_MXFP4 || dt.type == GGML_TYPE_MXFP4) {
        DevBuf<float> x, gu, down, scale_x, scale_h;
        DevBuf<int8_t> quant_x, quant_h;
        DevBuf<half> half_x, half_h;
        x.alloc((size_t) N * E);
        gu.alloc((size_t) N * 2 * F);
        down.alloc((size_t) N * E);
        quant_x.alloc((size_t) N * E);
        quant_h.alloc((size_t) N * F);
        scale_x.alloc((size_t) N * E / 32);
        scale_h.alloc((size_t) N * F / 32);
        half_x.alloc((size_t) N * E);
        half_h.alloc((size_t) N * F);
        std::vector<float> xf(hx.size());
        std::transform(hx.begin(), hx.end(), xf.begin(), [](half v) { return __half2float(v); });
        CUDA_CHECK(cudaMemcpy(x.p, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice));
        ActQ8 aq{}, hq{};
        aq.q = quant_x.p; aq.d = scale_x.p; aq.h = half_x.p;
        hq.q = quant_h.p; hq.d = scale_h.p; hq.h = half_h.p;
        quantize_act(x.p, E, N, E, aq, 0);
        auto run_expert = [&](const TcItem & item) {
            QMat gate_up{item.blob, d.gate_type, 2 * F, E, g_rb};
            QMat down_mat{item.blob + 2 * gsz, d.down_type, E, F, d_rb};
            gemv(gate_up, &aq, nullptr, 0, N, gu.p, 2 * F, false, 0);
            quantize_act_silu_mul(gu.p, gu.p + F, 2 * F, N, F, hq, 0);
            gemv(down_mat, &hq, nullptr, 0, N, down.p, E, false, 0);
        };
        double elapsed = 0;
        for (int rep = 0; rep <= reps; ++rep) {
            CUDA_CHECK(cudaEventRecord(e0));
            for (const auto & item : items) run_expert(item);
            CUDA_CHECK(cudaEventRecord(e2));
            CUDA_CHECK(cudaEventSynchronize(e2));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e2));
            if (rep) elapsed += ms;
        }
        printf("GEMV expert loop (excluding routed reduction): %.2f ms\n", elapsed / reps);
        gemv_pairs.resize((size_t) P * E);
        std::vector<float> gemv_rows((size_t) N * E);
        for (const auto & item : items) {
            run_expert(item);
            CUDA_CHECK(cudaMemcpy(gemv_rows.data(), down.p, gemv_rows.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = item.p0; i < item.p0 + item.n; ++i)
                std::copy_n(gemv_rows.data() + (size_t) perm[i] * E, E, gemv_pairs.data() + (size_t) i * E);
        }

    }
    measure(false, false);
    if (*std::max_element(cnt.begin(), cnt.end()) <= kTcNarrowTile) {
        std::vector<half> wide((size_t) P * E), narrow(wide.size());
        const size_t bytes = wide.size() * sizeof(half);
        CUDA_CHECK(cudaMemcpy(wide.data(), dD, bytes, cudaMemcpyDeviceToHost));
        if (!gemv_pairs.empty()) {
            double error2 = 0, ref2 = 0, max_abs = 0;
            for (size_t i = 0; i < wide.size(); ++i) {
                const double output = __half2float(wide[i]), reference = gemv_pairs[i];
                if (!std::isfinite(output) || !std::isfinite(reference)) return 3;
                const double delta = output - reference;
                error2 += delta * delta;
                ref2 += reference * reference;
                max_abs = std::max(max_abs, std::abs(delta));
            }
            printf("tensor-core vs GEMV expert pairs: relative L2 %.6g, max absolute %.6g\n",
                   ref2 > 0 ? std::sqrt(error2 / ref2) : std::sqrt(error2), max_abs);
        }

        for (bool narrow_down : {false, true}) {
            measure(true, narrow_down);
            CUDA_CHECK(cudaMemcpy(narrow.data(), dD, bytes, cudaMemcpyDeviceToHost));
            const bool exact = memcmp(wide.data(), narrow.data(), bytes) == 0;
            printf("narrow vs wide output: %s\n", exact ? "bit identical" : "DIFFERENT");
            if (!exact) return 2;
        }
    }
    if (getenv("BNK_BENCH_PEER") && items.size() >= 2) {
        const bool copy_weights = env_int("BNK_BENCH_PEER_WEIGHT_COPY", 0) != 0;
        const size_t split = items.size() / 2;
        const int first_peer_pair = items[split].p0;
        const int local_blocks = (int) (std::find_if(blocks.begin(), blocks.end(), [&](const TcBlock & block) {
            return block.item >= (int) split;
        }) - blocks.begin());
        const size_t peer_weight_bytes = (size_t) (NE - items[split].expert) * blob;
        const size_t out_bytes = (size_t) P * E * sizeof(half);
        const size_t peer_out_bytes = (size_t) (P - first_peer_pair) * E * sizeof(half);
        const size_t peer_out_offset = (size_t) first_peer_pair * E;
        std::vector<half> local((size_t) P * E), split_output(local.size());
        auto launch = [&](const TcItem * it, const TcBlock * bl, int count, const half * in, const int * permutation,
                          half * hidden, half * out, cudaStream_t stream) {
            moe_tc_gu(it, bl, count, d, in, E, permutation, hidden, E, F, stream);
            moe_tc_down(it, bl, count, d, hidden, out, E, F, stream);
        };
        half * split_out;
        CUDA_CHECK(cudaMalloc(&split_out, out_bytes));
        CUDA_CHECK(cudaMemset(split_out, 0xff, out_bytes));
        int available = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&available, 1, 0));
        if (!available) { fprintf(stderr, "peer device cannot access GPU 0\n"); return 4; }
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaDeviceEnablePeerAccess(0, 0));
        if (const char * clamp = getenv("BNK_BENCH_SWIGLU_LIMIT"))
            moe_tc_set_swiglu_limit(strtof(clamp, nullptr));
        DevBuf<uint8_t> peer_base;
        DevBuf<half> peer_x, peer_h, peer_out;
        DevBuf<int> peer_perm;
        DevBuf<TcItem> peer_items;
        DevBuf<TcBlock> peer_blocks;
        peer_base.alloc(peer_weight_bytes);
        peer_x.alloc(hx.size());
        peer_h.alloc((size_t) P * F);
        peer_out.alloc(local.size());
        peer_perm.alloc(P);
        peer_items.alloc(items.size());
        peer_blocks.alloc(blocks.size());
        cudaStream_t remote;
        CUDA_CHECK(cudaStreamCreateWithFlags(&remote, cudaStreamNonBlocking));
        auto remote_items = items;
        for (size_t i = split; i < items.size(); ++i)
            remote_items[i].blob = peer_base.p + (size_t) (items[i].expert - items[split].expert) * blob;
        CUDA_CHECK(cudaMemcpyPeerAsync(peer_base.p, 1, items[split].blob, 0, peer_weight_bytes, remote));
        CUDA_CHECK(cudaMemcpyAsync(peer_items.p + split, remote_items.data() + split, (items.size() - split) * sizeof(TcItem),
                                   cudaMemcpyHostToDevice, remote));
        CUDA_CHECK(cudaMemcpyAsync(peer_blocks.p, blocks.data() + local_blocks, (blocks.size() - local_blocks) * sizeof(TcBlock),
                                   cudaMemcpyHostToDevice, remote));
        CUDA_CHECK(cudaMemcpyAsync(peer_perm.p, perm.data(), P * sizeof(int), cudaMemcpyHostToDevice, remote));
        CUDA_CHECK(cudaStreamSynchronize(remote));
        CUDA_CHECK(cudaSetDevice(0));
        launch(dit, dbl, (int) blocks.size(), dx, dperm, dh, dD, 0);
        CUDA_CHECK(cudaMemcpy(local.data(), dD, out_bytes, cudaMemcpyDeviceToHost));
        double baseline_ms = 0, split_ms = 0;
        using Clock = std::chrono::steady_clock;
        for (int rep = 0; rep <= reps; ++rep) {
            const auto start = Clock::now();
            launch(dit, dbl, (int) blocks.size(), dx, dperm, dh, dD, 0);
            CUDA_CHECK(cudaStreamSynchronize(0));
            const auto baseline_end = Clock::now();

            CUDA_CHECK(cudaSetDevice(1));
            if (copy_weights)
                CUDA_CHECK(cudaMemcpyPeerAsync(peer_base.p, 1, items[split].blob, 0, peer_weight_bytes, remote));
            CUDA_CHECK(cudaMemcpyPeerAsync(peer_x.p, 1, dx, 0, hx.size() * sizeof(half), remote));
            launch(peer_items.p, peer_blocks, (int) blocks.size() - local_blocks, peer_x, peer_perm,
                   peer_h, peer_out, remote);
            CUDA_CHECK(cudaMemcpyPeerAsync(split_out + peer_out_offset, 0, peer_out.p + peer_out_offset, 1, peer_out_bytes, remote));
            CUDA_CHECK(cudaSetDevice(0));
            launch(dit, dbl, local_blocks, dx, dperm, dh, split_out, 0);
            CUDA_CHECK(cudaStreamSynchronize(0));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaStreamSynchronize(remote));
            CUDA_CHECK(cudaSetDevice(0));
            if (rep) {
                baseline_ms += std::chrono::duration<double, std::milli>(baseline_end - start).count();
                split_ms += std::chrono::duration<double, std::milli>(Clock::now() - baseline_end).count();
            }
        }
        CUDA_CHECK(cudaMemcpy(split_output.data(), split_out, out_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(split_out));
        const bool exact = memcmp(local.data(), split_output.data(), out_bytes) == 0;
        printf("single-layer local %.2f ms, two-GPU split %.2f ms (%d/%d pairs, %s), %s\n",
               baseline_ms / reps, split_ms / reps, first_peer_pair, P - first_peer_pair,
               copy_weights ? "weights copied each call" : "resident weights", exact ? "bit identical" : "DIFFERENT");
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaStreamDestroy(remote));
        if (!exact) return 5;
    }
    return 0;
}
