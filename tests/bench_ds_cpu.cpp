// The CPU expert pool's speed on real experts of a deepseek41 GGUF, as decode uses it: T=1 windows with a few experts
// each (cold: the experts rotate through a set far larger than the caches; warm: the same experts every call), and
// verify-window shapes (T tokens per expert, the multi-token kernels).
//   bench_ds_cpu MODEL.gguf [layer] [experts in the store = 96] [experts per call = 3]
//   THREADS=24 BNK_CPU_CHUNKS=1 BNK_CPU_PIN=0 BNK_CPU_MDOT1=0 ...
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/gguf_model.h"
#include "cpu/expert_pool.h"
#include "deepseek/ds_model.h"
#include "ggml-cpu.h"
#include "kernels/gemv.h"
#include "kernels/moe.h"
#include <cuda_runtime.h>

using namespace bnk;

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: bench_ds_cpu MODEL.gguf [layer] [n_store] [per_call]\n"); return 1; }
    ggml_cpu_init();
    const int il = argc > 2 ? atoi(argv[2]) : 10;
    const int n_store = argc > 3 ? atoi(argv[3]) : 96;
    const int per_call = argc > 4 ? atoi(argv[4]) : 3;
    GgufModel g;
    g.open(argv[1]);
    const DsConfig c = load_ds_config(g);
    Model ev;
    ev.cfg.n_layer = c.n_layer; ev.cfg.n_embd = c.n_embd; ev.cfg.n_expert = c.n_expert; ev.cfg.n_expert_used = c.n_used;
    ev.cfg.n_ff_exp = c.n_ff;
    ev.layers.assign(c.n_layer, LayerWeights{});
    for (int l = 0; l < c.n_layer; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const TensorRef & gt = g.get(b + "ffn_gate_exps.weight"), & ut = g.get(b + "ffn_up_exps.weight"), & dt = g.get(b + "ffn_down_exps.weight");
        LayerWeights & L = ev.layers[l];
        L.gate_type = gt.type; L.up_type = ut.type; L.down_type = dt.type;
        L.gate_bytes = gt.nbytes / c.n_expert; L.up_bytes = ut.nbytes / c.n_expert; L.down_bytes = dt.nbytes / c.n_expert;
        L.gate_src = gt.data; L.up_src = ut.data; L.down_src = dt.data;
    }
    const int E = c.n_embd;
    const LayerWeights & L = ev.layers[il];
    const double blob_mb = (L.gate_bytes + L.up_bytes + L.down_bytes) / 1048576.0;
    printf("layer %d: gate %s up %s down %s, %.2f MiB per expert, %d experts in the store\n", il, ggml_type_name((ggml_type) L.gate_type),
           ggml_type_name((ggml_type) L.up_type), ggml_type_name((ggml_type) L.down_type), blob_mb, n_store);
    std::vector<char> skip((size_t) c.n_layer * c.n_expert, 1);
    for (int e = 0; e < n_store; ++e) skip[(size_t) il * c.n_expert + e] = 0;
    ExpertStore st;
    st.build(ev, 8, false, &skip);
    const int threads = getenv("THREADS") ? atoi(getenv("THREADS")) : 24;
    CpuExpertPool pool;
    pool.init(ev, st, threads);
    cpu_experts_set_swiglu_limit(c.swiglu_limit);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int Tmax = 8;
    std::vector<float> x((size_t) Tmax * E), out((size_t) Tmax * E);
    for (auto & v : x) v = nd(rng);
    auto bench = [&](const char * what, int T, bool cold, int tokens_per_expert) {
        // tasks: per_call experts, each with tokens_per_expert tokens (tokens round-robin)
        std::vector<ExpertTask> tasks;
        int e0 = 0;
        auto make = [&]() {
            tasks.clear();
            for (int j = 0; j < per_call; ++j) {
                const int e = (e0 + j) % n_store;
                for (int t = 0; t < tokens_per_expert; ++t) tasks.push_back(ExpertTask{(t + j) % T, j, e, 0.3f});
            }
            if (cold) e0 = (e0 + per_call) % n_store;
        };
        make();
        for (int i = 0; i < 3; ++i) { pool.run(il, T, x.data(), tasks, out.data()); make(); }
        const int reps = cold ? std::max(8, 2 * n_store / per_call) : 30;
        const double t0 = now_ms();
        for (int i = 0; i < reps; ++i) { pool.run(il, T, x.data(), tasks, out.data()); make(); }
        const double ms = (now_ms() - t0) / reps;
        printf("%-44s %7.3f ms per call  (%5.1f GB/s of weights, %.3f ms per expert)\n", what, ms, per_call * blob_mb * 1.048576 / ms,
               ms / per_call);
    };
    // BNK_HOST_GPU=1: the GPU computing experts straight from the page-locked store over PCIe (the host share) vs a DMA
    // copy of the same bytes, and the same kernels on a VRAM copy (compute alone)
    if (getenv("BNK_HOST_GPU") && st.dev_base()) {
        const int F = c.n_ff, Tt = getenv("BNK_HOST_GPU_T") ? atoi(getenv("BNK_HOST_GPU_T")) : 4;
        const size_t bb = st.blob_bytes(il);
        float * dx; cudaMalloc(&dx, (size_t) Tt * E * 4); cudaMemcpy(dx, x.data(), (size_t) Tt * E * 4, cudaMemcpyHostToDevice);
        ActQ8 a; a.cols_pad = (E + 31) / 32 * 32; a.T = Tt; a.cols = E;
        cudaMalloc(&a.q, (size_t) Tt * a.cols_pad); cudaMalloc(&a.d, (size_t) Tt * a.cols_pad / 32 * 4);
        cudaMalloc(&a.s, (size_t) Tt * a.cols_pad / 16 * 2); cudaMalloc(&a.h, (size_t) Tt * a.cols_pad * 2);
        quantize_act(dx, E, Tt, E, a, 0);
        MoeScratch ms;
        cudaMalloc(&ms.hits, sizeof(HitList));
        cudaMalloc(&ms.gu, (size_t) kMaxRouted * kMaxWindow * 2 * F * 4); cudaMalloc(&ms.hq, (size_t) kMaxRouted * kMaxWindow * F);
        cudaMalloc(&ms.hd, (size_t) kMaxRouted * kMaxWindow * F / 32 * 4); cudaMalloc(&ms.part, (size_t) kMaxRouted * kMaxWindow * E * 4);
        MoeLayerDesc hd;
        hd.base = st.dev_base() + st.layer_offset(il); hd.blob = bb;
        hd.gate_type = L.gate_type; hd.down_type = L.down_type;
        if (st.is_rlay(il)) {
            const RLayout & gl = st.gate_layout(il), & dl = st.down_layout(il);
            hd.rlay = 1; hd.gate_bytes = st.gate_bytes(il); hd.up_bytes = st.up_bytes(il);
            hd.grow = gl.row_bytes; hd.drow = dl.row_bytes;
            const uint32_t g5[5] = {gl.off_a, gl.off_b, gl.off_c, gl.off_d, gl.off_e}, d5[5] = {dl.off_a, dl.off_b, dl.off_c, dl.off_d, dl.off_e};
            for (int i = 0; i < 5; ++i) { hd.go[i] = g5[i]; hd.dof[i] = d5[i]; }
        } else {
            hd.rlay = 0; hd.gate_bytes = L.gate_bytes; hd.up_bytes = L.up_bytes;
            hd.grow = ggml_row_size((ggml_type) L.gate_type, E); hd.drow = ggml_row_size((ggml_type) L.down_type, F);
        }
        hd.slot_lo = 1 << 24; hd.slot_hi = (1 << 24) + (1 << 20);
        uint8_t * vram; cudaMalloc(&vram, bb * 4);
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto timed = [&](auto f) { f(); cudaEventRecord(e0); for (int r = 0; r < 10; ++r) f(); cudaEventRecord(e1); cudaEventSynchronize(e1);
                                   float ms_; cudaEventElapsedTime(&ms_, e0, e1); return ms_ / 10; };
        const uint32_t tmask = (1u << Tt) - 1u;
        for (int nexp : {1, 2, 4}) {
            HitList h{};
            h.n = nexp;
            const uint8_t * host0 = st.blob(il, 0);
            for (int i = 0; i < nexp; ++i) {
                const int ex = i * 7;   // experts 0, 7, 14, 21 of the store (their blob numbers)
                const int b = (int) ((st.blob(il, ex) - host0) / bb);
                h.e[i].expert = ex; h.e[i].slot = (1 << 24) + b; h.e[i].mask = tmask;
                for (int t = 0; t < Tt; ++t) h.e[i].w[t] = 1.f;
            }
            cudaMemcpy(ms.hits, &h, sizeof(HitList), cudaMemcpyHostToDevice);
            const float zc = timed([&] { moe_hits(hd, ms, a, Tt, nexp, E, F, 0); });
            const float dma = timed([&] { for (int i = 0; i < nexp; ++i) cudaMemcpyAsync(vram + i * bb, st.blob(il, h.e[i].expert), bb, cudaMemcpyHostToDevice, 0); });
            MoeLayerDesc vd = hd; vd.base = vram;
            HitList hv = h;
            for (int i = 0; i < nexp; ++i) hv.e[i].slot = (1 << 24) + i;
            cudaMemcpy(ms.hits, &hv, sizeof(HitList), cudaMemcpyHostToDevice);
            const float vr = timed([&] { moe_hits(vd, ms, a, Tt, nexp, E, F, 0); });
            printf("host GPU (T=%d), %d expert(s): zero-copy %.3f ms (%.1f GB/s) | DMA %.3f ms (%.1f GB/s) | VRAM %.3f ms (%.1f GB/s) (%s)\n",
                   Tt, nexp, zc, nexp * bb / (zc * 1e6), dma, nexp * bb / (dma * 1e6), vr, nexp * bb / (vr * 1e6), cudaGetErrorString(cudaGetLastError()));
        }
        return 0;
    }
    char buf[128];
    snprintf(buf, sizeof buf, "T=1, %d experts, cold (decode)", per_call); bench(buf, 1, true, 1);
    snprintf(buf, sizeof buf, "T=1, %d experts, warm (same experts)", per_call); bench(buf, 1, false, 1);
    snprintf(buf, sizeof buf, "T=4, %d experts x 4 tokens, cold (verify)", per_call); bench(buf, 4, true, 4);
    snprintf(buf, sizeof buf, "T=6, %d experts x 6 tokens, cold (dspark)", per_call); bench(buf, 6, true, 6);
    snprintf(buf, sizeof buf, "T=8, %d experts x 8 tokens, cold", per_call); bench(buf, 8, true, 8);
    snprintf(buf, sizeof buf, "T=8, %d experts x 2 tokens, cold", per_call); bench(buf, 8, true, 2);
    return 0;
}
