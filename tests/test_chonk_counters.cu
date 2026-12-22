// test_chonk_counters: drives the real ChonkEngine offload finish kernels on a fabricated minimal
// one-block Stage (no model file) and checks the per-layer lifetime counters:
//
//   moe_offload_decode_finish: layer_routed[b0+lb] += T*n_used, layer_misses[b0+lb] += misses
//   moe_offload_prefill:       layer_routed[b0+lb] += T*n_used
//
// The Stage/CPU-pool/host-store seams are filled with tiny real buffers (L=768 because the combine
// kernels are hard-launched with 192 threads; F=256; one expert resident, one a CPU-pool miss) so
// the increments below fail if the += lines in chonk_engine.cpp are removed.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "chonk/chonk_engine.h"

#include <sys/mman.h>

#include "core/util.h"
#include "ggml.h"
#include "kernels/rfmt.h"
#include "kernels/rfmt_impl.h"

using namespace bnk;

namespace {
int fail(const char * what, int64_t got, int64_t want) {
    std::fprintf(stderr, "FAIL: %s: got %lld, want %lld\n", what, (long long) got, (long long) want);
    return 1;
}
}  // namespace

int main() {
    CUDA_CHECK(cudaSetDevice(0));

    constexpr int kE = 32;       // emitted rows' width (lat_up output), only the GEMV row count matters
    constexpr int kL = 768;      // combine kernels launch 192 threads over L/4
    constexpr int kF = 256;      // expert FFN width (a multiple of 128 for the TC wave kernel)
    constexpr int kNExp = 4, kUsed = 2;
    constexpr int kB0 = 1;       // the stage covers global block 1 only, so counters index b0 + lb = 1

    ChonkEngine eng;
    ChonkConfig & cfg = ChonkOffloadTestAccess::config(eng);
    cfg.E = kE;
    cfg.n_block = 2;
    cfg.ffn = {0, 'E'};
    cfg.mixer = {'M', 'M'};
    cfg.n_exp = kNExp;
    cfg.n_used = kUsed;
    cfg.L = kL;
    cfg.F_exp = kF;
    cfg.clamp = 16.f;
    cfg.eps = 1e-5f;
    cfg.w_scale = 1.f;

    // Sentinels prove the right layer (and only it) moved.
    eng.layer_routed = {7, 11};
    eng.layer_misses = {3, 5};

    // Fabricated host expert store: one MoE layer (global block 1), zeroed MXFP4 blobs.
    const RLayout up_L = r_layout(F_MXFP4, kL);
    const RLayout dn_L = r_layout(F_MXFP4, kF);
    const size_t up_bytes = (size_t) kF * up_L.row_bytes;
    const size_t dn_bytes = (size_t) kL * dn_L.row_bytes;
    const size_t blob_bytes = (up_bytes + dn_bytes + 63) & ~(size_t) 63;
    const size_t store_bytes = (size_t) kNExp * blob_bytes;
    void * store_base = mmap(nullptr, store_bytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (store_base == MAP_FAILED) {
        std::fprintf(stderr, "FAIL: mmap of the fabricated host store\n");
        return 1;
    }
    ChonkHostStore & store = ChonkOffloadTestAccess::host_store(eng);
    ChonkOffloadTestAccess::seed_host_store(store, (uint8_t *) store_base, store_bytes, up_bytes, dn_bytes,
                                            blob_bytes, up_L, dn_L, kNExp, 1, {-1, 0});

    ChonkOffloadTestAccess::cpu_pool(eng).init(1, kChonkWin, kUsed, kL, kF);

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    ChonkOffloadTestAccess::Stage stage;
    stage.dev = 0;
    stage.st = st;
    stage.W.b0 = kB0;
    stage.W.b1 = kB0 + 1;
    stage.W.blocks.resize(1);
    ChonkBlock & B = stage.W.blocks[0];
    B.ffn = 'E';
    B.lat_norm = nullptr;   // the combine kernels skip RMSNorm without it
    B.exp_up.row_bytes = up_L.row_bytes;
    B.exp_up.layout = 1;
    B.exp_up.r_off[0] = up_L.off_a; B.exp_up.r_off[1] = up_L.off_b;
    B.exp_up.r_off[2] = up_L.off_c; B.exp_up.r_off[3] = up_L.off_d; B.exp_up.r_off[4] = up_L.off_e;
    B.exp_down.row_bytes = dn_L.row_bytes;
    B.exp_down.layout = 1;
    B.exp_down.r_off[0] = dn_L.off_a; B.exp_down.r_off[1] = dn_L.off_b;
    B.exp_down.r_off[2] = dn_L.off_c; B.exp_down.r_off[3] = dn_L.off_d; B.exp_down.r_off[4] = dn_L.off_e;

    // Exactly one cache slot: expert 0 resident, the rest misses.
    stage.cache.init(0, store, cfg, kB0, kB0 + 1, blob_bytes, Ranking{}, 1, st, false);
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (stage.cache.slot_of(0, 0) != 0 || stage.cache.slot_of(0, 1) >= 0) {
        std::fprintf(stderr, "FAIL: fabricated cache residency (slot0=%d slot1=%d)\n",
                     stage.cache.slot_of(0, 0), stage.cache.slot_of(0, 1));
        return 1;
    }

    DevBuf<float> bias;
    bias.alloc(kNExp);   // zeroed by alloc(); the routes below only need valid memory
    B.exp_bias = bias.p;

    // ---- decode finish: T=1, pairs (expert 0 hit, expert 1 miss) -> +2 routed, +1 miss
    {
        constexpr int T = 1, P = T * kUsed;
        int32_t * h_ids = stage.cache.h_ids();
        float * h_w = stage.cache.h_w();
        float * h_lat = stage.cache.h_lat();
        h_ids[0] = 0;
        h_ids[1] = 1;
        h_w[0] = h_w[1] = 0.5f;
        std::memset(h_lat, 0, (size_t) T * kL * sizeof(float));
        CUDA_CHECK(cudaEventRecord(stage.cache.ev_route(), st));

        stage.mids.alloc(P);
        stage.mw.alloc(P);
        stage.my.alloc((size_t) P * kL);   // zeroed by alloc(); the hit expert reads slot 0
        stage.mplan.alloc(chonk_moe_plan_ints(P, kNExp));   // unused on the T=1 DIRECT combine path
        const int32_t ids_dev[P] = {0, 1};
        const float w_dev[P] = {0.5f, 0.5f};
        CUDA_CHECK(cudaMemcpy(stage.mids.p, ids_dev, P * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(stage.mw.p, w_dev, P * sizeof(float), cudaMemcpyHostToDevice));

        stage.act_scq.alloc((size_t) kMaxGemvRows * kL);
        stage.act_scd.alloc((size_t) kMaxGemvRows * kL / 32);
        stage.act_sc.q = stage.act_scq.p;
        stage.act_sc.d = stage.act_scd.p;
        stage.act_sc.s = nullptr;
        stage.act_sc.h = nullptr;

        // lat_up: a zeroed Q8_0 [kE][kL] matrix, so the trailing GEMV is a real dp4a launch.
        DevBuf<uint8_t> lat_up_dev;
        lat_up_dev.alloc((size_t) kE * ggml_row_size(GGML_TYPE_Q8_0, kL));
        B.lat_up.data = lat_up_dev.p;
        B.lat_up.type = GGML_TYPE_Q8_0;
        B.lat_up.rows = kE;
        B.lat_up.cols = kL;
        B.lat_up.row_bytes = ggml_row_size(GGML_TYPE_Q8_0, kL);
        B.lat_up.layout = 0;
        B.lat_up.scale = 1.f;

        DevBuf<float> out_u;
        out_u.alloc((size_t) T * kE);
        ChonkOffloadTestAccess::decode_finish(eng, stage, 0, T, out_u.p, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        if (eng.layer_routed[1] != 13) return fail("decode layer_routed[b0]", eng.layer_routed[1], 13);
        if (eng.layer_misses[1] != 6) return fail("decode layer_misses[b0]", eng.layer_misses[1], 6);
        if (eng.layer_routed[0] != 7 || eng.layer_misses[0] != 3) {
            std::fprintf(stderr, "FAIL: decode touched layer 0 (routed=%lld misses=%lld)\n",
                         (long long) eng.layer_routed[0], (long long) eng.layer_misses[0]);
            return 1;
        }
        printf("decode finish: layer_routed[b0]=%lld layer_misses[b0]=%lld\n",
               (long long) eng.layer_routed[1], (long long) eng.layer_misses[1]);
    }

    // ---- prefill: T=2 zero logits -> +4 routed, misses untouched
    {
        constexpr int T = 2, P = T * kUsed;
        stage.rlog.alloc((size_t) T * kNExp);
        stage.lat.alloc((size_t) T * kL);
        stage.tc_xh.alloc((size_t) T * kL);
        stage.tc_hh.alloc((size_t) P * kF);
        stage.tc_dh.alloc((size_t) P * kL);
        stage.mperm.alloc(P);
        stage.minv.alloc(P);
        stage.mids.alloc(P);   // route rewrites these on device
        stage.mw.alloc(P);
        stage.tc_items_up.alloc(kNExp);
        stage.tc_items_dn.alloc(kNExp);
        stage.tc_max_blocks = chonk_moe_tc_max_blocks(P, kNExp);
        stage.tc_blocks.alloc(stage.tc_max_blocks);
        for (int b = 0; b < 2; ++b) {
            stage.pf_items_up[b].alloc(kNExp);
            stage.pf_items_dn[b].alloc(kNExp);
            stage.pf_blocks[b].alloc(stage.tc_max_blocks);
        }
        stage.h_pf_ids.assign(P, -1);
        // stage.gemm stays uninitialised: xbuf() is nullptr and tc_finish tolerates a null out_h.

        ChonkOffloadTestAccess::prefill(eng, stage, 0, T);
        CUDA_CHECK(cudaStreamSynchronize(st));

        if (eng.layer_routed[1] != 17) return fail("prefill layer_routed[b0]", eng.layer_routed[1], 17);
        if (eng.layer_misses[1] != 6) return fail("prefill layer_misses[b0]", eng.layer_misses[1], 6);
        if (eng.layer_routed[0] != 7 || eng.layer_misses[0] != 3) {
            std::fprintf(stderr, "FAIL: prefill touched layer 0 (routed=%lld misses=%lld)\n",
                         (long long) eng.layer_routed[0], (long long) eng.layer_misses[0]);
            return 1;
        }
        printf("prefill: layer_routed[b0]=%lld layer_misses[b0]=%lld\n",
               (long long) eng.layer_routed[1], (long long) eng.layer_misses[1]);
    }

    CUDA_CHECK(cudaStreamDestroy(st));
    printf("ok\n");
    return 0;
}
