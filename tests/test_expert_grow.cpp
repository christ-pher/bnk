// test_expert_grow: an opportunistic ExpertCache::grow()/grow_async() whose ElasticBuf::ensure() fails must
// stop growing and return normally, never throw out of the finished request that gave the VRAM back.
//
// Seam (no production-code hook): a VramBudget with an impossible reserve. VramBudget::sync() derives the
// limit as used+pooled+driver-free-reserve, so a 1 TiB reserve puts the limit at 0 and make_room() refuses
// every request; ElasticBuf::ensure() then throws std::runtime_error before mapping anything (vmem.cpp).
// The cache is initialised with a 0-byte budget, so init() maps nothing (ensure(0) is a no-op) and succeeds,
// leaving every expert non-resident for grow() to plan. The synthetic model/store are tiny (one 64-wide
// layer, four experts, layout()-only store): total VRAM touched is a few KiB of staging plus the slot table.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

#include <cuda_runtime.h>

#include "core/expert_cache.h"
#include "core/vmem.h"
#include "ggml.h"

using namespace bnk;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    setenv("BNK_VMEM_LOG", "1", 1);   // the catch in grow_impl logs through this gate

    // Establish a CUDA context on device 0 (the driver VMM calls in vmem.cpp need one); touch 8 bytes only.
    CHECK(cudaSetDevice(0) == cudaSuccess);
    void * scratch = nullptr;
    CHECK(cudaMalloc(&scratch, 8) == cudaSuccess);
    CHECK(cudaFree(scratch) == cudaSuccess);

    Model m;
    m.cfg.n_layer = 1;
    m.cfg.n_expert = 4;
    m.cfg.n_expert_used = 1;
    m.cfg.n_embd = 64;
    m.cfg.n_ff_exp = 64;
    m.layers.resize(1);
    LayerWeights & L = m.layers[0];
    L.gate_type = L.up_type = L.down_type = GGML_TYPE_Q8_0;   // a format r_layout() supports (slot_bytes needs it)
    L.gate_bytes = L.up_bytes = L.down_bytes = 256;              // one expert blob: 3 x 256 B, 64-aligned

    ExpertStore st;
    st.layout(m);   // blob sizes only, no host arena (blob() stays nullptr; the failing grow never fills)

    VramBudget vb;
    vb.set_reserve((size_t) 1 << 40);   // 1 TiB kept free: the budget limit collapses to 0, make_room refuses

    ExpertCache cache;
    cache.init(m, st, /*budget=*/0, Ranking{}, (cudaStream_t) 0, false, &vb);
    CHECK(cache.resident() == 0);
    CHECK(cache.slots(0) == 0);
    CHECK(cache.bytes() == 0);
    CHECK(cache.unmapped(0) == m.cfg.n_expert);

    const size_t sb = ExpertCache::slot_bytes(m, 0);
    CHECK(sb > 0);
    // Enough avail for the planner to take at least one slot: the first slot's slot_add is
    // vmem_round(sb) - 0 (nothing mapped yet), so this cannot pass vacuously through an empty plan.
    const size_t avail = vmem_round(sb) * (size_t) m.cfg.n_expert;
    CHECK(!vb.make_room(1 << 20));   // seam sanity: the budget really refuses, so ensure() really throws

    auto try_grow = [&](bool async) -> size_t {
        try {
            const size_t done = async ? cache.grow_async(avail, (cudaStream_t) 0) : cache.grow(avail, (cudaStream_t) 0);
            printf("%s returned %zu bytes mapped\n", async ? "grow_async" : "grow", done);
            return done;
        } catch (const std::exception & e) {
            printf("FAIL: %s let an exception escape: %s\n", async ? "grow_async" : "grow", e.what());
            ++fails;
            return (size_t) -1;
        }
    };

    CHECK(try_grow(false) == 0);
    CHECK(cache.resident() == 0);
    CHECK(cache.slots(0) == 0);
    CHECK(cache.bytes() == 0);
    CHECK(cache.unmapped(0) == m.cfg.n_expert);
    CHECK(!cache.has_empty());
    for (int e = 0; e < m.cfg.n_expert; ++e) CHECK(cache.slot_of(0, e) == -1);

    // The cache stays usable: the async door fails the same way, and shrink() still runs.
    CHECK(try_grow(true) == 0);
    CHECK(cache.resident() == 0 && cache.slots(0) == 0 && !cache.has_empty());
    try {
        CHECK(cache.shrink(0, (cudaStream_t) 0) == 0);
    } catch (const std::exception & e) {
        printf("FAIL: shrink after the failed grows threw: %s\n", e.what());
        ++fails;
    }

    printf(fails ? "expert grow: FAILURES\n" : "expert grow: all OK\n");
    return fails ? 1 : 0;
}
