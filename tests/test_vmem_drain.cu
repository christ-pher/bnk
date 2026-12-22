// ElasticBuf::ensure drain_pool retry: pooled pieces count as budget room (VramBudget::sync adds pooled_ to the
// limit), but map_pieces reuses only exact-size pieces, so a pool full of granularity-sized pieces cannot back a
// bulk-piece mapping. When the driver free left after pooling is below one bulk piece, the first map_pieces fails
// OOM even though make_room agreed; ensure must drain the pool (making the driver's free count real) and remap.
// The pre-fix code retried make_room/map_pieces without draining and threw.
//
// Setup is sized from the live driver free count, kept below 8 GiB: on a GPU mostly held by a live serve the free
// remainder is ~1 GiB, which is what the donor pools. On a near-empty GPU this SKIPs (77) rather than hogging all
// of VRAM to manufacture the same state.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "core/vmem.h"

using namespace bnk;

#define CK(x)                                                                                                       \
    do {                                                                                                            \
        cudaError_t e_ = (x);                                                                                       \
        if (e_ != cudaSuccess) {                                                                                    \
            printf("FAIL: CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);                         \
            return 1;                                                                                               \
        }                                                                                                           \
    } while (0)

int main() {
    const size_t mib = (size_t) 1 << 20;
    CK(cudaSetDevice(0));
    CK(cudaFree(nullptr));   // establish the context the driver-API calls run on
    if (const char * pool = getenv("BNK_VMEM_POOL"); pool && atoi(pool) == 0) {
        printf("SKIP: BNK_VMEM_POOL=0 disables the pool this test needs\n");
        return 77;
    }
    const size_t g = vmem_granularity();
    const size_t piece = vmem_round(std::max<size_t>(16 * mib, 4 * g));   // victim bulk piece (> donor pieces)
    const size_t remainder = std::max(g, piece / 2);   // driver free left after pooling: below one bulk piece

    for (int attempt = 0; attempt < 3; ++attempt) {
        size_t free_bytes = 0, total = 0;
        CK(cudaMemGetInfo(&free_bytes, &total));
        if (free_bytes < 128 * mib) {
            printf("SKIP: only %zu MiB driver-free (need >= 128 MiB to stage the pool)\n", free_bytes >> 20);
            return 77;
        }
        if (free_bytes > (size_t) 8 << 30) {
            printf("SKIP: %zu MiB driver-free; manufacturing the shortage would hog the GPU\n", free_bytes >> 20);
            return 77;
        }
        const size_t donor_bytes = (free_bytes - remainder) / g * g;
        printf("attempt %d: driver free %zu MiB, pooling %zu MiB in %zu MiB pieces, victim piece %zu MiB\n",
               attempt, free_bytes >> 20, donor_bytes >> 20, g >> 20, piece >> 20);

        VramBudget budget;
        budget.set_reserve(0);
        bool staged = false, threw = false;
        {
            ElasticBuf donor;
            donor.reserve(donor_bytes, &budget, "vmem-drain-test-donor", false);
            try {
                donor.ensure(donor_bytes);
            } catch (const std::exception & e) {
                // A live serve grabbed memory between measuring and ensuring: re-measure and restage.
                printf("attempt %d: donor ensure threw (%s); restaging\n", attempt, e.what());
                continue;
            }
            budget.begin_pool();
            donor.shrink_to(0);
            if (budget.pooled() != donor_bytes) {
                printf("FAIL: pooled %zu MiB after donor shrink, want %zu MiB\n", budget.pooled() >> 20,
                       donor_bytes >> 20);
                budget.drain_pool();
                return 1;
            }
            size_t free_after = 0;
            CK(cudaMemGetInfo(&free_after, &total));
            if (free_after >= piece) {
                // Someone released memory meanwhile; the first map would succeed without the drain path.
                printf("attempt %d: driver free %zu MiB after pooling is not below the %zu MiB piece; restaging\n",
                       attempt, free_after >> 20, piece >> 20);
                budget.drain_pool();
                continue;
            }
            if (!budget.make_room(piece)) {
                printf("attempt %d: budget will not promise the victim piece (%s); restaging\n", attempt,
                       budget.describe().c_str());
                budget.drain_pool();
                continue;
            }
            staged = true;

            ElasticBuf victim;
            // reclaim_on_oom=true (the default) isolates the drain: the old code took this same retry with
            // reclaim allowed and still threw, and this budget has no reclaim hook set, so no cache give-back
            // can rescue the retry either way -- only releasing the wrong-size pooled pieces can.
            victim.reserve(piece, &budget, "vmem-drain-test-victim", true, piece);
            try {
                victim.ensure(piece);
            } catch (const std::exception & e) {
                printf("FAIL: victim ensure(%zu MiB) threw: %s\n", piece >> 20, e.what());
                threw = true;
            }
            if (!threw) {
                if (victim.mapped() != piece) {
                    printf("FAIL: victim mapped %zu MiB, want %zu MiB\n", victim.mapped() >> 20, piece >> 20);
                    return 1;
                }
                if (budget.pooled() != 0) {
                    printf("FAIL: pool still holds %zu MiB after ensure; the retry did not drain it\n",
                           budget.pooled() >> 20);
                    return 1;
                }
                if (budget.used() != piece) {
                    printf("FAIL: budget used %zu MiB, want %zu MiB\n", budget.used() >> 20, piece >> 20);
                    return 1;
                }
                CK(cudaMemset(victim.ptr(), 0xab, 1));
                uint8_t byte = 0;
                CK(cudaMemcpy(&byte, victim.ptr(), 1, cudaMemcpyDeviceToHost));
                if (byte != 0xab) {
                    printf("FAIL: victim first byte is 0x%02x, want 0xab (not mapped/accessible)\n", byte);
                    return 1;
                }
            }
        }
        budget.drain_pool();
        if (threw) return 1;
        if (staged) {
            printf("PASS: ensure drained the wrong-size pool and mapped %zu MiB\n", piece >> 20);
            return 0;
        }
    }
    printf("FAIL: could not stage the pooled-shortage state in 3 attempts\n");
    return 1;
}
