#include "core/pinned.h"

#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

namespace bnk {

namespace {

// MemAvailable in bytes (0 when unreadable)
size_t mem_available() {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
    fclose(f);
    return kb * 1024;
}

}  // namespace

void * pin_host(size_t bytes) {
    if (bytes == 0) return nullptr;
    // never let pinning push the host into the OOM killer: leave 2 GiB besides
    const size_t avail = mem_available();
    if (avail && bytes + (2ull << 30) > avail) return nullptr;
    void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    madvise(p, bytes, MADV_HUGEPAGE);
    // fault the pages in from several threads (registering faults them in on one)
    const size_t step = 2ull << 20;
    const int threads = (int) std::min<size_t>(8, (bytes + (64ull << 20) - 1) / (64ull << 20));
    if (threads > 1) {
        std::vector<std::thread> th;
        for (int t = 0; t < threads; ++t)
            th.emplace_back([=] {
                for (size_t o = (size_t) t * step; o < bytes; o += (size_t) threads * step)
                    for (size_t q = o; q < std::min(bytes, o + step); q += 4096) ((volatile char *) p)[q] = 0;
            });
        for (auto & t : th) t.join();
    }
    if (cudaHostRegister(p, bytes, cudaHostRegisterPortable) != cudaSuccess) {
        cudaGetLastError();
        munmap(p, bytes);
        return nullptr;
    }
    return p;
}

void unpin_host(void * p, size_t bytes) {
    if (!p) return;
    cudaHostUnregister(p);
    munmap(p, bytes);
}

// ---- LoadScratch: a few page-locked buffers, freed by a reaper after LOAD_IDLE_S without use
namespace {
constexpr int LOAD_SLOTS = 4;
constexpr double LOAD_IDLE_S = 3.0;
struct Slot { unsigned char * p = nullptr; size_t cap = 0; bool busy = false; };
std::mutex load_mu;
Slot load_slots[LOAD_SLOTS];
std::chrono::steady_clock::time_point load_last;
bool load_reaper = false;

void load_reap() {   // runs while the pool holds memory
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        std::lock_guard<std::mutex> lk(load_mu);
        bool busy = false, held = false;
        for (auto & s : load_slots) { busy |= s.busy; held |= s.p != nullptr; }
        if (!held) { load_reaper = false; return; }
        if (busy || std::chrono::duration<double>(std::chrono::steady_clock::now() - load_last).count() < LOAD_IDLE_S) continue;
        for (auto & s : load_slots)
            if (s.p) { unpin_host(s.p, s.cap); s = Slot{}; }
        load_reaper = false;
        return;
    }
}
}  // namespace

LoadScratch::LoadScratch(size_t bytes) : n_(bytes) {
    if (!bytes) return;
    {
        std::lock_guard<std::mutex> lk(load_mu);
        int pick = -1;
        for (int i = 0; i < LOAD_SLOTS && pick < 0; ++i)   // a free slot large enough
            if (!load_slots[i].busy && load_slots[i].p && load_slots[i].cap >= bytes) pick = i;
        for (int i = 0; i < LOAD_SLOTS && pick < 0; ++i)   // else a free one to (re)size
            if (!load_slots[i].busy) pick = i;
        if (pick >= 0) {
            Slot & s = load_slots[pick];
            if (s.cap < bytes) {
                if (s.p) unpin_host(s.p, s.cap);
                s = Slot{};
                const size_t cap = (bytes + (64ull << 20) - 1) & ~((64ull << 20) - 1);
                if (void * q = pin_host(cap)) { s.p = (unsigned char *) q; s.cap = cap; }
            }
            if (s.p) {
                s.busy = true;
                slot_ = pick;
                p_ = s.p;
                if (!load_reaper) {
                    load_reaper = true;
                    std::thread(load_reap).detach();
                }
            }
        }
    }
    if (!p_) {
        p_ = (unsigned char *) malloc(bytes);   // uninitialised: every byte is written before it is read
        if (!p_) throw std::bad_alloc();
    }
}

LoadScratch::~LoadScratch() {
    if (slot_ < 0) {
        free(p_);
        return;
    }
    std::lock_guard<std::mutex> lk(load_mu);
    load_slots[slot_].busy = false;
    load_last = std::chrono::steady_clock::now();
}

}  // namespace bnk
