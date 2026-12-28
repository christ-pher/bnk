// Elastic VRAM: buffers with a fixed virtual address range whose physical backing grows and shrinks (CUDA virtual
// memory management), all drawing on one budget.
//
// The expert cache holds whatever the budget has left. A buffer that needs more (the KV cache as a conversation
// grows, the prompt path's buffers for a long prompt) asks the budget, which takes the bytes back from the cache
// through its reclaim hook; bytes given back are offered to the cache again. Addresses never move, so captured
// CUDA graphs and device-side pointers stay valid; only the mapped extent changes.
#pragma once

#include <cuda.h>

#include <functional>
#include <string>
#include <vector>

namespace bnk {

// Allocation granularity of physical VRAM (2 MiB on Volta).
size_t vmem_granularity();
// the piece size for buffers that borrow gigabytes at a time (BNK_VMEM_PIECE_MIB, default 16, the expert cache's
// piece too, so the two trade physical pieces through the budget's pool; 2 = one granule)
size_t vmem_bulk_piece();
// BNK_PF_TIMING: the VMM time per buffer name since the last report ("" when off)
std::string vmem_timing_report();
// Register a P2P peer device so ElasticBuf::ensure() grants CU_MEM_ACCESS_FLAGS_PROT_READWRITE to peer GPUs too
// (cudaDeviceEnablePeerAccess alone does NOT grant peer access to CUDA VMM allocations!).
void vmem_register_peer(int dev, int peer);
inline size_t vmem_round(size_t b) {
    const size_t g = vmem_granularity();
    return (b + g - 1) / g * g;
}

class VramBudget {
public:
    // limit: bytes of physical VRAM the elastic buffers and the cache may hold together
    void set_limit(size_t limit) { limit_ = limit; }
    // bytes to keep physically free beyond the budget (cuBLAS and graph workspaces, swap staging, ...)
    void set_reserve(size_t reserve) { reserve_ = reserve; }
    // re-derives the limit from what the GPU really has free: allocations made outside the budget (lazily created
    // graphs and workspaces) would otherwise let it promise memory that cuMemCreate then cannot deliver
    void sync();
    size_t limit() const { return limit_; }
    size_t used() const { return used_; }
    size_t reserve() const { return reserve_; }
    size_t free() const { return limit_ > used_ ? limit_ - used_ : 0; }
    // the cache's hook: give back at least `bytes` (returns how many it freed)
    std::function<size_t(size_t)> reclaim;
    // makes `bytes` available (reclaiming from the cache when needed); false when even that is not enough
    bool make_room(size_t bytes);
    // the state behind the last make_room (for error messages)
    std::string describe() const;
    void charge(size_t bytes) { used_ += bytes; }
    void refund(size_t bytes) { used_ -= bytes < used_ ? bytes : used_; }
    // Physical pieces unmapped while a borrow or a give-back is under way stay allocated here, and the next buffer to
    // grow maps them again: cuMemCreate on memory another buffer just released costs ~18 ms a GiB on these V100s
    // (the driver clears it), a remap nothing. The pool is the budget's own memory (it counts as free in the limit)
    // and is released by drain_pool() at the end of each borrow and give-back, so nothing outside the budget ever
    // waits on it. BNK_VMEM_POOL=0: release pieces at once.
    void begin_pool() { pool_open_ = true; }   // pieces unmapped from now on are kept for reuse
    void pool_put(CUmemGenericAllocationHandle h, size_t size);
    bool pool_take(size_t size, CUmemGenericAllocationHandle * h);
    void drain_pool();   // releases what is kept and closes the window
    size_t pooled() const { return pooled_; }

private:
    size_t limit_ = 0, used_ = 0, reserve_ = 0, last_reclaimed_ = 0, last_driver_free_ = 0, pooled_ = 0;
    bool reclaiming_ = false, pool_open_ = false;
    std::vector<std::pair<size_t, CUmemGenericAllocationHandle>> pool_;
    friend class ElasticBuf;
};

class ElasticBuf {
public:
    ~ElasticBuf();
    // reserves `max_bytes` of address space (nothing mapped yet); reclaim_on_oom: when the driver is out of memory
    // although the budget agreed, re-sync the budget and reclaim from the cache once more (not for the cache itself)
    // piece_bytes: the physical allocation size (0: the granularity). Each cuMemCreate / cuMemMap / cuMemSetAccess /
    // cuMemUnmap / cuMemRelease costs per piece (~0.2 ms a 2 MiB piece on these V100s, all five together), so buffers
    // that grow and shrink by gigabytes at a time (the prompt path's) use bigger pieces. A shrink then keeps the
    // piece it lands in: mapped() may stay above the size asked for.
    void reserve(size_t max_bytes, VramBudget * budget, const char * name, bool reclaim_on_oom = true, size_t piece_bytes = 0);
    // maps [0, bytes) (rounded up to the granularity); throws when the budget cannot cover it
    void ensure(size_t bytes);
    // unmaps everything past `bytes` (rounded up)
    void shrink_to(size_t bytes);
    void * ptr() const { return (void *) va_; }
    size_t mapped() const { return mapped_; }
    // what mapped() would be after shrink_to(bytes): the end of the last piece that starts below it
    size_t mapped_after_shrink(size_t bytes) const;
    size_t reserved() const { return reserved_; }
    template <typename T> T * as() const { return (T *) va_; }

private:
    CUdeviceptr va_ = 0;
    size_t reserved_ = 0, mapped_ = 0;
    VramBudget * budget_ = nullptr;
    std::string name_;
    bool reclaim_on_oom_ = true;
    size_t piece_ = 0;
    bool map_pieces(size_t from, size_t to);
    struct Piece { size_t off, size; CUmemGenericAllocationHandle h; };
    std::vector<Piece> pieces_;
};

}  // namespace bnk
