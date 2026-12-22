#include "core/vmem.h"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
#include <cstdlib>
#include <algorithm>
#include <mutex>
#include <stdexcept>

#include <cuda_runtime.h>

namespace bnk {

namespace {

// BNK_PF_TIMING: time spent in the VMM calls per buffer name, printed and reset by vmem_timing_report()
struct VmemTimes { double room = 0, map = 0, access = 0, clear = 0, unmap = 0; int calls = 0; };
std::vector<std::pair<std::string, VmemTimes>> & vmem_times() {
    static std::vector<std::pair<std::string, VmemTimes>> t;
    return t;
}
VmemTimes & vmem_t(const std::string & name) {
    for (auto & p : vmem_times()) if (p.first == name) return p.second;
    vmem_times().push_back({name, {}});
    return vmem_times().back().second;
}
bool vmem_timing() {
    static const bool on = getenv("BNK_PF_TIMING") != nullptr;
    return on;
}
double vnow() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void cu_check(CUresult r, const char * what) {
    if (r != CUDA_SUCCESS) {
        const char * s = nullptr;
        cuGetErrorString(r, &s);
        throw std::runtime_error(std::string("CUDA VMM ") + what + ": " + (s ? s : "error"));
    }
}

CUmemAllocationProp prop_for_device() {
    CUdevice dev;
    int ord = 0;
    cudaGetDevice(&ord);
    cu_check(cuDeviceGet(&dev, ord), "cuDeviceGet");
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    return p;
}

std::mutex & vmem_peer_mu() {
    static std::mutex mu;
    return mu;
}
std::vector<std::pair<int, int>> & vmem_peer_pairs() {
    static std::vector<std::pair<int, int>> pairs;
    return pairs;
}
std::vector<int> vmem_peers_for(int ord) {
    std::lock_guard<std::mutex> lk(vmem_peer_mu());
    std::vector<int> out;
    for (const auto & p : vmem_peer_pairs())
        if (p.first == ord) out.push_back(p.second);
    return out;
}

}  // namespace

void vmem_register_peer(int dev, int peer) {
    if (dev == peer || dev < 0 || peer < 0) return;
    std::lock_guard<std::mutex> lk(vmem_peer_mu());
    auto & pairs = vmem_peer_pairs();
    const std::pair<int, int> kv{dev, peer};
    if (std::find(pairs.begin(), pairs.end(), kv) == pairs.end()) pairs.push_back(kv);
}

size_t vmem_granularity() {
    static size_t g = 0;
    if (!g) {
        CUmemAllocationProp p = prop_for_device();
        cu_check(cuMemGetAllocationGranularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED), "granularity");
    }
    return g;
}

std::string vmem_timing_report() {
    std::string r;
    char b[200];
    for (auto & p : vmem_times()) {
        const VmemTimes & t = p.second;
        if (!t.calls) continue;
        snprintf(b, sizeof b, "%s%s x%d: room %.0f map %.0f access %.0f clear %.0f unmap %.0f", r.empty() ? "" : "; ", p.first.c_str(),
                 t.calls, t.room, t.map, t.access, t.clear, t.unmap);
        r += b;
        p.second = VmemTimes{};
    }
    return r;
}

size_t vmem_bulk_piece() {
    static const size_t b = [] {
        const char * e = getenv("BNK_VMEM_PIECE_MIB");
        const size_t mib = e ? (size_t) atoi(e) : 16;
        return vmem_round(std::max<size_t>(mib, 1) << 20);
    }();
    return b;
}

void VramBudget::sync() {
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    last_driver_free_ = f;
    // below the reserve, the limit drops under what is used: the deficit is owed back by the cache
    const size_t limit = used_ + pooled_ + f > reserve_ ? used_ + pooled_ + f - reserve_ : 0;
    static const bool log = getenv("BNK_VRAM_LOG") != nullptr;
    if (log && limit != limit_)
        fprintf(stderr, "bnk: VRAM budget sync: limit %+lld MiB (used %zu MiB, driver free %zu MiB)\n",
                ((long long) limit - (long long) limit_) / 1048576, used_ >> 20, f >> 20);
    limit_ = limit;
}

void VramBudget::pool_put(CUmemGenericAllocationHandle h, size_t size) {
    static const bool on = !getenv("BNK_VMEM_POOL") || atoi(getenv("BNK_VMEM_POOL")) != 0;
    if (!on || !pool_open_) {
        cuMemRelease(h);
        return;
    }
    pool_.push_back({size, h});
    pooled_ += size;
}

bool VramBudget::pool_take(size_t size, CUmemGenericAllocationHandle * h) {
    for (size_t i = pool_.size(); i-- > 0;)
        if (pool_[i].first == size) {
            *h = pool_[i].second;
            pool_.erase(pool_.begin() + i);
            pooled_ -= size;
            return true;
        }
    return false;
}

void VramBudget::drain_pool() {
    for (auto & p : pool_) cuMemRelease(p.second);
    pool_.clear();
    pooled_ = 0;
    pool_open_ = false;
}

bool VramBudget::make_room(size_t bytes) {
    sync();
    // short by: what `bytes` needs beyond the limit, plus any amount the budget is already over it (memory taken
    // outside the budget since the last sync comes back out of the cache, restoring the reserve)
    auto short_by = [&] { return used_ + bytes > limit_ ? used_ + bytes - limit_ : (size_t) 0; };
    last_reclaimed_ = 0;
    if (!short_by()) return true;
    // a few rounds: the cache frees whole granules per layer, and the driver's count can move meanwhile
    for (int round = 0; round < 4 && short_by() && reclaim && !reclaiming_; ++round) {
        reclaiming_ = true;
        size_t got = 0;
        try {
            got = reclaim(short_by());
        } catch (...) {
            reclaiming_ = false;
            throw;
        }
        reclaiming_ = false;
        last_reclaimed_ += got;
        sync();
        if (!got) break;
    }
    return !short_by();
}

std::string VramBudget::describe() const {
    char b[200];
    snprintf(b, sizeof b, "budget used %zu / limit %zu MiB, driver free %zu MiB, reserve %zu MiB, cache gave %zu MiB%s",
             used_ >> 20, limit_ >> 20, last_driver_free_ >> 20, reserve_ >> 20, last_reclaimed_ >> 20,
             reclaiming_ ? ", inside a reclaim" : "");
    return b;
}

ElasticBuf::~ElasticBuf() {
    shrink_to(0);
    if (va_) cuMemAddressFree(va_, reserved_);
}

void ElasticBuf::reserve(size_t max_bytes, VramBudget * budget, const char * name, bool reclaim_on_oom, size_t piece_bytes) {
    budget_ = budget;
    piece_ = piece_bytes ? vmem_round(piece_bytes) : vmem_granularity();
    name_ = name;
    reclaim_on_oom_ = reclaim_on_oom;
    reserved_ = vmem_round(max_bytes ? max_bytes : 1);
    cu_check(cuMemAddressReserve(&va_, reserved_, 0, 0, 0), "reserve");
    if (getenv("BNK_VMEM_LOG"))   // to place a faulting address (an Xid 31 in the kernel log) in a buffer
        fprintf(stderr, "bnk: reserved %s at 0x%llx-0x%llx\n", name, (unsigned long long) va_,
                (unsigned long long) (va_ + reserved_));
}

void ElasticBuf::ensure(size_t bytes) {
    bytes = vmem_round(bytes);
    if (bytes <= mapped_) return;
    if (bytes > reserved_) throw std::runtime_error(name_ + ": " + std::to_string(bytes) + " bytes exceed the reservation");
    const size_t need = bytes - mapped_;
    const bool tm = vmem_timing();
    const double e0 = tm ? vnow() : 0;
    if (budget_ && !budget_->make_room(need))
        throw std::runtime_error(name_ + ": not enough VRAM for " + std::to_string(need >> 20) + " MiB more (" +
                                 budget_->describe() + ")");
    const double e1 = tm ? vnow() : 0;
    if (!map_pieces(mapped_, bytes)) {
        // The budget agreed but the driver is out of memory. Pooled pieces count as room in sync(), yet
        // map_pieces reuses only exact sizes, so the bytes the budget promised may sit in the pool in pieces
        // this mapping cannot use. Release the pool so the driver's free count is real, then (for buffers
        // that may reclaim) take the shortfall from the cache and try once more.
        bool ok = false;
        if (budget_ && !budget_->reclaiming_) {
            budget_->drain_pool();
            ok = budget_->make_room(need) && map_pieces(mapped_, bytes);
            if (!ok && reclaim_on_oom_) ok = budget_->make_room(need) && map_pieces(mapped_, bytes);
        }
        if (!ok)
            throw std::runtime_error(name_ + ": out of VRAM mapping " + std::to_string(need >> 20) + " MiB" +
                                     (budget_ ? " (" + budget_->describe() + ")" : ""));
    }
    int ord = 0;
    cudaGetDevice(&ord);
    CUmemAccessDesc acc[16] = {};
    int n_acc = 0;
    acc[n_acc].location = prop_for_device().location;
    acc[n_acc].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    ++n_acc;
    for (int peer : vmem_peers_for(ord)) {
        if (n_acc < 16) {
            CUdevice pdev;
            if (cuDeviceGet(&pdev, peer) == CUDA_SUCCESS) {
                acc[n_acc].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                acc[n_acc].location.id = pdev;
                acc[n_acc].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                ++n_acc;
            }
        }
    }
    const double e2 = tm ? vnow() : 0;
    cu_check(cuMemSetAccess(va_ + mapped_, need, acc, (size_t) n_acc), "access");
    const double e3 = tm ? vnow() : 0;
    cu_check(cuMemsetD8(va_ + mapped_, 0, need), "clear");
    // cuMemsetD8 runs on the legacy default stream, which does not synchronize with cudaStreamNonBlocking streams
    // (such as VisionEncoder's st_/copy_ or engine streams). Wait for the clear to finish before handing out the VA.
    cu_check(cuStreamSynchronize(nullptr), "clear sync");
    if (tm) {
        VmemTimes & t = vmem_t(name_);
        t.room += e1 - e0; t.map += e2 - e1; t.access += e3 - e2; t.clear += vnow() - e3; ++t.calls;
    }
    mapped_ = bytes;
    if (budget_) budget_->charge(need);
}

// one physical allocation per piece (a granule unless reserve() set bigger ones; the last piece of a call is cut to
// fit), so a shrink lands on a piece boundary and keeps what is below it.
// Out of memory: unmaps what this call mapped and returns false (any other failure throws).
bool ElasticBuf::map_pieces(size_t from, size_t to) {
    const size_t g = piece_ ? piece_ : vmem_granularity();
    CUmemAllocationProp p = prop_for_device();
    const size_t n0 = pieces_.size();
    auto unwind = [&] {
        while (pieces_.size() > n0) {
            const Piece pc = pieces_.back();
            pieces_.pop_back();
            cuMemUnmap(va_ + pc.off, pc.size);
            cuMemRelease(pc.h);
        }
    };
    for (size_t off = from; off < to;) {
        const size_t sz = std::min(g, to - off);   // to - off is a multiple of the granularity
        Piece pc{off, sz, 0};
        const CUresult r = budget_ && budget_->pool_take(sz, &pc.h) ? CUDA_SUCCESS : cuMemCreate(&pc.h, sz, &p, 0);
        if (r == CUDA_ERROR_OUT_OF_MEMORY) {
            unwind();
            return false;
        }
        if (r != CUDA_SUCCESS) unwind();
        cu_check(r, "create");
        const CUresult m = cuMemMap(va_ + off, sz, 0, pc.h, 0);
        if (m != CUDA_SUCCESS) {
            cuMemRelease(pc.h);
            unwind();
            cu_check(m, "map");
        }
        pieces_.push_back(pc);
        off += sz;
    }
    return true;
}

size_t ElasticBuf::mapped_after_shrink(size_t bytes) const {
    bytes = vmem_round(bytes);
    if (bytes >= mapped_) return mapped_;
    for (size_t i = pieces_.size(); i-- > 0;)
        if (pieces_[i].off < bytes) return pieces_[i].off + pieces_[i].size;
    return 0;
}

void ElasticBuf::shrink_to(size_t bytes) {
    bytes = vmem_round(bytes);
    if (bytes >= mapped_) return;
    const double u0 = vmem_timing() ? vnow() : 0;
    cuCtxSynchronize();  // the GPU may still be reading these pages
    while (!pieces_.empty() && pieces_.back().off >= bytes) {
        const Piece pc = pieces_.back();
        pieces_.pop_back();
        cuMemUnmap(va_ + pc.off, pc.size);
        if (budget_) {
            budget_->refund(pc.size);
            budget_->pool_put(pc.h, pc.size);
        } else {
            cuMemRelease(pc.h);
        }
    }
    mapped_ = pieces_.empty() ? 0 : pieces_.back().off + pieces_.back().size;   // >= bytes with bigger pieces
    if (vmem_timing()) vmem_t(name_).unmap += vnow() - u0;
}

}  // namespace bnk
