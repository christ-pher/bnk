#pragma once
#include "chonk/chonk_cache.h"
#include <cuda_fp16.h>

namespace bnk {
template<int D>
__device__ __forceinline__ int cache_offset(int p) {
    constexpr int prefix = D == 256 ? kChonkDensePrefix : 0;
    return prefix * D + (p - prefix) * (D / 32 * 17);
}

// Each warp writes one independent block of 32 values.
template<int D>
__device__ __forceinline__ void cache_put(half * base, int p, int d, float x, bool q8) {
    if (!q8 || (D == 256 && p < kChonkDensePrefix)) {
        base[(size_t)p * D + d] = __float2half_rn(x);
        return;
    }
    float m = fabsf(x);
#pragma unroll
    for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
    half * row = base + cache_offset<D>(p);
    // At 65504 the nearest half scale is 516, whose product with 127 overflows.
    if (!(d & 31)) row[D/2 + d/32] = __float2half_rn(fminf(515.5f, m * (1.f/127.f)));
    reinterpret_cast<signed char *>(row)[d] = m > 0.f ? __float2int_rn((x / m) * 127.f) : 0;
}

// XOR changes signed bytes to offset binary. Inserting them into the
// mantissa of 1024.0h gives 1152 + x, exactly representable in half.
__device__ __forceinline__ uint2 cache_unpack(unsigned v, half2 scale) {
    v ^= 0x80808080u;
    const half2 bias = __float2half2_rn(1152.f);
    union Pair { unsigned u; half2 h; __device__ Pair() {} };
    Pair a, b;
    a.u = __byte_perm(v, 0x64646464u, 0x4140);
    b.u = __byte_perm(v, 0x64646464u, 0x4342);
    a.h = __hmul2(__hsub2(a.h, bias), scale);
    b.h = __hmul2(__hsub2(b.h, bias), scale);
    return make_uint2(a.u, b.u);
}

template<int D>
__device__ __forceinline__ uint4 cache_get8(const half * base, int p, int d, bool q8) {
    if (!q8 || (D == 256 && p < kChonkDensePrefix))
        return __ldg((const uint4 *)(base + (size_t)p * D + d));
    const half * row = base + cache_offset<D>(p);
    const uint2 bytes = __ldg((const uint2 *)(row + d/2));
    const half2 scale = __half2half2(__ldg(row + D/2 + d/32));
    const uint2 lo = cache_unpack(bytes.x, scale), hi = cache_unpack(bytes.y, scale);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}
}  // namespace bnk
