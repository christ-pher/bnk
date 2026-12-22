// Standalone bnkv device primitives:
//   - Warp-level orthonormal Randomized Walsh-Hadamard Transform (RHT) for D = 128 and D = 256
//   - Optimal 16-level Gaussian Lloyd-Max 4-bit quantization with folded unbiased linear scale
//   - Zero-stall warp-shuffle register LUT and sm_70 mma.m8n8k4 helpers
#pragma once

#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>

namespace bnkv {

__device__ __constant__ static const float kLm4Levels[16] = {
    -2.732578f, -2.069015f, -1.618049f, -1.256157f, -0.942337f, -0.656756f, -0.388049f, -0.128397f,
     0.128397f,  0.388049f,  0.656756f,  0.942337f,  1.256157f,  1.618049f,  2.069015f,  2.732578f,
};

__device__ __constant__ static const float kLm4Bounds[15] = {
    -2.4007965f, -1.8435320f, -1.4371030f, -1.0992470f, -0.7995465f, -0.5224025f, -0.2582230f,
     0.0000000f,
     0.2582230f,  0.5224025f,  0.7995465f,  1.0992470f,  1.4371030f,  1.8435320f,  2.4007965f,
};

__device__ __forceinline__ float rht_sign(int d) {
    uint32_t x = (uint32_t) d * 0x9e3779b9u ^ 0x517cc1b7u;
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    return (x & 1u) ? -1.f : 1.f;
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

template <int E>
__device__ __forceinline__ void wht_warp(float (&v)[E]) {
#pragma unroll
    for (int i = 0; i < E; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
    if constexpr (E >= 4) {
#pragma unroll
        for (int i = 0; i < E; i += 4) {
            const float a0 = v[i], a1 = v[i + 1], a2 = v[i + 2], a3 = v[i + 3];
            v[i] = a0 + a2;
            v[i + 1] = a1 + a3;
            v[i + 2] = a0 - a2;
            v[i + 3] = a1 - a3;
        }
    }
    if constexpr (E == 8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = v[i], b = v[i + 4];
            v[i] = a + b;
            v[i + 4] = a - b;
        }
    }
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            const float p = __shfl_xor_sync(0xffffffff, v[i], off);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
    constexpr float kInvSqrtD = (E == 4) ? 0.08838834764831845f : 0.0625f;
#pragma unroll
    for (int i = 0; i < E; ++i) v[i] *= kInvSqrtD;
}

template <int E>
__device__ __forceinline__ void rht_fwd(float (&v)[E]) {
    const int base = (threadIdx.x & 31) * E;
#pragma unroll
    for (int i = 0; i < E; ++i) v[i] *= rht_sign(base + i);
    wht_warp<E>(v);
}

template <int E>
__device__ __forceinline__ void rht_inv(float (&v)[E]) {
    wht_warp<E>(v);
    const int base = (threadIdx.x & 31) * E;
#pragma unroll
    for (int i = 0; i < E; ++i) v[i] *= rht_sign(base + i);
}

__device__ __forceinline__ uint32_t lm4_encode(float xn) {
    uint32_t idx = (xn >= 0.f) ? 8u : 0u;
    idx += (xn >= kLm4Bounds[idx + 3]) ? 4u : 0u;
    idx += (xn >= kLm4Bounds[idx + 1]) ? 2u : 0u;
    idx += (xn >= kLm4Bounds[idx]) ? 1u : 0u;
    return idx;
}

template <int E>
__device__ __forceinline__ void quant_pack_warp(const float (&xr)[E], uint8_t * dst_q4, half * dst_sc) {
    constexpr int D = 32 * E;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) ss += xr[i] * xr[i];
    ss = wsum(ss);
    const float inv_rms = rsqrtf(ss / (float) D + 1e-12f);

    uint32_t q[E];
    float dot_xc = 0.f, dot_cc = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        q[i] = lm4_encode(xr[i] * inv_rms);
        const float c = kLm4Levels[q[i]];
        dot_xc += xr[i] * c;
        dot_cc += c * c;
    }
    dot_xc = wsum(dot_xc);
    dot_cc = wsum(dot_cc);
    const float sc = (dot_cc > 1e-12f) ? fminf(fmaxf(dot_xc / dot_cc, 0.f), 65504.f) : 0.f;

    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        ((uint16_t *) dst_q4)[lane] = (uint16_t) (q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
    } else {
        ((uint32_t *) dst_q4)[lane] = q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12) |
                                      (q[4] << 16) | (q[5] << 20) | (q[6] << 24) | (q[7] << 28);
    }
    if (lane == 0) *dst_sc = __float2half_rn(sc);
}

__device__ __forceinline__ float lm4_init_lane() {
    const int lane = threadIdx.x & 31;
    return (lane < 16) ? kLm4Levels[lane] : 0.f;
}

__device__ __forceinline__ float lm4_lut(float my_lvl, uint32_t idx) {
    return __shfl_sync(0xffffffff, my_lvl, (int) idx);
}

template <int E>
__device__ __forceinline__ float dot_q4_lane(const uint8_t * row_q4, const float (&qv)[E], float my_lvl) {
    const int lane = threadIdx.x & 31;
    float s = 0.f;
    if constexpr (E == 4) {
        const uint32_t p = ((const uint16_t *) row_q4)[lane];
        s += qv[0] * lm4_lut(my_lvl, p & 0xfu);
        s += qv[1] * lm4_lut(my_lvl, (p >> 4) & 0xfu);
        s += qv[2] * lm4_lut(my_lvl, (p >> 8) & 0xfu);
        s += qv[3] * lm4_lut(my_lvl, (p >> 12) & 0xfu);
    } else {
        const uint32_t p = ((const uint32_t *) row_q4)[lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) s += qv[i] * lm4_lut(my_lvl, (p >> (4 * i)) & 0xfu);
    }
    return s;
}

template <int E>
__device__ __forceinline__ void acc_q4_lane(const uint8_t * row_q4, float w, float (&acc)[E], float my_lvl) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint32_t p = ((const uint16_t *) row_q4)[lane];
        acc[0] += w * lm4_lut(my_lvl, p & 0xfu);
        acc[1] += w * lm4_lut(my_lvl, (p >> 4) & 0xfu);
        acc[2] += w * lm4_lut(my_lvl, (p >> 8) & 0xfu);
        acc[3] += w * lm4_lut(my_lvl, (p >> 12) & 0xfu);
    } else {
        const uint32_t p = ((const uint32_t *) row_q4)[lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += w * lm4_lut(my_lvl, (p >> (4 * i)) & 0xfu);
    }
}

__device__ __forceinline__ uint32_t h2u(half2 h) { return *(const uint32_t *) &h; }
__device__ __forceinline__ float sat_h(float v) { return fminf(fmaxf(v, -65504.f), 65504.f); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
__device__ __forceinline__ void mma884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma884_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void mma884(float (&)[8], uint32_t, uint32_t, uint32_t, uint32_t) {}
__device__ __forceinline__ void mma884_rr(float (&)[8], uint32_t, uint32_t, uint32_t, uint32_t) {}
#endif

}  // namespace bnkv
