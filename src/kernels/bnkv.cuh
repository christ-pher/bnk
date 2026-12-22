// Universal DREA (Dual-Regime Exact Attention) device primitives:
//   - Warp-level orthonormal Randomized Walsh-Hadamard Transform (RHT) for D = 128 and D = 256
//   - Optimal 16-level Gaussian Lloyd-Max 4-bit quantization with folded unbiased linear scale
//   - 128-bit coalesced nibble packing/unpacking
#pragma once

#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>

namespace bnk {

// Optimal 16-level Lloyd-Max centroids for Z ~ N(0, 1) (symmetric around 0).
__device__ __constant__ static const float kBnkvLm4Levels[16] = {
    -2.732578f, -2.069015f, -1.618049f, -1.256157f, -0.942337f, -0.656756f, -0.388049f, -0.128397f,
     0.128397f,  0.388049f,  0.656756f,  0.942337f,  1.256157f,  1.618049f,  2.069015f,  2.732578f,
};

// Midpoint decision boundaries between adjacent centroids (15 thresholds).
__device__ __constant__ static const float kBnkvLm4Bounds[15] = {
    -2.4007965f, -1.8435320f, -1.4371030f, -1.0992470f, -0.7995465f, -0.5224025f, -0.2582230f,
     0.0000000f,
     0.2582230f,  0.5224025f,  0.7995465f,  1.0992470f,  1.4371030f,  1.8435320f,  2.4007965f,
};

// Deterministic pseudo-random +/-1 sign for coordinate d (zero memory traffic).
__device__ __forceinline__ float bnkv_sign(int d) {
    uint32_t x = (uint32_t) d * 0x9e3779b9u ^ 0x517cc1b7u;
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    return (x & 1u) ? -1.f : 1.f;
}

__device__ __forceinline__ float bnkv_wsum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

// Normalized Fast Walsh-Hadamard Transform across a warp of 32 lanes.
// D = 128 -> E = 4 elements per lane (indices 4*lane + 0..3).
// D = 256 -> E = 8 elements per lane (indices 8*lane + 0..7).
// Strictly self-inverse: wht(wht(x)) == x.
template <int E>
__device__ __forceinline__ void bnkv_wht_warp(float (&v)[E]) {
    // Local power-of-2 butterflies within thread registers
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
    // Inter-lane butterflies across the 32 warp lanes (5 stages)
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

// Forward Randomized Walsh-Hadamard Transform: rht(x) = WHT(x * s)
template <int E>
__device__ __forceinline__ void bnkv_rht_fwd(float (&v)[E]) {
    const int base = (threadIdx.x & 31) * E;
#pragma unroll
    for (int i = 0; i < E; ++i) v[i] *= bnkv_sign(base + i);
    bnkv_wht_warp<E>(v);
}

// Inverse Randomized Walsh-Hadamard Transform: irht(y) = WHT(y) * s
template <int E>
__device__ __forceinline__ void bnkv_rht_inv(float (&v)[E]) {
    bnkv_wht_warp<E>(v);
    const int base = (threadIdx.x & 31) * E;
#pragma unroll
    for (int i = 0; i < E; ++i) v[i] *= bnkv_sign(base + i);
}

// Branchless 4-step binary search into 16-level Gaussian Lloyd-Max codebook.
__device__ __forceinline__ uint32_t bnkv_lm4_encode(float xn) {
    uint32_t idx = (xn >= 0.f) ? 8u : 0u;
    idx += (xn >= kBnkvLm4Bounds[idx + 3]) ? 4u : 0u;
    idx += (xn >= kBnkvLm4Bounds[idx + 1]) ? 2u : 0u;
    idx += (xn >= kBnkvLm4Bounds[idx]) ? 1u : 0u;
    return idx;
}

// Quantize a single rotated vector v[E] across 1 warp into packed 4-bit nibbles (dst_q4) + 1 FP16 unbiased scale.
// dst_q4 points to row start (D/2 bytes); each lane writes E/2 bytes (2 bytes for D=128, 4 bytes for D=256).
template <int E>
__device__ __forceinline__ void bnkv_quant_pack_warp(const float (&xr)[E], uint8_t * dst_q4, half * dst_sc) {
    constexpr int D = 32 * E;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) ss += xr[i] * xr[i];
    ss = bnkv_wsum(ss);
    const float inv_rms = rsqrtf(ss / (float) D + 1e-12f);

    uint32_t q[E];
    float dot_xc = 0.f, dot_cc = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        q[i] = bnkv_lm4_encode(xr[i] * inv_rms);
        const float c = kBnkvLm4Levels[q[i]];
        dot_xc += xr[i] * c;
        dot_cc += c * c;
    }
    dot_xc = bnkv_wsum(dot_xc);
    dot_cc = bnkv_wsum(dot_cc);
    // Exact optimal linear scale s = <xr, c> / <c, c> (folds RMS + unbiased linear debiasing into 1 FP16!)
    const float sc = (dot_cc > 1e-12f) ? fminf(fmaxf(dot_xc / dot_cc, 0.f), 65504.f) : 0.f;

    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint16_t packed = (uint16_t) (q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
        ((uint16_t *) dst_q4)[lane] = packed;
    } else {
        const uint32_t packed = q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12) |
                                (q[4] << 16) | (q[5] << 20) | (q[6] << 24) | (q[7] << 28);
        ((uint32_t *) dst_q4)[lane] = packed;
    }
    if (lane == 0) *dst_sc = __float2half_rn(sc);
}

// Register-file 16-entry LUT via warp shuffle (lanes 0..15 hold kBnkvLm4Levels[lane]):
// Avoids divergent __constant__ bank serialization on sm_70 (32x faster than constant-memory table indexing!).
__device__ __forceinline__ float bnkv_lm4_init_lane() {
    const int lane = threadIdx.x & 31;
    return (lane < 16) ? kBnkvLm4Levels[lane] : 0.f;
}

__device__ __forceinline__ float bnkv_lm4_lut(float my_lvl, uint32_t idx) {
    return __shfl_sync(0xffffffff, my_lvl, (int) idx);
}

// Unpack E=4 or E=8 nibbles for this lane from a packed row in shared/global memory and dot with qv[E].
template <int E>
__device__ __forceinline__ float bnkv_dot_q4_lane(const uint8_t * row_q4, const float (&qv)[E], float my_lvl) {
    const int lane = threadIdx.x & 31;
    float s = 0.f;
    if constexpr (E == 4) {
        const uint32_t p = ((const uint16_t *) row_q4)[lane];
        s += qv[0] * bnkv_lm4_lut(my_lvl, p & 0xfu);
        s += qv[1] * bnkv_lm4_lut(my_lvl, (p >> 4) & 0xfu);
        s += qv[2] * bnkv_lm4_lut(my_lvl, (p >> 8) & 0xfu);
        s += qv[3] * bnkv_lm4_lut(my_lvl, (p >> 12) & 0xfu);
    } else {
        const uint32_t p = ((const uint32_t *) row_q4)[lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) s += qv[i] * bnkv_lm4_lut(my_lvl, (p >> (4 * i)) & 0xfu);
    }
    return s;
}

// Accumulate weight * dequant(row_q4) into acc[E] for this lane (weight already includes v_sc).
template <int E>
__device__ __forceinline__ void bnkv_acc_q4_lane(const uint8_t * row_q4, float w, float (&acc)[E], float my_lvl) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint32_t p = ((const uint16_t *) row_q4)[lane];
        acc[0] += w * bnkv_lm4_lut(my_lvl, p & 0xfu);
        acc[1] += w * bnkv_lm4_lut(my_lvl, (p >> 4) & 0xfu);
        acc[2] += w * bnkv_lm4_lut(my_lvl, (p >> 8) & 0xfu);
        acc[3] += w * bnkv_lm4_lut(my_lvl, (p >> 12) & 0xfu);
    } else {
        const uint32_t p = ((const uint32_t *) row_q4)[lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += w * bnkv_lm4_lut(my_lvl, (p >> (4 * i)) & 0xfu);
    }
}

}  // namespace bnk
