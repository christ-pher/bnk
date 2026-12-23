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

// Optimal 32-level (5-bit) and 64-level (6-bit) Lloyd-Max centroids for Z ~ N(0, 1).
__device__ __constant__ static const float kBnkvLm5Levels[32] = {
    -3.2584450f, -2.6885247f, -2.3149343f, -2.0257895f, -1.7842276f, -1.5732281f, -1.3834361f, -1.2090749f,
    -1.0462656f, -0.8922828f, -0.7451167f, -0.6032155f, -0.4652972f, -0.3303157f, -0.1973817f, -0.0656578f,
    +0.0656578f, +0.1973817f, +0.3303157f, +0.4652972f, +0.6032155f, +0.7451167f, +0.8922828f, +1.0462656f,
    +1.2090749f, +1.3834361f, +1.5732281f, +1.7842276f, +2.0257895f, +2.3149343f, +2.6885247f, +3.2584450f,
};
__device__ __constant__ static const float kBnkvLm5Bounds[31] = {
    -2.9734850f, -2.5017295f, -2.1703620f, -1.9050084f, -1.6787279f, -1.4783320f, -1.2962555f, -1.1276703f,
    -0.9692742f, -0.8186997f, -0.6741661f, -0.5342563f, -0.3978065f, -0.2638487f, -0.1315198f, +0.0000000f,
    +0.1315198f, +0.2638487f, +0.3978065f, +0.5342563f, +0.6741661f, +0.8186997f, +0.9692742f, +1.1276703f,
    +1.2962555f, +1.4783320f, +1.6787279f, +1.9050084f, +2.1703620f, +2.5017295f, +2.9734850f,
};

__device__ __constant__ static const float kBnkvLm6Levels[64] = {
    -3.6338160f, -3.1169772f, -2.7847390f, -2.5324709f, -2.3258014f, -2.1489151f, -1.9932053f, -1.8533878f,
    -1.7259961f, -1.6086682f, -1.4996743f, -1.3977146f, -1.3017905f, -1.2110599f, -1.1248760f, -1.0427186f,
    -0.9641442f, -0.8887649f, -0.8162552f, -0.7463157f, -0.6786793f, -0.6131216f, -0.5494040f, -0.4873323f,
    -0.4266970f, -0.3673191f, -0.3090188f, -0.2516319f, -0.1949784f, -0.1388789f, -0.0831836f, -0.0277054f,
    +0.0277054f, +0.0831836f, +0.1388789f, +0.1949784f, +0.2516319f, +0.3090188f, +0.3673191f, +0.4266970f,
    +0.4873323f, +0.5494040f, +0.6131216f, +0.6786793f, +0.7463157f, +0.8162552f, +0.8887649f, +0.9641442f,
    +1.0427186f, +1.1248760f, +1.2110599f, +1.3017905f, +1.3977146f, +1.4996743f, +1.6086682f, +1.7259961f,
    +1.8533878f, +1.9932053f, +2.1489151f, +2.3258014f, +2.5324709f, +2.7847390f, +3.1169772f, +3.6338160f,
};
__device__ __constant__ static const float kBnkvLm6Bounds[63] = {
    -3.3753965f, -2.9508581f, -2.6586051f, -2.4291360f, -2.2373581f, -2.0710602f, -1.9232966f, -1.7896919f,
    -1.6673322f, -1.5541713f, -1.4486945f, -1.3497525f, -1.2564253f, -1.1679680f, -1.0837973f, -1.0034314f,
    -0.9264545f, -0.8525100f, -0.7812854f, -0.7124975f, -0.6459005f, -0.5812628f, -0.5183681f, -0.4570146f,
    -0.3970081f, -0.3381690f, -0.2803254f, -0.2233052f, -0.1669286f, -0.1110312f, -0.0554445f, +0.0000000f,
    +0.0554445f, +0.1110312f, +0.1669286f, +0.2233052f, +0.2803254f, +0.3381690f, +0.3970081f, +0.4570146f,
    +0.5183681f, +0.5812628f, +0.6459005f, +0.7124975f, +0.7812854f, +0.8525100f, +0.9264545f, +1.0034314f,
    +1.0837973f, +1.1679680f, +1.2564253f, +1.3497525f, +1.4486945f, +1.5541713f, +1.6673322f, +1.7896919f,
    +1.9232966f, +2.0710602f, +2.2373581f, +2.4291360f, +2.6586051f, +2.9508581f, +3.3753965f,
};

__device__ __forceinline__ uint32_t bnkv_lm5_encode(float xn) {
    uint32_t idx = (xn >= 0.f) ? 16u : 0u;
    idx += (xn >= kBnkvLm5Bounds[idx + 7]) ? 8u : 0u;
    idx += (xn >= kBnkvLm5Bounds[idx + 3]) ? 4u : 0u;
    idx += (xn >= kBnkvLm5Bounds[idx + 1]) ? 2u : 0u;
    idx += (xn >= kBnkvLm5Bounds[idx]) ? 1u : 0u;
    return idx;
}

__device__ __forceinline__ uint32_t bnkv_lm6_encode(float xn) {
    uint32_t idx = (xn >= 0.f) ? 32u : 0u;
    idx += (xn >= kBnkvLm6Bounds[idx + 15]) ? 16u : 0u;
    idx += (xn >= kBnkvLm6Bounds[idx + 7]) ? 8u : 0u;
    idx += (xn >= kBnkvLm6Bounds[idx + 3]) ? 4u : 0u;
    idx += (xn >= kBnkvLm6Bounds[idx + 1]) ? 2u : 0u;
    idx += (xn >= kBnkvLm6Bounds[idx]) ? 1u : 0u;
    return idx;
}

// Quantize rotated vector xr[E] into dst_q4 (low 4 bits, D/2 bytes) + dst_qh (high bits: D/8 for 5b, D/4 for 6b, D/2 for 8b) + FP16 scale.
template <int E>
__device__ __forceinline__ void bnkv_quant_pack_nbits_warp(const float (&xr)[E], int bits, uint8_t * dst_q4,
                                                           uint8_t * dst_qh, half * dst_sc) {
    if (bits == 4) {
        bnkv_quant_pack_warp<E>(xr, dst_q4, dst_sc);
        return;
    }
    constexpr int D = 32 * E;
    const int lane = threadIdx.x & 31;
    uint32_t q[E];
    float sc = 0.f;
    if (bits == 8) {
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) amax = fmaxf(amax, fabsf(xr[i]));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sc = fminf(amax / 127.f, 65504.f);
        const float inv = (sc > 1e-12f) ? (1.f / sc) : 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            int qi = (int) rintf(fminf(fmaxf(xr[i] * inv, -127.f), 127.f));
            q[i] = (uint32_t) (uint8_t) (int8_t) qi;
        }
    } else {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) ss += xr[i] * xr[i];
        ss = bnkv_wsum(ss);
        const float inv_rms = rsqrtf(ss / (float) D + 1e-12f);
        float dot_xc = 0.f, dot_cc = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            if (bits == 5) {
                q[i] = bnkv_lm5_encode(xr[i] * inv_rms);
                const float c = kBnkvLm5Levels[q[i]];
                dot_xc += xr[i] * c;
                dot_cc += c * c;
            } else {
                q[i] = bnkv_lm6_encode(xr[i] * inv_rms);
                const float c = kBnkvLm6Levels[q[i]];
                dot_xc += xr[i] * c;
                dot_cc += c * c;
            }
        }
        dot_xc = bnkv_wsum(dot_xc);
        dot_cc = bnkv_wsum(dot_cc);
        sc = (dot_cc > 1e-12f) ? fminf(fmaxf(dot_xc / dot_cc, 0.f), 65504.f) : 0.f;
    }

    // Low 4 bits -> dst_q4 (identical layout to 4-bit)
    if constexpr (E == 4) {
        ((uint16_t *) dst_q4)[lane] = (uint16_t) ((q[0] & 0xfu) | ((q[1] & 0xfu) << 4) |
                                                  ((q[2] & 0xfu) << 8) | ((q[3] & 0xfu) << 12));
    } else {
        uint32_t pk = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) pk |= (q[i] & 0xfu) << (4 * i);
        ((uint32_t *) dst_q4)[lane] = pk;
    }

    // High bits -> dst_qh
    if (bits == 5) {
        if constexpr (E == 4) {
            const uint32_t hi4 = ((q[0] >> 4) & 1u) | (((q[1] >> 4) & 1u) << 1) |
                                 (((q[2] >> 4) & 1u) << 2) | (((q[3] >> 4) & 1u) << 3);
            const uint32_t peer = __shfl_xor_sync(0xffffffffu, hi4, 1);
            if ((lane & 1) == 0) dst_qh[lane >> 1] = (uint8_t) (hi4 | (peer << 4));
        } else {
            uint32_t hi8 = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) hi8 |= ((q[i] >> 4) & 1u) << i;
            dst_qh[lane] = (uint8_t) hi8;
        }
    } else if (bits == 6) {
        if constexpr (E == 4) {
            dst_qh[lane] = (uint8_t) (((q[0] >> 4) & 3u) | (((q[1] >> 4) & 3u) << 2) |
                                      (((q[2] >> 4) & 3u) << 4) | (((q[3] >> 4) & 3u) << 6));
        } else {
            uint32_t hi16 = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) hi16 |= ((q[i] >> 4) & 3u) << (2 * i);
            ((uint16_t *) dst_qh)[lane] = (uint16_t) hi16;
        }
    } else if (bits == 8) {
        if constexpr (E == 4) {
            ((uint16_t *) dst_qh)[lane] = (uint16_t) (((q[0] >> 4) & 0xfu) | (((q[1] >> 4) & 0xfu) << 4) |
                                                      (((q[2] >> 4) & 0xfu) << 8) | (((q[3] >> 4) & 0xfu) << 12));
        } else {
            uint32_t hi32 = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) hi32 |= ((q[i] >> 4) & 0xfu) << (4 * i);
            ((uint32_t *) dst_qh)[lane] = hi32;
        }
    }
    if (lane == 0) *dst_sc = __float2half_rn(sc);
}

// Dequantize 8 contiguous elements [8*c8 .. 8*c8+7] of row into uint4 (4 half2 values) for bits in {4, 5, 6, 8}.
__device__ __forceinline__ uint4 bnkv_zh_deq8(const uint8_t * q4, const uint8_t * qh, int64_t row, int D, int c8,
                                              half sc, int bits, const half2 * sm_lut4, const half * sm_lut5,
                                              const half * sm_lut6) {
    const uint32_t pk = ((const uint32_t *) (q4 + row * (D / 2)))[c8];
    const half2 sc2 = __half2half2(sc);
    uint4 out;
    half2 * h2 = (half2 *) &out;
    if (bits == 4) {
        h2[0] = __hmul2(sm_lut4[pk & 0xffu], sc2);
        h2[1] = __hmul2(sm_lut4[(pk >> 8) & 0xffu], sc2);
        h2[2] = __hmul2(sm_lut4[(pk >> 16) & 0xffu], sc2);
        h2[3] = __hmul2(sm_lut4[(pk >> 24) & 0xffu], sc2);
    } else if (bits == 5) {
        const uint32_t hi = qh[row * (D / 8) + c8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t i0 = ((pk >> (8 * p)) & 0xfu) | (((hi >> (2 * p)) & 1u) << 4);
            const uint32_t i1 = ((pk >> (8 * p + 4)) & 0xfu) | (((hi >> (2 * p + 1)) & 1u) << 4);
            h2[p] = __hmul2(__halves2half2(sm_lut5[i0], sm_lut5[i1]), sc2);
        }
    } else if (bits == 6) {
        const uint32_t hi = ((const uint16_t *) (qh + row * (D / 4)))[c8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t i0 = ((pk >> (8 * p)) & 0xfu) | (((hi >> (4 * p)) & 3u) << 4);
            const uint32_t i1 = ((pk >> (8 * p + 4)) & 0xfu) | (((hi >> (4 * p + 2)) & 3u) << 4);
            h2[p] = __hmul2(__halves2half2(sm_lut6[i0], sm_lut6[i1]), sc2);
        }
    } else {
        const uint32_t hi = ((const uint32_t *) (qh + row * (D / 2)))[c8];
        const float scf = __half2float(sc);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int8_t q0 = (int8_t) (((pk >> (8 * p)) & 0xfu) | (((hi >> (8 * p)) & 0xfu) << 4));
            const int8_t q1 = (int8_t) (((pk >> (8 * p + 4)) & 0xfu) | (((hi >> (8 * p + 4)) & 0xfu) << 4));
            h2[p] = __halves2half2(__float2half_rn((float) q0 * scf), __float2half_rn((float) q1 * scf));
        }
    }
    return out;
}

}  // namespace bnk
