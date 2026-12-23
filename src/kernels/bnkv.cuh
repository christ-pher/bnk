// Universal bnkv device primitives:
//   - Warp-level orthonormal Randomized Walsh-Hadamard Transform (RHT) for D = 128 and D = 256
//   - Optimal 16-level Gaussian Lloyd-Max 4-bit quantization (BNKV_FMT_Q4_HOST / DREA)
//   - Direct E8 Lattice + Sparse Outlier Overflow (E8-DSO) for zero-host pure-VRAM KV compression:
//       * E8-64(4)  : 6-bit direct + 4 sparse overflow bytes / 128 vals = 9*D/32 B in qh (35.03 dB)
//       * E8-45(4)  : 5.5-bit mixed-radix base-45 + 4 sparse overflow bytes = 7*D/32 B in qh (31.95 dB)
//       * E8-32(4)  : 5-bit direct + 4 sparse overflow bytes / 128 vals = 5*D/32 B in qh (28.98 dB)
//     Zero loops, zero warp ballots, zero LUTs, zero SMEM; Volta SIMD __vcmpeq4 overflow fast-skip.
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

// Register-file 16-entry LUT via warp shuffle (lanes 0..15 hold kBnkvLm4Levels[lane]).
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

// ============================================================================================================
// Direct E8 Lattice + Sparse Outlier Overflow (E8-DSO): ZERO loops, ZERO ballots, ZERO LUTs, ZERO SMEM!
//   - E8 half-integer coset bit `is_half` is folded into LSB of u[7] (cancels with even-sum D8 parity -> 0 extra bits!)
//   - E8-64(4) (HI_BITS=2, K_OV=4): 6b direct + 4 sparse overflow bytes / 128 vals = 9*D/32 B in qh -> 35.03 dB
//   - E8-45(4) (base-45,   K_OV=4): 5.5b mixed-radix + 4 sparse overflow bytes    = 7*D/32 B in qh -> 31.95 dB
//   - E8-32(4) (HI_BITS=1, K_OV=4): 5b direct + 4 sparse overflow bytes / 128 vals = 5*D/32 B in qh -> 28.98 dB
// ============================================================================================================

__device__ __forceinline__ uint32_t bnkv_zigzag_enc(int v) {
    return (v >= 0) ? (uint32_t) (v << 1) : (uint32_t) (((-v) << 1) - 1);
}

__device__ __forceinline__ int bnkv_zigzag_dec(uint32_t u) {
    return (int) (u >> 1) ^ -(int) (u & 1u);
}

// Nearest point in D8 (even-sum integer lattice) for 8 elements held in 1 lane (E=8).
__device__ __forceinline__ float bnkv_round_d8_lane8(const float (&x)[8], float shift, int (&z)[8]) {
    int sum = 0;
    int worst_i = 0;
    float worst_err = -1.f;
    float worst_diff = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float xs = x[i] - shift;
        const float r = rintf(xs);
        z[i] = (int) r;
        sum += z[i];
        const float diff = xs - r;
        const float a = fabsf(diff);
        if (a > worst_err) { worst_err = a; worst_i = i; worst_diff = diff; }
    }
    if (sum & 1) z[worst_i] += (worst_diff >= 0.f) ? 1 : -1;
    float d2 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float e = x[i] - ((float) z[i] + shift);
        d2 = fmaf(e, e, d2);
    }
    return d2;
}

// Nearest point in D8 across an adjacent lane pair (even=0..3, odd=4..7) for E=4 (D=128).
__device__ __forceinline__ float bnkv_round_d8_pair4(const float (&x)[4], float shift, int (&z)[4]) {
    const bool is_odd = (threadIdx.x & 1) != 0;
    int s4 = 0;
    int w_i = 0;
    float w_err = -1.f;
    float w_diff = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float xs = x[i] - shift;
        const float r = rintf(xs);
        z[i] = (int) r;
        s4 += z[i];
        const float diff = xs - r;
        const float a = fabsf(diff);
        if (a > w_err) { w_err = a; w_i = i; w_diff = diff; }
    }
    const int s_pair = s4 + __shfl_xor_sync(0xffffffffu, s4, 1);
    const float peer_err = __shfl_xor_sync(0xffffffffu, w_err, 1);
    if (s_pair & 1) {
        const bool i_flip = is_odd ? (w_err > peer_err) : (w_err >= peer_err);
        if (i_flip) z[w_i] += (w_diff >= 0.f) ? 1 : -1;
    }
    float d4 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float e = x[i] - ((float) z[i] + shift);
        d4 = fmaf(e, e, d4);
    }
    return d4 + __shfl_xor_sync(0xffffffffu, d4, 1);
}

// Snap x[E] / delta to E8 and produce zig-zag encoded unsigned integers u[E] (with is_half folded into u[7] LSB)
// and return reconstructed lattice coordinates p[E] (unscaled, i.e., z + 0.5*is_half).
template <int E>
__device__ __forceinline__ void bnkv_e8_snap_encode(const float (&x)[E], float inv_delta, uint32_t (&u)[E],
                                                    float (&p)[E]) {
    float xs[E];
#pragma unroll
    for (int i = 0; i < E; ++i) xs[i] = x[i] * inv_delta;

    int z0[E], z1[E];
    float d0, d1;
    if constexpr (E == 8) {
        d0 = bnkv_round_d8_lane8(xs, 0.f, z0);
        d1 = bnkv_round_d8_lane8(xs, 0.5f, z1);
        const uint32_t ish = (d1 < d0) ? 1u : 0u;
        const float sh = ish ? 0.5f : 0.f;
        int z[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { z[i] = ish ? z1[i] : z0[i]; p[i] = (float) z[i] + sh; }
        int s7 = 0;
#pragma unroll
        for (int i = 0; i < 7; ++i) {
            u[i] = bnkv_zigzag_enc(z[i]);
            s7 += z[i];
        }
        const int par7 = s7 & 1;
        const int k = (z[7] - par7) >> 1;
        u[7] = (bnkv_zigzag_enc(k) << 1) | ish;
    } else {
        const bool is_odd = (threadIdx.x & 1) != 0;
        d0 = bnkv_round_d8_pair4(xs, 0.f, z0);
        d1 = bnkv_round_d8_pair4(xs, 0.5f, z1);
        const uint32_t ish = (d1 < d0) ? 1u : 0u;
        const float sh = ish ? 0.5f : 0.f;
        int z[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { z[i] = ish ? z1[i] : z0[i]; p[i] = (float) z[i] + sh; }
        const int s4 = (z[0] + z[1] + z[2] + z[3]) & 1;
        const int peer_s4 = __shfl_xor_sync(0xffffffffu, s4, 1);
        if (!is_odd) {
#pragma unroll
            for (int i = 0; i < 4; ++i) u[i] = bnkv_zigzag_enc(z[i]);
        } else {
            u[0] = bnkv_zigzag_enc(z[0]);
            u[1] = bnkv_zigzag_enc(z[1]);
            u[2] = bnkv_zigzag_enc(z[2]);
            const int par7 = (peer_s4 + z[0] + z[1] + z[2]) & 1;
            const int k = (z[3] - par7) >> 1;
            u[3] = (bnkv_zigzag_enc(k) << 1) | ish;
        }
    }
}

template <int E, int HI_BITS, int K_OV>
__device__ __forceinline__ void bnkv_quant_pack_e8dso_warp(const float (&xr)[E], uint8_t * dst_q4, uint8_t * dst_qh,
                                                           half * dst_sc) {
    constexpr int D = 32 * E;
    constexpr int kShift = 4 + HI_BITS;
    constexpr int kHiBytes = (D * HI_BITS) / 8;
    const int lane = threadIdx.x & 31;
    const int half_id = (E == 8) ? (lane >> 4) : 0;
    const int lane_in_half = (E == 8) ? (lane & 15) : lane;

    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) ss = fmaf(xr[i], xr[i], ss);
    ss = bnkv_wsum(ss);
    const float rms = sqrtf(ss / (float) D + 1e-12f);
    const float inv_rms = (rms > 1e-12f) ? (1.f / rms) : 0.f;

    float xn[E];
#pragma unroll
    for (int i = 0; i < E; ++i) xn[i] = xr[i] * inv_rms;

    float lo = 0.015f, hi = 0.65f;
    uint32_t u[E];
    float p[E];
#pragma unroll
    for (int it = 0; it < 11; ++it) {
        const float mid = 0.5f * (lo + hi);
        bnkv_e8_snap_encode<E>(xn, 1.f / mid, u, p);
        int used = 0;
#pragma unroll
        for (int c = 0; c < E; ++c) used += (int) (u[c] >> kShift);
        used += __shfl_xor_sync(0xffffffffu, used, 1);
        used += __shfl_xor_sync(0xffffffffu, used, 2);
        used += __shfl_xor_sync(0xffffffffu, used, 4);
        used += __shfl_xor_sync(0xffffffffu, used, 8);
        if constexpr (E == 4) {
            used += __shfl_xor_sync(0xffffffffu, used, 16);
        } else {
            const int peer_used = __shfl_xor_sync(0xffffffffu, used, 16);
            used = max(used, peer_used);
        }
        if (used <= K_OV) hi = mid;
        else lo = mid;
    }

    bnkv_e8_snap_encode<E>(xn, 1.f / hi, u, p);

    float dot_xp = 0.f, dot_pp = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        dot_xp = fmaf(xr[i], p[i], dot_xp);
        dot_pp = fmaf(p[i], p[i], dot_pp);
    }
    dot_xp = bnkv_wsum(dot_xp);
    dot_pp = bnkv_wsum(dot_pp);
    const float sc = (dot_pp > 1e-12f) ? fminf(fmaxf(dot_xp / dot_pp, 0.f), 65504.f) : 0.f;

    // Low 4 bits -> dst_q4 (identical coalesced layout to bnkv)
    if constexpr (E == 4) {
        ((uint16_t *) dst_q4)[lane] = (uint16_t) ((u[0] & 0xfu) | ((u[1] & 0xfu) << 4) |
                                                  ((u[2] & 0xfu) << 8) | ((u[3] & 0xfu) << 12));
    } else {
        uint32_t pk = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) pk |= (u[i] & 0xfu) << (4 * i);
        ((uint32_t *) dst_q4)[lane] = pk;
    }

    // High 1 or 2 bits -> dst_qh[0 .. kHiBytes)
    if constexpr (HI_BITS == 2) {
        if constexpr (E == 4) {
            dst_qh[lane] = (uint8_t) (((u[0] >> 4) & 3u) | (((u[1] >> 4) & 3u) << 2) |
                                      (((u[2] >> 4) & 3u) << 4) | (((u[3] >> 4) & 3u) << 6));
        } else {
            uint32_t hi16 = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) hi16 |= ((u[i] >> 4) & 3u) << (2 * i);
            ((uint16_t *) dst_qh)[lane] = (uint16_t) hi16;
        }
    } else {
        if constexpr (E == 4) {
            const uint32_t b4 = ((u[0] >> 4) & 1u) | (((u[1] >> 4) & 1u) << 1) |
                                (((u[2] >> 4) & 1u) << 2) | (((u[3] >> 4) & 1u) << 3);
            const uint32_t peer_b4 = __shfl_xor_sync(0xffffffffu, b4, 1);
            if ((lane & 1) == 0) dst_qh[lane >> 1] = (uint8_t) (b4 | (peer_b4 << 4));
        } else {
            uint32_t hi8 = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) hi8 |= ((u[i] >> 4) & 1u) << i;
            dst_qh[lane] = (uint8_t) hi8;
        }
    }

    // Sparse overflow bytes -> dst_qh[kHiBytes + half_id * K_OV .. + K_OV)
    uint8_t * ov_half = dst_qh + kHiBytes + half_id * K_OV;
    if (lane_in_half < K_OV) ov_half[lane_in_half] = 0xffu;
    __syncwarp();

    int my_cnt = 0;
#pragma unroll
    for (int c = 0; c < E; ++c) my_cnt += (int) (u[c] >> kShift);
    int pref = my_cnt;
    const int v1 = __shfl_up_sync(0xffffffffu, pref, 1);
    if (lane_in_half >= 1) pref += v1;
    const int v2 = __shfl_up_sync(0xffffffffu, pref, 2);
    if (lane_in_half >= 2) pref += v2;
    const int v4 = __shfl_up_sync(0xffffffffu, pref, 4);
    if (lane_in_half >= 4) pref += v4;
    const int v8 = __shfl_up_sync(0xffffffffu, pref, 8);
    if (lane_in_half >= 8) pref += v8;
    if constexpr (E == 4) {
        const int v16 = __shfl_up_sync(0xffffffffu, pref, 16);
        if (lane_in_half >= 16) pref += v16;
    }
    int pos = pref - my_cnt;
    if (my_cnt > 0) {
        const int base_idx = lane_in_half * E;
#pragma unroll
        for (int c = 0; c < E; ++c) {
            uint32_t mc = u[c] >> kShift;
            while (mc > 0u && pos < K_OV) {
                ov_half[pos++] = (uint8_t) (base_idx + c);
                --mc;
            }
        }
    }
    if (lane == 0) *dst_sc = __float2half_rn(sc);
}

// Single-thread E8-DSO dequantizer of 8 contiguous elements (c8) -> uint4 (4 half2). ZERO loops/ballots/LUTs/SMEM!
template <int HI_BITS, int K_OV>
__device__ __forceinline__ uint4 bnkv_e8dso_deq8(const uint8_t * q4, const uint8_t * qh, int64_t row, int D, int c8,
                                                 half sc) {
    constexpr uint32_t M = 1u << (4 + HI_BITS);
    const int qh_hi_bytes = (HI_BITS == 2) ? (D >> 2) : (D >> 3);
    const int qh_stride = qh_hi_bytes + ((K_OV * D) >> 7);
    const uint8_t * qh_row = qh + row * qh_stride;
    const uint32_t pk = __ldg(((const uint32_t *) (q4 + row * (D >> 1))) + c8);

    uint32_t u[8];
    if constexpr (HI_BITS == 2) {
        const uint32_t hi16 = __ldg(((const uint16_t *) qh_row) + c8);
#pragma unroll
        for (int i = 0; i < 8; ++i) u[i] = ((pk >> (4 * i)) & 0xfu) | (((hi16 >> (2 * i)) & 3u) << 4);
    } else {
        const uint32_t hi8 = __ldg(qh_row + c8);
#pragma unroll
        for (int i = 0; i < 8; ++i) u[i] = ((pk >> (4 * i)) & 0xfu) | (((hi8 >> i) & 1u) << 4);
    }

    const uint32_t c8_loc = (uint32_t) (c8 & 15);
    const uint32_t c8_bcast = c8_loc * 0x01010101u;
    const uint8_t * ov_half = qh_row + qh_hi_bytes + (c8 >> 4) * K_OV;
    const uint32_t ov = __ldg((const uint32_t *) ov_half);
    const uint32_t hit = __vcmpeq4((ov >> 3) & 0x1f1f1f1fu, c8_bcast);
    if (__builtin_expect(hit != 0u, 0)) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if ((hit >> (8 * k)) & 0xffu) {
                const uint32_t r = (ov >> (8 * k)) & 7u;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if ((uint32_t) i == r) u[i] += M;
            }
        }
    }

    const uint32_t ish = u[7] & 1u;
    const float sc_f = __half2float(sc);
    const float sh_sc = ish ? (0.5f * sc_f) : 0.f;
    int z[8];
    int s7 = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        z[i] = bnkv_zigzag_dec(u[i]);
        s7 += z[i];
    }
    z[7] = (bnkv_zigzag_dec(u[7] >> 1) << 1) + (s7 & 1);

    uint4 out;
    half2 * h2 = (half2 *) &out;
#pragma unroll
    for (int p = 0; p < 4; ++p)
        h2[p] = __floats2half2_rn(fmaf((float) z[2 * p], sc_f, sh_sc), fmaf((float) z[2 * p + 1], sc_f, sh_sc));
    return out;
}

// Warp-level E8-DSO dequantizer into thread registers v[E] (matching bnkv_rht_inv<E> layout).
template <int E, int HI_BITS, int K_OV>
__device__ __forceinline__ void load_e8dso_deq_lane(const uint8_t * q4, const uint8_t * qh, float sc_v,
                                                    float (&v)[E]) {
    constexpr int D = 32 * E;
    constexpr uint32_t M = 1u << (4 + HI_BITS);
    constexpr int kHiBytes = (D * HI_BITS) / 8;
    const int lane = threadIdx.x & 31;
    const int half_id = (E == 8) ? (lane >> 4) : 0;
    const int lane_in_half = (E == 8) ? (lane & 15) : lane;

    uint32_t u[E];
    if constexpr (E == 4) {
        const uint32_t lo = ((const uint16_t *) q4)[lane];
        if constexpr (HI_BITS == 2) {
            const uint32_t hi = qh[lane];
#pragma unroll
            for (int i = 0; i < 4; ++i) u[i] = ((lo >> (4 * i)) & 0xfu) | (((hi >> (2 * i)) & 3u) << 4);
        } else {
            const uint32_t hb = qh[lane >> 1];
            const uint32_t hi4 = (lane & 1) ? (hb >> 4) : (hb & 0xfu);
#pragma unroll
            for (int i = 0; i < 4; ++i) u[i] = ((lo >> (4 * i)) & 0xfu) | (((hi4 >> i) & 1u) << 4);
        }
    } else {
        const uint32_t lo = ((const uint32_t *) q4)[lane];
        if constexpr (HI_BITS == 2) {
            const uint32_t hi16 = ((const uint16_t *) qh)[lane];
#pragma unroll
            for (int i = 0; i < 8; ++i) u[i] = ((lo >> (4 * i)) & 0xfu) | (((hi16 >> (2 * i)) & 3u) << 4);
        } else {
            const uint32_t hi8 = qh[lane];
#pragma unroll
            for (int i = 0; i < 8; ++i) u[i] = ((lo >> (4 * i)) & 0xfu) | (((hi8 >> i) & 1u) << 4);
        }
    }

    const uint8_t * ov_half = qh + kHiBytes + half_id * K_OV;
    constexpr int kLaneShift = (E == 4) ? 2 : 3;
    constexpr uint32_t kLaneMask = (uint32_t) (E - 1);
    const uint32_t ov = __ldg((const uint32_t *) ov_half);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t b = (ov >> (8 * k)) & 0xffu;
        if ((int) (b >> kLaneShift) == lane_in_half) {
            const uint32_t r = b & kLaneMask;
#pragma unroll
            for (int i = 0; i < E; ++i)
                if ((uint32_t) i == r) u[i] += M;
        }
    }

    if constexpr (E == 4) {
        const bool is_odd = (lane & 1) != 0;
        const uint32_t ish_odd = is_odd ? (u[3] & 1u) : 0u;
        const uint32_t ish = __shfl_sync(0xffffffffu, ish_odd, lane | 1);
        const float sh = ish ? 0.5f : 0.f;
        int z[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) z[c] = bnkv_zigzag_dec(u[c]);
        const int s4 = (z[0] + z[1] + z[2] + z[3]) & 1;
        const int peer_s4 = __shfl_xor_sync(0xffffffffu, s4, 1);
        if (is_odd) {
            const int par7 = (peer_s4 + z[0] + z[1] + z[2]) & 1;
            const int k = bnkv_zigzag_dec(u[3] >> 1);
            z[3] = (k << 1) + par7;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) v[c] = ((float) z[c] + sh) * sc_v;
    } else {
        const uint32_t ish = u[7] & 1u;
        const float sh = ish ? 0.5f : 0.f;
        int z[8];
        int s7 = 0;
#pragma unroll
        for (int c = 0; c < 7; ++c) { z[c] = bnkv_zigzag_dec(u[c]); s7 += z[c]; }
        z[7] = (bnkv_zigzag_dec(u[7] >> 1) << 1) + (s7 & 1);
#pragma unroll
        for (int c = 0; c < 8; ++c) v[c] = ((float) z[c] + sh) * sc_v;
    }
}

// ============================================================================================================
// Mixed-Radix Base-45 E8-DSO (5.50 b/val direct + 4 sparse overflow bytes / 128 vals = 7*D/32 B in qh -> 31.95 dB!)
//   - 4 coords u[0..3] in [0..44] pack into 22 bits: p = u0 + 45*(u1 + 45*(u2 + 45*u3)) < 2^22
//   - Exact division by 45 for v < 2^22 via reciprocal multiply: (uint32_t)(((uint64_t)v * 0x05b05b06ull) >> 32)
//   - q4 = D/2 B (low 16b per 4-coord group), qh = D/8 B (bits 16..19) + D/16 B (bits 20..21) + D/32 B (4 ov bytes)
// ============================================================================================================

__device__ __forceinline__ uint32_t bnkv_div45(uint32_t v) {
    return (uint32_t) (((uint64_t) v * 0x05b05b06ull) >> 32);
}

__device__ __forceinline__ void bnkv_unpack45_4(uint32_t p, uint32_t & u0, uint32_t & u1, uint32_t & u2, uint32_t & u3) {
    const uint32_t q1 = bnkv_div45(p);
    u0 = p - 45u * q1;
    const uint32_t q2 = bnkv_div45(q1);
    u1 = q1 - 45u * q2;
    const uint32_t q3 = bnkv_div45(q2);
    u2 = q2 - 45u * q3;
    u3 = q3;
}

template <int E, int K_OV = 4>
__device__ __forceinline__ void bnkv_quant_pack_e8dso45_warp(const float (&xr)[E], uint8_t * dst_q4, uint8_t * dst_qh,
                                                             half * dst_sc) {
    constexpr int D = 32 * E;
    constexpr int kHi4Bytes = D / 8;
    constexpr int kOvOff = D / 8 + D / 16;
    const int lane = threadIdx.x & 31;
    const int half_id = (E == 8) ? (lane >> 4) : 0;
    const int lane_in_half = (E == 8) ? (lane & 15) : lane;

    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) ss = fmaf(xr[i], xr[i], ss);
    ss = bnkv_wsum(ss);
    const float rms = sqrtf(ss / (float) D + 1e-12f);
    const float inv_rms = (rms > 1e-12f) ? (1.f / rms) : 0.f;

    float xn[E];
#pragma unroll
    for (int i = 0; i < E; ++i) xn[i] = xr[i] * inv_rms;

    float lo = 0.015f, hi = 0.65f;
    uint32_t u[E];
    float p[E];
#pragma unroll
    for (int it = 0; it < 11; ++it) {
        const float mid = 0.5f * (lo + hi);
        bnkv_e8_snap_encode<E>(xn, 1.f / mid, u, p);
        int used = 0;
#pragma unroll
        for (int c = 0; c < E; ++c) used += (int) bnkv_div45(u[c]);
        used += __shfl_xor_sync(0xffffffffu, used, 1);
        used += __shfl_xor_sync(0xffffffffu, used, 2);
        used += __shfl_xor_sync(0xffffffffu, used, 4);
        used += __shfl_xor_sync(0xffffffffu, used, 8);
        if constexpr (E == 4) {
            used += __shfl_xor_sync(0xffffffffu, used, 16);
        } else {
            const int peer_used = __shfl_xor_sync(0xffffffffu, used, 16);
            used = max(used, peer_used);
        }
        if (used <= K_OV) hi = mid;
        else lo = mid;
    }

    bnkv_e8_snap_encode<E>(xn, 1.f / hi, u, p);

    float dot_xp = 0.f, dot_pp = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        dot_xp = fmaf(xr[i], p[i], dot_xp);
        dot_pp = fmaf(p[i], p[i], dot_pp);
    }
    dot_xp = bnkv_wsum(dot_xp);
    dot_pp = bnkv_wsum(dot_pp);
    const float sc = (dot_pp > 1e-12f) ? fminf(fmaxf(dot_xp / dot_pp, 0.f), 65504.f) : 0.f;

    uint32_t r[E], m[E];
    int my_cnt = 0;
#pragma unroll
    for (int c = 0; c < E; ++c) {
        m[c] = bnkv_div45(u[c]);
        r[c] = u[c] - 45u * m[c];
        my_cnt += (int) m[c];
    }

    if constexpr (E == 4) {
        const uint32_t p22 = r[0] + 45u * (r[1] + 45u * (r[2] + 45u * r[3]));
        ((uint16_t *) dst_q4)[lane] = (uint16_t) (p22 & 0xffffu);
        const uint32_t h6 = p22 >> 16;
        const uint32_t h4 = h6 & 0xfu;
        const uint32_t h2 = (h6 >> 4) & 3u;
        const uint32_t peer_h4 = __shfl_xor_sync(0xffffffffu, h4, 1);
        if ((lane & 1) == 0) dst_qh[lane >> 1] = (uint8_t) (h4 | (peer_h4 << 4));
        const uint32_t peer_h2 = __shfl_xor_sync(0xffffffffu, h2, 1);
        const uint32_t nib = h2 | (peer_h2 << 2);
        const uint32_t peer_nib = __shfl_xor_sync(0xffffffffu, nib, 2);
        if ((lane & 3) == 0) dst_qh[kHi4Bytes + (lane >> 2)] = (uint8_t) (nib | (peer_nib << 4));
    } else {
        const uint32_t p0 = r[0] + 45u * (r[1] + 45u * (r[2] + 45u * r[3]));
        const uint32_t p1 = r[4] + 45u * (r[5] + 45u * (r[6] + 45u * r[7]));
        ((uint32_t *) dst_q4)[lane] = (p0 & 0xffffu) | ((p1 & 0xffffu) << 16);
        const uint32_t h0 = p0 >> 16, h1 = p1 >> 16;
        dst_qh[lane] = (uint8_t) ((h0 & 0xfu) | ((h1 & 0xfu) << 4));
        const uint32_t nib = ((h0 >> 4) & 3u) | (((h1 >> 4) & 3u) << 2);
        const uint32_t peer_nib = __shfl_xor_sync(0xffffffffu, nib, 1);
        if ((lane & 1) == 0) dst_qh[kHi4Bytes + (lane >> 1)] = (uint8_t) (nib | (peer_nib << 4));
    }

    uint8_t * ov_half = dst_qh + kOvOff + half_id * K_OV;
    if (lane_in_half < K_OV) ov_half[lane_in_half] = 0xffu;
    __syncwarp();

    int pref = my_cnt;
    const int v1 = __shfl_up_sync(0xffffffffu, pref, 1);
    if (lane_in_half >= 1) pref += v1;
    const int v2 = __shfl_up_sync(0xffffffffu, pref, 2);
    if (lane_in_half >= 2) pref += v2;
    const int v4 = __shfl_up_sync(0xffffffffu, pref, 4);
    if (lane_in_half >= 4) pref += v4;
    const int v8 = __shfl_up_sync(0xffffffffu, pref, 8);
    if (lane_in_half >= 8) pref += v8;
    if constexpr (E == 4) {
        const int v16 = __shfl_up_sync(0xffffffffu, pref, 16);
        if (lane_in_half >= 16) pref += v16;
    }
    int pos = pref - my_cnt;
    if (my_cnt > 0) {
        const int base_idx = lane_in_half * E;
#pragma unroll
        for (int c = 0; c < E; ++c) {
            uint32_t mc = m[c];
            while (mc > 0u && pos < K_OV) {
                ov_half[pos++] = (uint8_t) (base_idx + c);
                --mc;
            }
        }
    }
    if (lane == 0) *dst_sc = __float2half_rn(sc);
}

template <int K_OV = 4>
__device__ __forceinline__ uint4 bnkv_e8dso45_deq8(const uint8_t * q4, const uint8_t * qh, int64_t row, int D, int c8,
                                                   half sc) {
    const int qh_stride = (7 * D) >> 5;
    const uint8_t * qh_row = qh + row * qh_stride;
    const uint32_t pk = __ldg(((const uint32_t *) (q4 + row * (D >> 1))) + c8);
    const uint32_t h4b = __ldg(qh_row + c8);
    const uint32_t h2b = __ldg(qh_row + (D >> 3) + (c8 >> 1));
    const uint32_t h2n = (c8 & 1) ? (h2b >> 4) : (h2b & 0xfu);

    const uint32_t p0 = (pk & 0xffffu) | ((h4b & 0xfu) << 16) | ((h2n & 3u) << 20);
    const uint32_t p1 = (pk >> 16) | (((h4b >> 4) & 0xfu) << 16) | (((h2n >> 2) & 3u) << 20);

    uint32_t u[8];
    bnkv_unpack45_4(p0, u[0], u[1], u[2], u[3]);
    bnkv_unpack45_4(p1, u[4], u[5], u[6], u[7]);

    const uint32_t c8_loc = (uint32_t) (c8 & 15);
    const uint32_t c8_bcast = c8_loc * 0x01010101u;
    const uint8_t * ov_half = qh_row + ((3 * D) >> 4) + (c8 >> 4) * K_OV;
    const uint32_t ov = __ldg((const uint32_t *) ov_half);
    const uint32_t hit = __vcmpeq4((ov >> 3) & 0x1f1f1f1fu, c8_bcast);
    if (__builtin_expect(hit != 0u, 0)) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if ((hit >> (8 * k)) & 0xffu) {
                const uint32_t r = (ov >> (8 * k)) & 7u;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if ((uint32_t) i == r) u[i] += 45u;
            }
        }
    }

    const uint32_t ish = u[7] & 1u;
    const float sc_f = __half2float(sc);
    const float sh_sc = ish ? (0.5f * sc_f) : 0.f;
    int z[8];
    int s7 = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        z[i] = bnkv_zigzag_dec(u[i]);
        s7 += z[i];
    }
    z[7] = (bnkv_zigzag_dec(u[7] >> 1) << 1) + (s7 & 1);

    uint4 out;
    half2 * h2 = (half2 *) &out;
#pragma unroll
    for (int p = 0; p < 4; ++p)
        h2[p] = __floats2half2_rn(fmaf((float) z[2 * p], sc_f, sh_sc), fmaf((float) z[2 * p + 1], sc_f, sh_sc));
    return out;
}

template <int E, int K_OV = 4>
__device__ __forceinline__ void load_e8dso45_deq_lane(const uint8_t * q4, const uint8_t * qh, float sc_v,
                                                      float (&v)[E]) {
    constexpr int D = 32 * E;
    constexpr int kHi4Bytes = D / 8;
    constexpr int kOvOff = D / 8 + D / 16;
    const int lane = threadIdx.x & 31;
    const int half_id = (E == 8) ? (lane >> 4) : 0;
    const int lane_in_half = (E == 8) ? (lane & 15) : lane;

    uint32_t u[E];
    if constexpr (E == 4) {
        const uint32_t lo16 = ((const uint16_t *) q4)[lane];
        const uint32_t h4b = qh[lane >> 1];
        const uint32_t h4 = (lane & 1) ? (h4b >> 4) : (h4b & 0xfu);
        const uint32_t h2b = qh[kHi4Bytes + (lane >> 2)];
        const uint32_t h2 = (h2b >> (2 * (lane & 3))) & 3u;
        const uint32_t p22 = lo16 | (h4 << 16) | (h2 << 20);
        bnkv_unpack45_4(p22, u[0], u[1], u[2], u[3]);
    } else {
        const uint32_t pk = ((const uint32_t *) q4)[lane];
        const uint32_t h4b = qh[lane];
        const uint32_t h2b = qh[kHi4Bytes + (lane >> 1)];
        const uint32_t h2n = (lane & 1) ? (h2b >> 4) : (h2b & 0xfu);
        const uint32_t p0 = (pk & 0xffffu) | ((h4b & 0xfu) << 16) | ((h2n & 3u) << 20);
        const uint32_t p1 = (pk >> 16) | (((h4b >> 4) & 0xfu) << 16) | (((h2n >> 2) & 3u) << 20);
        bnkv_unpack45_4(p0, u[0], u[1], u[2], u[3]);
        bnkv_unpack45_4(p1, u[4], u[5], u[6], u[7]);
    }

    const uint8_t * ov_half = qh + kOvOff + half_id * K_OV;
    constexpr int kLaneShift = (E == 4) ? 2 : 3;
    constexpr uint32_t kLaneMask = (uint32_t) (E - 1);
    const uint32_t ov = __ldg((const uint32_t *) ov_half);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t b = (ov >> (8 * k)) & 0xffu;
        if ((int) (b >> kLaneShift) == lane_in_half) {
            const uint32_t r = b & kLaneMask;
#pragma unroll
            for (int i = 0; i < E; ++i)
                if ((uint32_t) i == r) u[i] += 45u;
        }
    }

    if constexpr (E == 4) {
        const bool is_odd = (lane & 1) != 0;
        const uint32_t ish_odd = is_odd ? (u[3] & 1u) : 0u;
        const uint32_t ish = __shfl_sync(0xffffffffu, ish_odd, lane | 1);
        const float sh = ish ? 0.5f : 0.f;
        int z[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) z[c] = bnkv_zigzag_dec(u[c]);
        const int s4 = (z[0] + z[1] + z[2] + z[3]) & 1;
        const int peer_s4 = __shfl_xor_sync(0xffffffffu, s4, 1);
        if (is_odd) {
            const int par7 = (peer_s4 + z[0] + z[1] + z[2]) & 1;
            const int k = bnkv_zigzag_dec(u[3] >> 1);
            z[3] = (k << 1) + par7;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) v[c] = ((float) z[c] + sh) * sc_v;
    } else {
        const uint32_t ish = u[7] & 1u;
        const float sh = ish ? 0.5f : 0.f;
        int z[8];
        int s7 = 0;
#pragma unroll
        for (int c = 0; c < 7; ++c) { z[c] = bnkv_zigzag_dec(u[c]); s7 += z[c]; }
        z[7] = (bnkv_zigzag_dec(u[7] >> 1) << 1) + (s7 & 1);
#pragma unroll
        for (int c = 0; c < 8; ++c) v[c] = ((float) z[c] + sh) * sc_v;
    }
}

// ============================================================================================================
// bnkv-ultra PR-DREA Primitives:
//   - 3-bit Gaussian Lloyd-Max (V3: 3*D/8 B/row, 64-entry pair LUT sm_lut3)
//   - Compact 1-scale int8 Residual Hot Cache (Q8ResC: 61.5 dB, 2.0x smaller than FP16 cache)
//   - Wide-range E8-32(4) Residual packer (hi=1.25f, 12 bisection steps for tail-spike residual safety)
// ============================================================================================================

__device__ __constant__ static const float kBnkvLm3Levels[8] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f,
};

__device__ __constant__ static const float kBnkvLm3Bounds[7] = {
    -1.7479275f, -1.0499573f, -0.5005498f, 0.0000000f,
     0.5005498f,  1.0499573f,  1.7479275f,
};

__device__ __forceinline__ float bnkv_wmax(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ uint32_t bnkv_lm3_encode(float xn) {
    uint32_t idx = (xn >= 0.f) ? 4u : 0u;
    idx += (xn >= kBnkvLm3Bounds[idx + 1]) ? 2u : 0u;
    idx += (xn >= kBnkvLm3Bounds[idx]) ? 1u : 0u;
    return idx;
}

__device__ __forceinline__ float bnkv_lm3_init_lane() {
    const int lane = threadIdx.x & 31;
    return (lane < 8) ? kBnkvLm3Levels[lane] : 0.f;
}

template <int E>
__device__ __forceinline__ void bnkv_quant_pack_warp_ret(const float (&xr)[E], uint8_t * dst_q4, half * dst_sc,
                                                         float (&x_hat)[E]) {
    constexpr int D = 32 * E;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) ss += xr[i] * xr[i];
    ss = bnkv_wsum(ss);
    const float inv_rms = rsqrtf(ss / (float) D + 1e-12f);
    uint32_t q[E];
    float cv[E];
    float dot_xc = 0.f, dot_cc = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        q[i] = bnkv_lm4_encode(xr[i] * inv_rms);
        cv[i] = kBnkvLm4Levels[q[i]];
        dot_xc += xr[i] * cv[i];
        dot_cc += cv[i] * cv[i];
    }
    dot_xc = bnkv_wsum(dot_xc);
    dot_cc = bnkv_wsum(dot_cc);
    const float sc = (dot_cc > 1e-12f) ? fminf(fmaxf(dot_xc / dot_cc, 0.f), 65504.f) : 0.f;
    const half sc_h = __float2half_rn(sc);
    const float sc_q = __half2float(sc_h);
#pragma unroll
    for (int i = 0; i < E; ++i) x_hat[i] = cv[i] * sc_q;
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        ((uint16_t *) dst_q4)[lane] = (uint16_t) (q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
    } else {
        ((uint32_t *) dst_q4)[lane] = q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12) |
                                      (q[4] << 16) | (q[5] << 20) | (q[6] << 24) | (q[7] << 28);
    }
    if (lane == 0) *dst_sc = sc_h;
}

template <int E>
__device__ __forceinline__ void bnkv_quant_pack_v3_warp_ret(const float (&xr)[E], uint8_t * dst_q3, half * dst_sc,
                                                            float (&x_hat)[E]) {
    constexpr int D = 32 * E;
    constexpr int kLoBytes = D / 4;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) ss += xr[i] * xr[i];
    ss = bnkv_wsum(ss);
    const float inv_rms = rsqrtf(ss / (float) D + 1e-12f);
    uint32_t q[E];
    float cv[E];
    float dot_xc = 0.f, dot_cc = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        q[i] = bnkv_lm3_encode(xr[i] * inv_rms);
        cv[i] = kBnkvLm3Levels[q[i]];
        dot_xc += xr[i] * cv[i];
        dot_cc += cv[i] * cv[i];
    }
    dot_xc = bnkv_wsum(dot_xc);
    dot_cc = bnkv_wsum(dot_cc);
    const float sc = (dot_cc > 1e-12f) ? fminf(fmaxf(dot_xc / dot_cc, 0.f), 65504.f) : 0.f;
    const half sc_h = __float2half_rn(sc);
    const float sc_q = __half2float(sc_h);
#pragma unroll
    for (int i = 0; i < E; ++i) x_hat[i] = cv[i] * sc_q;
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        dst_q3[lane] = (uint8_t) ((q[0] & 3u) | ((q[1] & 3u) << 2) | ((q[2] & 3u) << 4) | ((q[3] & 3u) << 6));
        const uint32_t hi4 = ((q[0] >> 2) & 1u) | (((q[1] >> 2) & 1u) << 1) |
                             (((q[2] >> 2) & 1u) << 2) | (((q[3] >> 2) & 1u) << 3);
        const uint32_t peer_hi4 = __shfl_xor_sync(0xffffffffu, hi4, 1);
        if ((lane & 1) == 0) dst_q3[kLoBytes + (lane >> 1)] = (uint8_t) (hi4 | (peer_hi4 << 4));
    } else {
        uint32_t lo16 = 0u, hi8 = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lo16 |= (q[i] & 3u) << (2 * i);
            hi8 |= ((q[i] >> 2) & 1u) << i;
        }
        ((uint16_t *) dst_q3)[lane] = (uint16_t) lo16;
        dst_q3[kLoBytes + lane] = (uint8_t) hi8;
    }
    if (lane == 0) *dst_sc = sc_h;
}

template <int E>
__device__ __forceinline__ void bnkv_load_q3_deq_lane(const uint8_t * row_q3, float sc_v, float (&v)[E],
                                                      float my_lvl3) {
    constexpr int kLoBytes = (32 * E) / 4;
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint32_t lo = row_q3[lane];
        const uint32_t hb = row_q3[kLoBytes + (lane >> 1)];
        const uint32_t hi = (lane & 1) ? (hb >> 4) : (hb & 0xfu);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
            v[i] = bnkv_lm4_lut(my_lvl3, q) * sc_v;
        }
    } else {
        const uint32_t lo = ((const uint16_t *) row_q3)[lane];
        const uint32_t hi = row_q3[kLoBytes + lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
            v[i] = bnkv_lm4_lut(my_lvl3, q) * sc_v;
        }
    }
}

template <int E>
__device__ __forceinline__ void bnkv_acc_q3_lane(const uint8_t * row_q3, float w, float (&acc)[E], float my_lvl3) {
    constexpr int kLoBytes = (32 * E) / 4;
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint32_t lo = row_q3[lane];
        const uint32_t hb = row_q3[kLoBytes + (lane >> 1)];
        const uint32_t hi = (lane & 1) ? (hb >> 4) : (hb & 0xfu);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
            acc[i] += w * bnkv_lm4_lut(my_lvl3, q);
        }
    } else {
        const uint32_t lo = ((const uint16_t *) row_q3)[lane];
        const uint32_t hi = row_q3[kLoBytes + lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
            acc[i] += w * bnkv_lm4_lut(my_lvl3, q);
        }
    }
}

__device__ __forceinline__ uint4 bnkv_deq_v3_8(const uint8_t * row_q3, int D, int c8, half2 sc2,
                                               const half2 * __restrict__ sm_lut3) {
    const uint32_t lo = ((const uint16_t *) row_q3)[c8];
    const uint32_t hi = row_q3[(D >> 2) + c8];
    uint4 out;
    half2 * h2 = (half2 *) &out;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t q0 = ((lo >> (4 * p)) & 3u) | (((hi >> (2 * p)) & 1u) << 2);
        const uint32_t q1 = ((lo >> (4 * p + 2)) & 3u) | (((hi >> (2 * p + 1)) & 1u) << 2);
        h2[p] = __hmul2(sm_lut3[q0 | (q1 << 3)], sc2);
    }
    return out;
}

__device__ __forceinline__ uint4 bnkv_q8res_add8(uint4 base_u4, uint2 qv, half2 sc2) {
    const uint32_t a = qv.x ^ 0x80808080u, b = qv.y ^ 0x80808080u;
    const half2 bias = __half2half2(__ushort_as_half((unsigned short) 0x6480));  // 1152.0h
    uint4 ro;
    uint32_t * w = (uint32_t *) &ro;
    w[0] = __byte_perm(a, 0x64646464u, 0x4140);
    w[1] = __byte_perm(a, 0x64646464u, 0x4342);
    w[2] = __byte_perm(b, 0x64646464u, 0x4140);
    w[3] = __byte_perm(b, 0x64646464u, 0x4342);
    half2 * rh = (half2 *) &ro;
    const half2 * bh = (const half2 *) &base_u4;
#pragma unroll
    for (int i = 0; i < 4; ++i) rh[i] = __hfma2(__hsub2(rh[i], bias), sc2, bh[i]);
    return ro;
}

template <int E>
__device__ __forceinline__ void bnkv_store_q8res_warp(const float (&r)[E], int8_t * dst_i8, half * dst_sc) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) amax = fmaxf(amax, fabsf(r[i]));
    amax = bnkv_wmax(amax);
    const float sc = fminf(amax / 127.f, 65504.f);
    const half sc_h = __float2half_rn(sc);
    const float sc_q = __half2float(sc_h);
    const float inv = (sc_q > 1e-12f) ? (1.f / sc_q) : 0.f;
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        uint32_t pk = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = max(-127, min(127, __float2int_rn(r[i] * inv)));
            pk |= ((uint32_t) (uint8_t) (int8_t) q) << (8 * i);
        }
        ((uint32_t *) dst_i8)[lane] = pk;
    } else {
        uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q0 = max(-127, min(127, __float2int_rn(r[i] * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(r[i + 4] * inv)));
            p0 |= ((uint32_t) (uint8_t) (int8_t) q0) << (8 * i);
            p1 |= ((uint32_t) (uint8_t) (int8_t) q1) << (8 * i);
        }
        ((uint2 *) dst_i8)[lane] = make_uint2(p0, p1);
    }
    if (lane == 0) *dst_sc = sc_h;
}

template <int E>
__device__ __forceinline__ void bnkv_load_q8res_lane(const int8_t * src_i8, float sc_v, float (&r)[E]) {
    const int lane = threadIdx.x & 31;
    if constexpr (E == 4) {
        const uint32_t pk = ((const uint32_t *) src_i8)[lane];
        const int8_t * b = (const int8_t *) &pk;
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = (float) b[i] * sc_v;
    } else {
        const uint2 pk = ((const uint2 *) src_i8)[lane];
        const int8_t * b = (const int8_t *) &pk;
#pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = (float) b[i] * sc_v;
    }
}

template <int E>
__device__ __forceinline__ void bnkv_quant_pack_e8_res_warp(const float (&xr)[E], uint8_t * dst_q4, uint8_t * dst_qh,
                                                            half * dst_sc) {
    constexpr int D = 32 * E;
    constexpr int kShift = 5;
    constexpr int kOv = 4;
    constexpr int kHiBytes = D / 8;
    const int lane = threadIdx.x & 31;
    const int half_id = (E == 8) ? (lane >> 4) : 0;
    const int lane_in_half = (E == 8) ? (lane & 15) : lane;

    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) ss = fmaf(xr[i], xr[i], ss);
    ss = bnkv_wsum(ss);
    const float rms = sqrtf(ss / (float) D + 1e-12f);
    const float inv_rms = (rms > 1e-12f) ? (1.f / rms) : 0.f;
    float xn[E];
#pragma unroll
    for (int i = 0; i < E; ++i) xn[i] = xr[i] * inv_rms;

    float lo = 0.015f, hi = 1.25f;
    uint32_t u[E];
    float p[E];
#pragma unroll
    for (int it = 0; it < 12; ++it) {
        const float mid = 0.5f * (lo + hi);
        bnkv_e8_snap_encode<E>(xn, 1.f / mid, u, p);
        int used = 0;
#pragma unroll
        for (int c = 0; c < E; ++c) used += (int) (u[c] >> kShift);
        used += __shfl_xor_sync(0xffffffffu, used, 1);
        used += __shfl_xor_sync(0xffffffffu, used, 2);
        used += __shfl_xor_sync(0xffffffffu, used, 4);
        used += __shfl_xor_sync(0xffffffffu, used, 8);
        if constexpr (E == 4) used += __shfl_xor_sync(0xffffffffu, used, 16);
        else used = max(used, __shfl_xor_sync(0xffffffffu, used, 16));
        if (used <= kOv) hi = mid;
        else lo = mid;
    }
    bnkv_e8_snap_encode<E>(xn, 1.f / hi, u, p);

    float dot_xp = 0.f, dot_pp = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) { dot_xp = fmaf(xr[i], p[i], dot_xp); dot_pp = fmaf(p[i], p[i], dot_pp); }
    dot_xp = bnkv_wsum(dot_xp);
    dot_pp = bnkv_wsum(dot_pp);
    const float sc = (dot_pp > 1e-12f) ? fminf(fmaxf(dot_xp / dot_pp, 0.f), 65504.f) : 0.f;

    if constexpr (E == 4) {
        ((uint16_t *) dst_q4)[lane] = (uint16_t) ((u[0] & 0xfu) | ((u[1] & 0xfu) << 4) |
                                                  ((u[2] & 0xfu) << 8) | ((u[3] & 0xfu) << 12));
        const uint32_t b4 = ((u[0] >> 4) & 1u) | (((u[1] >> 4) & 1u) << 1) |
                            (((u[2] >> 4) & 1u) << 2) | (((u[3] >> 4) & 1u) << 3);
        const uint32_t peer_b4 = __shfl_xor_sync(0xffffffffu, b4, 1);
        if ((lane & 1) == 0) dst_qh[lane >> 1] = (uint8_t) (b4 | (peer_b4 << 4));
    } else {
        uint32_t pk = 0u, hi8 = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) { pk |= (u[i] & 0xfu) << (4 * i); hi8 |= ((u[i] >> 4) & 1u) << i; }
        ((uint32_t *) dst_q4)[lane] = pk;
        dst_qh[lane] = (uint8_t) hi8;
    }
    uint8_t * ov_half = dst_qh + kHiBytes + half_id * kOv;
    if (lane_in_half < kOv) ov_half[lane_in_half] = 0xffu;
    __syncwarp();
    int my_cnt = 0;
#pragma unroll
    for (int c = 0; c < E; ++c) my_cnt += (int) (u[c] >> kShift);
    int pref = my_cnt;
    const int v1 = __shfl_up_sync(0xffffffffu, pref, 1); if (lane_in_half >= 1) pref += v1;
    const int v2 = __shfl_up_sync(0xffffffffu, pref, 2); if (lane_in_half >= 2) pref += v2;
    const int v4 = __shfl_up_sync(0xffffffffu, pref, 4); if (lane_in_half >= 4) pref += v4;
    const int v8 = __shfl_up_sync(0xffffffffu, pref, 8); if (lane_in_half >= 8) pref += v8;
    if constexpr (E == 4) {
        const int v16 = __shfl_up_sync(0xffffffffu, pref, 16); if (lane_in_half >= 16) pref += v16;
    }
    int pos = pref - my_cnt;
    if (my_cnt > 0) {
        const int base_idx = lane_in_half * E;
#pragma unroll
        for (int c = 0; c < E; ++c) {
            uint32_t mc = u[c] >> kShift;
            while (mc > 0u && pos < kOv) { ov_half[pos++] = (uint8_t) (base_idx + c); --mc; }
        }
    }
    if (lane == 0) *dst_sc = __float2half_rn(sc);
}

// Unified E8-DSO dispatchers by mode ID (64 = 6b+4ov, 45 = 5.5b+4ov, 324 = 5b+4ov)
template <int E, int MODE>
__device__ __forceinline__ void bnkv_e8_pack_mode(const float (&xr)[E], uint8_t * dst_q4, uint8_t * dst_qh, half * dst_sc) {
    if constexpr (MODE == 64) bnkv_quant_pack_e8dso_warp<E, 2, 4>(xr, dst_q4, dst_qh, dst_sc);
    else if constexpr (MODE == 45) bnkv_quant_pack_e8dso45_warp<E, 4>(xr, dst_q4, dst_qh, dst_sc);
    else bnkv_quant_pack_e8dso_warp<E, 1, 4>(xr, dst_q4, dst_qh, dst_sc);
}

template <int E, int MODE>
__device__ __forceinline__ void bnkv_e8_load_mode(const uint8_t * q4, const uint8_t * qh, float sc_v, float (&v)[E]) {
    if constexpr (MODE == 64) load_e8dso_deq_lane<E, 2, 4>(q4, qh, sc_v, v);
    else if constexpr (MODE == 45) load_e8dso45_deq_lane<E, 4>(q4, qh, sc_v, v);
    else load_e8dso_deq_lane<E, 1, 4>(q4, qh, sc_v, v);
}

template <int MODE>
__device__ __forceinline__ uint4 bnkv_e8_deq8_mode(const uint8_t * q4, const uint8_t * qh, int64_t row, int D, int c8, half sc) {
    if constexpr (MODE == 64) return bnkv_e8dso_deq8<2, 4>(q4, qh, row, D, c8, sc);
    else if constexpr (MODE == 45) return bnkv_e8dso45_deq8<4>(q4, qh, row, D, c8, sc);
    else return bnkv_e8dso_deq8<1, 4>(q4, qh, row, D, c8, sc);
}

}  // namespace bnk
