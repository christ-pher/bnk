// K/V cache cell formats (kv_mode(), ops.h). The cache stays a half array with kv_row_halves(D) halves per
// (cell, KV head) row; the kernels read 8 consecutive values at a time as 8 halves (kv_load8) and write one value per
// thread, a full warp per 32 consecutive elements (kv_store).
//
//   KV_F16    D halves
//   KV_Q8     D int8 values, then D / 32 fp16 scales (q8_0's blocks of 32: value = q * scale, scale = max |x| / 127)
//   KV_FP8    D FP8 E4M3 values, per-tensor scale 1 (vLLM's --kv-cache-dtype fp8 without calibrated k/v scales)
//   KV_NVFP4  D / 2 bytes of FP4 E2M1 values (two a byte, the lower element in the low nibble), then D / 16 FP8 E4M3
//             block scales, one per 16 values: NVFP4 (value = e2m1 * scale, scale = e4m3(max |x| / 6)), with a
//             per-tensor scale of 1 (vLLM's --kv-cache-dtype nvfp4, the format Qwen4-35B-A3B is said to be trained
//             for). 144 bytes a row of 256 against 512: 3.56x smaller.
//
// The V100 has no FP8 / FP4 conversions: both decode by placing the bits in a half (E4M3 is a half with 4 exponent
// bits and the bias 8 lower: x 2^8; E2M1 one with 2 exponent bits, bias 14 lower: x 2^14) and encode in software.
#pragma once

#include <cstdint>
#include <type_traits>
#include <cuda_fp16.h>

namespace bnk {

enum KvMode : int {
    KV_F16 = 0,
    KV_Q8 = 1,
    KV_FP8 = 2,
    KV_NVFP4 = 3,
    KV_BNKV = 4,    // PR-DREA (default): WHT-4/4 + 16K Q8ResC cache + 3x smaller E8-32(4) host residual
    KV_BNKV6 = 5,   // Zero-host E8-DSO 6+4 (2.51-2.55x VRAM, 0 RAM)
    KV_BNKV5 = 6,   // Zero-host E8-DSO 45/32 (2.84-2.89x VRAM, 0 RAM)
    KV_BNKV3 = 7,   // PR-DREA K4/V3: 4.41-4.49x VRAM + 16K Q8ResC cache + 3x smaller E8-32(4) host residual
    KV_BNKO = 8     // Original DREA (bnko): WHT-4/4 + 32K FP16 cache + 1x FP16 host RAM
};

__host__ __device__ inline bool kv_is_bnkv(int mode) {
    return mode == KV_BNKV || mode == KV_BNKV6 || mode == KV_BNKV5 || mode == KV_BNKV3 || mode == KV_BNKO;
}
__host__ __device__ inline bool kv_is_bnkv6(int mode) { return mode == KV_BNKV6; }
__host__ __device__ inline bool kv_is_bnkv5(int mode) { return mode == KV_BNKV5; }
__host__ __device__ inline bool kv_is_bnkv_zh(int mode) { return mode == KV_BNKV6 || mode == KV_BNKV5; }
__host__ __device__ inline bool kv_is_bnkv_ultra(int mode) { return mode == KV_BNKV || mode == KV_BNKV3; }
__host__ __device__ inline bool kv_is_bnkv_ultra3(int mode) { return mode == KV_BNKV3; }
__host__ __device__ inline bool kv_is_bnko(int mode) { return mode == KV_BNKO; }

__host__ __device__ constexpr int64_t kv_row_halves_of(int mode, int D) {
    return mode == KV_Q8 ? D / 2 + D / 32 : mode == KV_FP8 ? D / 2 : mode == KV_NVFP4 ? D / 4 + D / 32 : D;
}

// 8 int8 values times a scale as 8 halves: q + 128 is the low mantissa byte of 1024 + (q + 128) (high byte 0x64),
// minus 1152 that is q exactly; one rounding, in the multiply
__device__ __forceinline__ uint4 kv_dequant8(uint2 qv, half2 s) {
    const uint32_t a = qv.x ^ 0x80808080u, b = qv.y ^ 0x80808080u;
    const half2 bias = __half2half2(__ushort_as_half((unsigned short) 0x6480));   // 1152
    uint4 o;
    uint32_t * w = (uint32_t *) &o;
    w[0] = __byte_perm(a, 0x64646464u, 0x4140);
    w[1] = __byte_perm(a, 0x64646464u, 0x4342);
    w[2] = __byte_perm(b, 0x64646464u, 0x4140);
    w[3] = __byte_perm(b, 0x64646464u, 0x4342);
    half2 * h = (half2 *) &o;
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __hmul2(__hsub2(h[i], bias), s);
    return o;
}

// two E4M3 bytes in the low byte of each 16-bit lane -> the half bits of value / 256 (exact, subnormals included)
__device__ __forceinline__ uint32_t kv_e4m3x2_bits(uint32_t t) {
    return ((t & 0x007f007fu) << 7) | ((t & 0x00800080u) << 8);
}
__device__ __forceinline__ float kv_e4m3_to_float(uint32_t b) {
    return __half2float(__ushort_as_half((unsigned short) (((b & 0x7fu) << 7) | ((b & 0x80u) << 8)))) * 256.f;
}

// 8 E4M3 values (scale 1) as 8 halves
__device__ __forceinline__ uint4 kv_dequant_fp8(uint2 qv) {
    const half2 k256 = __half2half2(__float2half(256.f));
    uint4 o;
    uint32_t * w = (uint32_t *) &o;
    w[0] = kv_e4m3x2_bits(__byte_perm(qv.x, 0, 0x4140));
    w[1] = kv_e4m3x2_bits(__byte_perm(qv.x, 0, 0x4342));
    w[2] = kv_e4m3x2_bits(__byte_perm(qv.y, 0, 0x4140));
    w[3] = kv_e4m3x2_bits(__byte_perm(qv.y, 0, 0x4342));
    half2 * h = (half2 *) &o;
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __hmul2(h[i], k256);
    return o;
}

// 8 E2M1 values (one 32-bit word, element j in nibble j) times their block scale as 8 halves
__device__ __forceinline__ uint4 kv_dequant_fp4(uint32_t a, half2 s) {
    const half2 k2_14 = __half2half2(__float2half(16384.f));
    uint4 o;
    uint32_t * w = (uint32_t *) &o;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t byte = (a >> (8 * i)) & 0xffu;
        const uint32_t u = (byte & 0xfu) | ((byte & 0xf0u) << 12);   // the nibbles in the two 16-bit lanes
        w[i] = ((u & 0x00070007u) << 9) | ((u & 0x00080008u) << 12);
    }
    half2 * h = (half2 *) &o;
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __hmul2(__hmul2(h[i], k2_14), s);
    return o;
}

template <int M>
__device__ __forceinline__ uint4 kv_load8(const half * c, int64_t row, int D, int d8) {
    if constexpr (M == KV_F16) {
        return *(const uint4 *) (c + row * D + d8);
    } else if constexpr (M == KV_Q8) {
        const int8_t * r = (const int8_t *) (c + row * (D / 2 + D / 32));
        return kv_dequant8(*(const uint2 *) (r + d8), __half2half2(((const half *) (r + D))[d8 >> 5]));
    } else if constexpr (M == KV_FP8) {
        const uint8_t * r = (const uint8_t *) (c + row * (D / 2));
        return kv_dequant_fp8(*(const uint2 *) (r + d8));
    } else {
        const uint8_t * r = (const uint8_t *) (c + row * (D / 4 + D / 32));
        const half s = __float2half(kv_e4m3_to_float(r[D / 2 + (d8 >> 4)]));
        return kv_dequant_fp4(*(const uint32_t *) (r + d8 / 2), __half2half2(s));
    }
}

// E4M3 code of x (round to nearest even, saturating at 448; no NaN)
__device__ __forceinline__ uint32_t kv_float_to_e4m3(float x) {
    const uint32_t sign = x < 0.f ? 0x80u : 0u;
    const float a = fminf(fabsf(x), 448.f);
    uint32_t code;
    if (a < 0.015625f) {                                 // subnormal: m x 2^-9
        code = (uint32_t) __float2int_rn(a * 512.f);     // 0..8 (8 = the smallest normal, 0x08)
    } else {
        int e;
        const float m = frexpf(a, &e);                   // a = m 2^e, m in [0.5, 1)
        int q = __float2int_rn((m * 2.f - 1.f) * 8.f);   // 3 mantissa bits
        int E = e - 1 + 7;
        if (q == 8) { q = 0; ++E; }
        code = (uint32_t) (E << 3 | q);
        if (code > 0x7eu) code = 0x7eu;
    }
    return code ? sign | code : 0u;
}

// E2M1 code of x (the grid 0, 0.5, 1, 1.5, 2, 3, 4, 6; round to nearest, ties to the even code)
__device__ __forceinline__ uint32_t kv_float_to_e2m1(float x) {
    const float a = fabsf(x);
    const uint32_t m = a <= 0.25f ? 0u : a < 0.75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u
                     : a <= 2.5f ? 4u : a < 3.5f ? 5u : a <= 5.f ? 6u : 7u;
    return (x < 0.f && m ? 8u : 0u) | m;
}

// value x of element i of a row (row-major cache index row): written by one full warp per 32 elements (i % 32 ==
// lane), as attn_prep's blocks of D threads do
template <int M>
__device__ __forceinline__ void kv_store(half * c, int64_t row, int D, int i, float x) {
    if constexpr (M == KV_F16) {
        c[row * D + i] = __float2half(x);
    } else if constexpr (M == KV_Q8) {
        float a = fabsf(x);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
        const float s = a / 127.f;
        int8_t * r = (int8_t *) (c + row * (D / 2 + D / 32));
        r[i] = (int8_t) __float2int_rn(s > 0.f ? x / s : 0.f);
        if ((i & 31) == 0) ((half *) (r + D))[i >> 5] = __float2half(s);
    } else if constexpr (M == KV_FP8) {
        uint8_t * r = (uint8_t *) (c + row * (D / 2));
        r[i] = (uint8_t) kv_float_to_e4m3(x);
    } else {
        // the block of 16 (half a warp): its max, the E4M3 scale, then each value over the decoded scale
        float a = fabsf(x);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
        const uint32_t sc = kv_float_to_e4m3(a / 6.f);
        const float s = kv_e4m3_to_float(sc);
        const uint32_t q = s > 0.f ? kv_float_to_e2m1(x / s) : 0u;
        const uint32_t hi = __shfl_down_sync(0xffffffff, q, 1);
        uint8_t * r = (uint8_t *) (c + row * (D / 4 + D / 32));
        if ((i & 1) == 0) r[i / 2] = (uint8_t) (q | hi << 4);
        if ((i & 15) == 0) r[D / 2 + (i >> 4)] = (uint8_t) sc;
    }
}

// launches f(std::integral_constant<int, mode>{}) for the process-wide mode (ops.h kv_mode())
template <class F>
inline void kv_dispatch(int mode, F && f) {
    switch (mode) {
        case KV_Q8: f(std::integral_constant<int, KV_Q8>{}); break;
        case KV_FP8: f(std::integral_constant<int, KV_FP8>{}); break;
        case KV_NVFP4: f(std::integral_constant<int, KV_NVFP4>{}); break;
        default: f(std::integral_constant<int, KV_F16>{}); break;
    }
}

}  // namespace bnk
