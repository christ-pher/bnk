// mma.m8n8k4 (sm_70) helpers shared by the tensor-core GEMV (gemv_r.cu) and the prompt path's expert GEMM
// (moe_tc.cu): int8 -> fp16 conversion, the warp-level product, and a row's sub-block as fp16 A fragments.
#pragma once

#include <cuda_fp16.h>

#include "kernels/quant.cuh"
#include "kernels/rfmt.cuh"

namespace bnk {

// 4 int8 (bytes of w) -> 2 half2, exact: bytes ^ 0x80 under the fp16 exponent of 1024 give 1024 + 128 + q
__device__ __forceinline__ void i8x4_to_h2(uint32_t w, half2 & lo, half2 & hi) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t a = __byte_perm(u, 0x64646464u, 0x5140), b = __byte_perm(u, 0x64646464u, 0x7362);
    const half2 off = __float2half2_rn(1152.f);
    lo = __hsub2(*(const half2 *) &a, off);
    hi = __hsub2(*(const half2 *) &b, off);
}

__device__ __forceinline__ uint32_t h2u(half2 h) { return *(const uint32_t *) &h; }
// fp16 saturates rather than overflow to inf (an outlier activation stays finite)
__device__ __forceinline__ float sat_h(float v) { return fminf(fmaxf(v, -65504.f), 65504.f); }

// c (8x8, f32) += A (8x4, this thread's row: a0 a1) x B (4x8, this thread's column: b0 b1), per quad pair
__device__ __forceinline__ void mma884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// c (8x8, f32) += A (8x4 row-major: a0 a1) x B (4x8 row-major: b0 b1: row = lane&3, cols = (lane>>4)*4 + 0..3)
__device__ __forceinline__ void mma884_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// the weights of an unpacked sub-block as 16 fp16 pairs (d * q - m), for the A fragments. MIN: the unpacker's
// HAS_MIN (R-layout and ggml-layout unpackers of the same format may differ, e.g. Q6_K)
template <bool MIN>
__device__ __forceinline__ void mma_weights_u(const Unpacked & u, uint32_t (&w)[16]) {
    const half2 d0 = __float2half2_rn(u.d0), d1 = __float2half2_rn(u.d1);
    half2 m0 = __float2half2_rn(0.f), m1 = m0;
    if constexpr (MIN) {
        m0 = __float2half2_rn(-u.m0);
        m1 = __float2half2_rn(-u.m1);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        half2 lo, hi;
        i8x4_to_h2((uint32_t) u.w[i], lo, hi);
        if constexpr (MIN) {
            w[2 * i] = h2u(__hfma2(lo, i < 4 ? d0 : d1, i < 4 ? m0 : m1));
            w[2 * i + 1] = h2u(__hfma2(hi, i < 4 ? d0 : d1, i < 4 ? m0 : m1));
        } else {
            w[2 * i] = h2u(__hmul2(lo, i < 4 ? d0 : d1));
            w[2 * i + 1] = h2u(__hmul2(hi, i < 4 ? d0 : d1));
        }
    }
}

// Direct zero-LUT MXFP4 (E2M1 + E8M0) -> 16 FP16 pairs (half2):
// Every 4-bit E2M1 nibble n in [0..15] satisfies ((n & 8) << 12) | ((n & 7) << 9) == E2M1(n) * 2^-14 as an exact
// IEEE-754 FP16 value (including 0.0 and subnormal 0.5*2^-14). Multiplying by 2^(e - 127 + 14) = 2^(e - 113)
// recovers E2M1(n) * 2^(e - 127) with zero LUTs, zero int8 intermediates, and 3.6x fewer instructions.
__device__ __forceinline__ void mma_weights_mxfp4_raw(uint4 q, uint32_t e, uint32_t (&w)[16]) {
    const uint32_t x[4] = {q.x, q.y, q.z, q.w};
    const bool normal = (e >= 99u && e <= 128u);
    const uint32_t dh = normal ? ((e - 98u) << 10) : (e > 128u ? 0x7400u : 0u);   // 2^(e-113) or 2^14 or 0
    const uint32_t dh2 = dh | (dh << 16);
    const half2 d = *(const half2 *) &dh2;
    const uint32_t d_hi_bits = e > 128u ? (e < 143u ? ((e - 112u) << 10) : 0x7bffu) : 0x3c00u;
    const uint32_t d_hi2 = d_hi_bits | (d_hi_bits << 16);
    const half2 d_hi = *(const half2 *) &d_hi2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t u01 = __byte_perm(x[i], 0u, 0x4140u);
        const uint32_t u23 = __byte_perm(x[i], 0u, 0x4342u);
        const uint32_t l0 = ((u01 & 0x00080008u) << 12) | ((u01 & 0x00070007u) << 9);
        const uint32_t l1 = ((u23 & 0x00080008u) << 12) | ((u23 & 0x00070007u) << 9);
        const uint32_t h0 = ((u01 & 0x00800080u) << 8)  | ((u01 & 0x00700070u) << 5);
        const uint32_t h1 = ((u23 & 0x00800080u) << 8)  | ((u23 & 0x00700070u) << 5);
        half2 fl0 = __hmul2(*(const half2 *) &l0, d);
        half2 fl1 = __hmul2(*(const half2 *) &l1, d);
        half2 fh0 = __hmul2(*(const half2 *) &h0, d);
        half2 fh1 = __hmul2(*(const half2 *) &h1, d);
        if (e > 128u) {
            fl0 = __hmul2(fl0, d_hi);
            fl1 = __hmul2(fl1, d_hi);
            fh0 = __hmul2(fh0, d_hi);
            fh1 = __hmul2(fh1, d_hi);
        }
        w[2 * i]     = h2u(fl0);
        w[2 * i + 1] = h2u(fl1);
        w[8 + 2 * i]     = h2u(fh0);
        w[8 + 2 * i + 1] = h2u(fh1);
    }
}

// a row's sub-block sb (R layout, or plain fp16 rows for QT_F16) as A fragments
template <int FMT>
__device__ __forceinline__ void mma_weights(const uint8_t * row, const ROff & o, int sb, uint32_t (&w)[16]) {
    if constexpr (FMT == QT_F16) {
        const uint4 * wp = (const uint4 *) (row + (size_t) sb * 64);
#pragma unroll
        for (int i = 0; i < 4; ++i) ((uint4 *) w)[i] = __ldg(wp + i);
    } else if constexpr (FMT == QT_MXFP4) {
        const uint4 q = __ldg((const uint4 *) (row + o.a + 16 * sb));
        const uint32_t e = (uint32_t) __ldg(row + o.b + sb);
        mma_weights_mxfp4_raw(q, e, w);
    } else if constexpr (FMT == QT_Q8_0) {
        const uint4 a = __ldg((const uint4 *) (row + o.a + 32 * sb));
        const uint4 b = __ldg((const uint4 *) (row + o.a + 32 * sb + 16));
        const half2 d0 = __half2half2(__ldg((const half *) (row + o.b + 2 * sb)));
        const uint32_t ws[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            half2 lo, hi;
            i8x4_to_h2(ws[i], lo, hi);
            w[2 * i] = h2u(__hmul2(lo, d0));
            w[2 * i + 1] = h2u(__hmul2(hi, d0));
        }
    } else {
        Unpacked u;
        RT<FMT>::unpack(row, o, sb, u);
        mma_weights_u<RT<FMT>::HAS_MIN>(u, w);
    }
}


}  // namespace bnk
