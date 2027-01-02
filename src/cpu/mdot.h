// Multi-token AVX2 dot products (decode a weight row once, dot it with up to T activation rows).
#pragma once

#include <cstddef>
#include <cstdint>

namespace bnk {

bool mdot_supported(int ggml_type);
// the window size from which mdot beats ggml's one-token dot for this format (1: always)
int mdot_min_tokens(int ggml_type);
// s[t] = row . y[t] for t < T; y[t] are activation rows in the format's ggml vec_dot type (Q8_K, or Q8_0 for IQ4_NL)
// formats: IQ3_XXS, IQ3_S, IQ2_S, IQ2_XXS, IQ2_XS, IQ4_XS, IQ4_NL, Q5_K, NVFP4, Q8_0 (activations Q8_0)
void mdot(int ggml_type, int n, const void * row, const void * const * y, int T, float * s);

// Separated Q8_0 (SoA / R-layout): contiguous 32-byte aligned int8 quants [0..n) + contiguous fp16 scales at off_d
// for weights, and contiguous int8 quants + pre-converted fp32 scales for activations.
// When s12 != nullptr and (n % 64) == 0 (separated MXFP4 fast path), qs is packed in 2-block pairs
// ([b0_lo|b1_lo], [b0_hi|b1_hi]) so the AVX2 MXFP4 kernel loads 2 blocks (64 weights) per 256-bit load with zero vinserti128.
// Toggle with BNK_SEP_Q8=0 (default on = 1).
bool sep_q8_enabled();
void quantize_sep_q8_0(const float * x, int n, int8_t * qs, float * ds, int32_t * s12 = nullptr);
// Fused AVX2 SwiGLU (+ optional clamp) -> separated Q8_0 quantization (eliminates scalar expf + gu_ round-trip).
void silu_mul_quant_sep_q8_0(const float * gate, const float * up, int n, float sg, float su, float lim,
                             int8_t * qs, float * ds, int32_t * s12 = nullptr);
void mdot_sep_q8_0(int n, const uint8_t * row, size_t off_d, const int8_t * const * aq, const float * const * ad, int T, float * s);

// Separated MXFP4 (SoA / R-layout): contiguous 16-byte aligned nibble blocks [0..n/2) + contiguous E8M0 scale bytes
// at off_e for weights, paired with separated Q8_0 activations (aq, ad, and optional s12 = 12*sum(aq) per 32-block
// for the zero-sign-op bias-12 fast path).
// Toggle with BNK_SEP_MXFP4=0 (default on = 1).
bool sep_mxfp4_enabled();
void mdot_sep_mxfp4(int n, const uint8_t * row, size_t off_e, const int8_t * const * aq, const float * const * ad, int T, float * s,
                    const int32_t * const * as12 = nullptr);
void mdot_sep_mxfp4_2rows(int n, const uint8_t * r0, const uint8_t * r1, size_t off_e,
                          const int8_t * const * aq, const float * const * ad, int T, float * s0, float * s1,
                          const int32_t * const * as12 = nullptr);
void mdot_sep_mxfp4_4rows(int n, const uint8_t * base, size_t rstride, size_t off_e,
                          const int8_t * const * aq, const float * const * ad, const int32_t * const * as12,
                          int T, float * s0, float * s1, float * s2, float * s3);

// Full-precision BF16 weights x FP32 activations (zero Q8 quantization loss; AVX2 multi-token & multi-row).
void mdot_bf16(int n, const uint16_t * row, const float * const * x, int T, float * s);
void mdot_bf16_4rows(int n, const uint16_t * base, size_t row_elems, const float * x, float * s0, float * s1,
                     float * s2, float * s3);

}  // namespace bnk
