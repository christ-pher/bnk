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
// Toggle with BNK_SEP_Q8=0 (default on = 1).
bool sep_q8_enabled();
void quantize_sep_q8_0(const float * x, int n, int8_t * qs, float * ds);
void mdot_sep_q8_0(int n, const uint8_t * row, size_t off_d, const int8_t * const * aq, const float * const * ad, int T, float * s);

}  // namespace bnk
