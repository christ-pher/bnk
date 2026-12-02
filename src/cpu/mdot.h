// Multi-token AVX2 dot products (decode a weight row once, dot it with up to T activation rows).
#pragma once

namespace bnk {

bool mdot_supported(int ggml_type);
// the window size from which mdot beats ggml's one-token dot for this format (1: always)
int mdot_min_tokens(int ggml_type);
// s[t] = row . y[t] for t < T; y[t] are activation rows in the format's ggml vec_dot type (Q8_K, or Q8_0 for IQ4_NL)
// formats: IQ3_XXS, IQ3_S, IQ2_S, IQ2_XXS, IQ2_XS, IQ4_XS, IQ4_NL, Q5_K, NVFP4, Q8_0 (activations Q8_0)
void mdot(int ggml_type, int n, const void * row, const void * const * y, int T, float * s);

}  // namespace bnk
