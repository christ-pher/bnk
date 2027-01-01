// Multimodal rotary positions (interleaved M-RoPE, Qwen3-VL): every cell has a time, row and column position;
// rotary pair p takes the time position when p % 3 == 0, the row when 1, the column when 2 (each while p is
// under 3x its section's size, the time position past that). Text cells have all three equal; an image's cells
// share its first position as time and add their row / column in the merged grid (docs/VISION.md).
#pragma once

#include <cstdint>

namespace bnk {

struct MRope {
    const int32_t * pos = nullptr;   // device, [cells][3] (time, row, column); nullptr: the cell index itself
    int sec[3] = {0, 0, 0};          // rotary pairs per section (rope.dimension_sections)
    const float * inv_freq = nullptr; // optional device [n_rot/2] YaRN inverse frequencies (nullptr = standard)
    float attn_scale = 1.f;          // YaRN attention_scaling applied to cos/sin on rotary dims
};

#ifdef __CUDACC__
__device__ __forceinline__ float mrope_pos(const MRope & m, int cell, int pair) {
    if (!m.pos) return (float) cell;
    const int s = pair % 3;
    const int which = pair < 3 * m.sec[s] ? s : 0;
    return (float) m.pos[(int64_t) cell * 3 + which];
}

__device__ __forceinline__ void mrope_sincos(const MRope & m, int cell, int pair, int n_rot, float base, float & sn,
                                             float & cs) {
    const float p = mrope_pos(m, cell, pair);
    if (m.inv_freq) {
        const double th = fmod((double) p * (double) m.inv_freq[pair], 6.283185307179586);
        sincosf((float) th, &sn, &cs);
        sn *= m.attn_scale;
        cs *= m.attn_scale;
    } else {
        const float theta = p * powf(base, -2.f * pair / n_rot);
        sincosf(theta, &sn, &cs);
    }
}
#endif

}  // namespace bnk
