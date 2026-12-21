#pragma once
#include <cstddef>
#include <cstdlib>

namespace bnk {
// Dense MQA reads a contiguous half prefix. All subsequent rows and all
// indexer rows store D signed bytes followed by D/32 half scales.
constexpr int kChonkDensePrefix = 2048;
inline bool chonk_q8() {
    static const bool enabled = std::getenv("BNK_CHONK_Q8") && std::atoi(std::getenv("BNK_CHONK_Q8")) == 1;
    return enabled;
}

inline size_t chonk_cache_bytes(size_t n, int d) {
    if (!chonk_q8()) return n * d * 2;
    const size_t dense = d == 256 ? (n < kChonkDensePrefix ? n : kChonkDensePrefix) : 0;
    return dense * d * 2 + (n - dense) * (d / 32 * 34);
}
}  // namespace bnk
