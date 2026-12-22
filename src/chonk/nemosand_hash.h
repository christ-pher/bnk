// NemoSand donor-ID hashing: the 64-bit XOR/multiply/prime-mod rolling
// N-gram hash (with the optional SplitMix64 shuffled control) that maps a
// window of donor token ids to global PLE table rows.
//
// The native dead rules mirror the llama.cpp patch: a bridge-dead item, an
// empty donor list, or an unmapped newest donor id is dead and carries no
// rows, while a dead older id pads its position and blocks every older
// position. All arithmetic is uint64_t wrapping, exactly as the reference.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "chonk/nemosand_bridge.h"
#include "chonk/nemosand_config.h"

namespace bnk {

struct NemosandHashItem {
    bool dead = true;
    std::vector<uint64_t> rows;  // empty when dead, n_cols rows otherwise
};

// Reads a raw little-endian int64 token map (byte-assembled, little endian).
// Throws when the file is missing or its size is not a multiple of 8.
std::vector<int64_t> load_nemosand_token_map(const std::string & path);

class NemosandHasher {
public:
    // Loads the token map named by an active manifest config and takes the
    // hash slices, mode, seed, and slot from it.
    explicit NemosandHasher(const NemosandConfig & cfg);
    // Takes an already-decoded token map and explicit hash metadata.
    NemosandHasher(std::vector<int64_t> token_map, std::vector<uint64_t> multipliers,
                   std::vector<uint64_t> head_offsets, std::vector<uint64_t> head_primes,
                   int64_t pad_mapped, int ngram, int heads, bool shuffled,
                   uint64_t shuffle_seed = 42, int slot = 0);

    // Hashes one donor item. A dead item has an empty row vector.
    NemosandHashItem operator()(const NemosandDonorItem & item) const;

    int ngram() const { return ngram_; }
    int n_cols() const { return n_cols_; }

private:
    std::vector<int64_t> token_map_;
    std::vector<uint64_t> multipliers_;
    std::vector<uint64_t> head_offsets_;
    std::vector<uint64_t> head_primes_;
    int64_t pad_mapped_ = 0;
    int ngram_ = 0;
    int heads_ = 0;
    int n_cols_ = 0;
    bool shuffled_ = false;
    uint64_t shuffle_seed_ = 42;
    int slot_ = 0;
};

}  // namespace bnk
