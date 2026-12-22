#include "chonk/nemosand_hash.h"

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace bnk {
namespace {

[[noreturn]] void fail(const std::string & msg) { throw std::runtime_error("nemosand hash: " + msg); }

// The reference SplitMix64 bucket scrambler: it permutes the row within its
// bucket so the shuffled control keeps the same buckets but loses the true
// row assignment. The 24 in the salt is the reference constant.
uint64_t shuffle_in_bucket(uint64_t row_id, uint64_t offset, uint64_t prime, uint64_t seed, int slot,
                           int col) {
    const uint64_t r = row_id - offset;
    const uint64_t salt = seed * 64ULL + (uint64_t) slot * 24ULL + (uint64_t) col + 1ULL;
    uint64_t x = r + 0x9E3779B97F4A7C15ULL * salt;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return offset + (x % prime);
}

std::vector<int64_t> config_token_map(const NemosandConfig & cfg) {
    if (!cfg.active())
        fail("config is not enabled (runtime.enabled=false or alpha=0); no token map is loaded");
    std::vector<int64_t> map = load_nemosand_token_map(cfg.tokenizer.token_map_path);
    if (cfg.tokenizer.token_map_size > 0 && (int64_t) map.size() != cfg.tokenizer.token_map_size)
        fail("token_map size " + std::to_string(map.size()) + " does not match token_map_size=" +
             std::to_string(cfg.tokenizer.token_map_size) + " in " + cfg.tokenizer.token_map_path);
    if (cfg.donor_vocab > 0) {
        for (size_t i = 0; i < map.size(); ++i) {
            if (map[i] != -1 && (map[i] < 0 || map[i] >= cfg.donor_vocab))
                fail("token_map entry " + std::to_string(i) + "=" + std::to_string(map[i]) +
                     " is neither -1 nor within the donor vocabulary (" +
                     std::to_string(cfg.donor_vocab) + ")");
        }
    }
    return map;
}

bool config_shuffled(const NemosandConfig & cfg) {
    if (cfg.hash.mode == "true") return false;
    if (cfg.hash.mode == "shuffled") return true;
    fail("hash.mode must be 'true' or 'shuffled', got '" + cfg.hash.mode + "'");
}

}  // namespace

std::vector<int64_t> load_nemosand_token_map(const std::string & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) fail("cannot open token_map file: " + path);
    const std::streamoff size = in.tellg();
    if (size < 0) fail("cannot stat token_map file: " + path);
    if (size % 8 != 0)
        fail("token_map file size " + std::to_string((long long) size) +
             " is not a multiple of 8 bytes: " + path);
    in.seekg(0);
    std::vector<uint8_t> bytes((size_t) size);
    if (size > 0 && !in.read((char *) bytes.data(), (std::streamsize) size))
        fail("cannot read token_map file: " + path);
    std::vector<int64_t> out(bytes.size() / 8);
    for (size_t i = 0; i < out.size(); ++i) {
        uint64_t u = 0;
        for (int b = 0; b < 8; ++b) u |= (uint64_t) bytes[i * 8 + b] << (8 * b);  // little endian
        out[i] = (int64_t) u;
    }
    return out;
}

NemosandHasher::NemosandHasher(std::vector<int64_t> token_map, std::vector<uint64_t> multipliers,
                               std::vector<uint64_t> head_offsets, std::vector<uint64_t> head_primes,
                               int64_t pad_mapped, int ngram, int heads, bool shuffled,
                               uint64_t shuffle_seed, int slot)
    : token_map_(std::move(token_map)),
      multipliers_(std::move(multipliers)),
      head_offsets_(std::move(head_offsets)),
      head_primes_(std::move(head_primes)),
      pad_mapped_(pad_mapped),
      ngram_(ngram),
      heads_(heads),
      shuffled_(shuffled),
      shuffle_seed_(shuffle_seed),
      slot_(slot) {
    if (ngram_ < 2) fail("ngram must be at least 2, got " + std::to_string(ngram_));
    if (heads_ < 1) fail("heads must be at least 1, got " + std::to_string(heads_));
    const __int128 cols = (__int128) (ngram_ - 1) * heads_;
    if (cols < 1 || cols > std::numeric_limits<int>::max()) fail("derived n_cols out of range");
    n_cols_ = (int) cols;
    if ((int64_t) multipliers_.size() != ngram_)
        fail("expected " + std::to_string(ngram_) + " multipliers, got " +
             std::to_string(multipliers_.size()));
    if ((int64_t) head_offsets_.size() != n_cols_ || (int64_t) head_primes_.size() != n_cols_)
        fail("expected " + std::to_string(n_cols_) + " head offsets/primes, got " +
             std::to_string(head_offsets_.size()) + "/" + std::to_string(head_primes_.size()));
    for (int j = 0; j < n_cols_; ++j)
        if (head_primes_[(size_t) j] < 1)
            fail("head prime must be positive at head " + std::to_string(j));
    if (pad_mapped_ < 0) fail("pad_mapped must be nonnegative");
    if (slot_ < 0) fail("slot must be nonnegative");
    for (size_t i = 0; i < token_map_.size(); ++i)
        if (token_map_[i] < -1)
            fail("token_map entry " + std::to_string(i) + "=" + std::to_string(token_map_[i]) +
                 " is invalid (only -1 or a nonnegative mapped id is allowed)");
}

NemosandHasher::NemosandHasher(const NemosandConfig & cfg)
    : NemosandHasher(config_token_map(cfg), cfg.hash.multipliers, cfg.hash.head_offsets,
                     cfg.hash.head_primes, cfg.hash.pad_mapped, cfg.hash.ngram, cfg.hash.heads,
                     config_shuffled(cfg), cfg.hash.shuffle_seed, cfg.hash.slot) {
    if (cfg.hash.pad_id >= 0 && cfg.hash.pad_id < (int64_t) token_map_.size() &&
        token_map_[(size_t) cfg.hash.pad_id] != cfg.hash.pad_mapped)
        fail("token_map[pad_id]=" + std::to_string(token_map_[(size_t) cfg.hash.pad_id]) +
             " != hash.pad_mapped=" + std::to_string(cfg.hash.pad_mapped));
}

NemosandHashItem NemosandHasher::operator()(const NemosandDonorItem & item) const {
    NemosandHashItem out;  // dead with no rows until the current token proves alive
    if (item.dead || item.donor.empty()) return out;

    auto canonical = [&](int32_t tid) -> int64_t {
        if (tid < 0 || (size_t) tid >= token_map_.size()) return -1;
        const int64_t v = token_map_[(size_t) tid];
        return v < 0 ? -1 : v;
    };

    const int64_t n_ds = (int64_t) item.donor.size();
    const int64_t c0 = canonical(item.donor.back());
    if (c0 < 0) return out;  // unmapped current token: dead, never a phantom pad n-gram

    std::vector<uint64_t> toks((size_t) ngram_);
    toks[0] = (uint64_t) c0;
    bool blocked = false;
    for (int shift = 1; shift < ngram_; ++shift) {
        const int64_t idx = n_ds - 1 - shift;
        const int64_t c = idx < 0 ? -1 : canonical(item.donor[(size_t) idx]);
        blocked = blocked || (c < 0);
        toks[(size_t) shift] = blocked ? (uint64_t) pad_mapped_ : (uint64_t) c;
    }

    out.rows.assign((size_t) n_cols_, 0);
    uint64_t rolling = toks[0] * multipliers_[0];
    for (int order = 1; order < ngram_; ++order) {
        rolling ^= toks[(size_t) order] * multipliers_[(size_t) order];
        for (int h = 0; h < heads_; ++h) {
            const int col = (order - 1) * heads_ + h;
            const uint64_t prime = head_primes_[(size_t) col];
            const uint64_t offset = head_offsets_[(size_t) col];
            uint64_t rid = (rolling % prime) + offset;
            if (shuffled_) rid = shuffle_in_bucket(rid, offset, prime, shuffle_seed_, slot_, col);
            out.rows[(size_t) col] = rid;
        }
    }
    out.dead = false;
    return out;
}

}  // namespace bnk
