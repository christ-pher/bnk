// NemoSand PLE sidecar configuration: the version-1 JSON manifest, its hash
// metadata file, and CLI/environment resolution (docs/superpowers/specs/
// 2026-12-22-nemosand-ple-design.md).
//
// load_nemosand_manifest parses runtime.enabled/runtime.alpha first: when
// either disables the sidecar it returns an inactive config without opening
// or validating any referenced artifact. When active it stats every
// referenced file, validates the table tensor, hash buckets, token map and
// adapters against recipient-derived shapes, and fills every field below.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bnk {

struct NemosandConfig {
    std::string manifest_path;
    std::string manifest_dir;  // relative artifact paths resolve against this
    int version = 0;
    int layer = 0;

    struct Table {
        std::string path;    // resolved against manifest_dir
        std::string tensor;  // e.g. "blk.1.engram_embed.weight"
        uint64_t row_base = 0;  // global row represented by tensor row zero
        std::string format;  // "auto", "mxfp4" or "q8_0"
    } table;

    struct Hash {
        std::string metadata_path;  // resolved against manifest_dir
        int metadata_layer = 0;
        int slot = 0;
        std::vector<uint64_t> multipliers;   // [ngram], sliced for slot
        std::vector<uint64_t> head_offsets;  // [n_cols], sliced for slot
        std::vector<uint64_t> head_primes;   // [n_cols] bucket sizes (head_vocab_sizes)
        int64_t pad_id = 0;
        int64_t pad_mapped = 0;
        int ngram = 0;
        int heads = 0;
        int head_dim = 0;
        int window = 0;
        std::string mode;  // "true" or "shuffled"
        uint64_t shuffle_seed = 0;
    } hash;

    int n_cols = 0;    // derived: (ngram - 1) * heads
    int row_dim = 0;   // derived: n_cols * head_dim

    struct Tokenizer {
        std::string recipient_gguf;  // resolved against manifest_dir
        std::string donor_gguf;      // resolved against manifest_dir
        std::string token_map_path;  // resolved against manifest_dir
        int64_t token_map_size = 0;
        std::string token_map_endian;
        std::vector<std::string> bridge_argv;  // argv[0] via PATH; the rest resolved
    } tokenizer;

    struct Adapter {
        std::string kv_path;  // resolved against manifest_dir
        std::string kv_format;
        int64_t kv_rows = 0;
        int64_t kv_cols = 0;
        std::string gate_path;  // resolved against manifest_dir
        std::string gate_format;
        int64_t gate_rows = 0;
        int64_t gate_cols = 0;
        std::string endian;
    } adapter;

    struct Runtime {
        bool enabled = false;  // effective: false also when alpha == 0
        double alpha = 0;
        double tau = 0;
        double smooth_temp = 0;
        double keep = 0;
        double rms_eps = 0;  // the validated recipient-model value
        double stream_mask[3] = {0, 0, 0};
        int think_bridge_mode = 0;
    } runtime;

    // Recipient-derived dimensions the manifest shapes were validated against.
    int hidden_dim = 0;  // E: nemochonk.embedding_length
    int streams = 0;     // nemochonk.wide.streams (3 in this spike)
    int64_t recipient_vocab = 0;
    int64_t donor_vocab = 0;

    bool active() const { return runtime.enabled; }
};

// The manifest named by the CLI flag if set, else by the environment, else "".
std::string resolve_nemosand_manifest(const char * cli, const char * env);

// Loads and fully validates the manifest at `path`. `model_path` (the --model
// file, when known) supplies the recipient shapes and must either be the
// manifest's recipient_gguf or carry identical tokenizer metadata.
NemosandConfig load_nemosand_manifest(const std::string & path);
NemosandConfig load_nemosand_manifest(const std::string & path, const std::string & model_path);

}  // namespace bnk
