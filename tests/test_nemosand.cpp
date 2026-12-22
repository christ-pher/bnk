// tests/test_nemosand.cpp [--gguf-only] [--config-only] [--fixture-dir DIR]
//
// NemoSand sidecar tests. --gguf-only: single-shard and metadata-only GGUF
// opening (GgufModel::open_single / open_metadata) on the tiny fixtures
// written by tests/make_nemosand_fixtures.py into
// <build>/test-fixtures/nemosand/ at build time. --config-only: manifest
// parsing/validation (src/chonk/nemosand_config.*) on the synthetic
// nemosand-manifest*.json fixtures in the same directory.
//
// Fixture dir resolution: --fixture-dir, then $NEMOSAND_FIXTURE_DIR, then
// "build/test-fixtures/nemosand", "test-fixtures/nemosand" (cwd-relative), then
// "<exe dir>/test-fixtures/nemosand".
//
// Cases:
//   open_single(shard 2 of 2) returns shard 2's tensor and bytes, no sibling needed
//   open(shard 1) regression: the normal multi-shard open still loads both shards
//   open_metadata(truncated) returns metadata with data == nullptr and never throws
//   open_single(truncated) throws "tensor out of file bounds"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "chonk/nemosand_config.h"
#include "core/gguf_model.h"

using namespace bnk;
namespace fs = std::filesystem;

static int fails = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++fails;                                                         \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                      \
            printf(__VA_ARGS__);                                             \
            printf("\n");                                                    \
        }                                                                    \
    } while (0)

static bool floats_eq(const uint8_t * data, const std::vector<float> & want) {
    if (!data) return false;
    const float * got = (const float *) data;
    for (size_t i = 0; i < want.size(); ++i)
        if (std::fabs(got[i] - want[i]) > 1e-6f) return false;
    return true;
}

static std::string fixture_dir(const std::string & flag_dir, const char * argv0) {
    std::vector<std::string> cand;
    if (!flag_dir.empty()) cand.push_back(flag_dir);
    if (const char * env = getenv("NEMOSAND_FIXTURE_DIR")) cand.push_back(env);
    cand.push_back("build/test-fixtures/nemosand");
    cand.push_back("test-fixtures/nemosand");
    if (argv0 && argv0[0]) {
        std::error_code ec;
        fs::path exe = fs::absolute(argv0, ec);
        if (!ec) cand.push_back((exe.parent_path() / "test-fixtures" / "nemosand").string());
    }
    for (const auto & c : cand) {
        if (fs::exists(fs::path(c) / "nemosand-tiny-00002-of-00002.gguf")) return c;
    }
    return cand.empty() ? std::string() : cand[0];
}

static int test_gguf_only(const std::string & dir) {
    const std::string shard1 = dir + "/nemosand-tiny-00001-of-00002.gguf";
    const std::string shard2 = dir + "/nemosand-tiny-00002-of-00002.gguf";
    const std::string truncated = dir + "/nemosand-truncated.gguf";
    for (const auto & p : {shard1, shard2, truncated}) {
        if (!fs::exists(p)) {
            printf("FAIL fixture missing: %s (run the build once so make_nemosand_fixtures.py runs, "
                   "or pass --fixture-dir)\n", p.c_str());
            return 1;
        }
    }

    // open_single on shard 2: its tensor and bytes, without shard 1 or any sibling.
    uint64_t single_file_offset = 0;
    {
        GgufModel g;
        g.open_single(shard2);
        const TensorRef * t = g.find("shard2.weight");
        CHECK(t != nullptr, "open_single(shard2): shard2.weight not found");
        CHECK(g.find("shard1.weight") == nullptr,
              "open_single(shard2): shard1.weight must not be present");
        CHECK(g.shard_paths().size() == 1 && g.shard_paths()[0] == shard2,
              "open_single(shard2): shard_paths=%zu, want the single path", g.shard_paths().size());
        if (t) {
            CHECK(t->data != nullptr, "open_single(shard2): data is null");
            CHECK(t->type == GGML_TYPE_F32, "open_single(shard2): type %d, want F32", (int) t->type);
            CHECK(t->ne[0] == 4 && t->ne[1] == 2 && t->ne[2] == 1 && t->ne[3] == 1,
                  "open_single(shard2): ne=[%lld %lld %lld %lld], want [4 2 1 1]",
                  (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
            CHECK(t->n_dims == 2, "open_single(shard2): n_dims=%d, want 2", t->n_dims);
            CHECK(t->nbytes == 8 * sizeof(float), "open_single(shard2): nbytes=%zu, want %zu",
                  t->nbytes, 8 * sizeof(float));
            CHECK(t->shard == 0, "open_single(shard2): shard=%d, want 0 (the only mapping)", t->shard);
            CHECK(t->file_offset > 0, "open_single(shard2): file_offset=%llu, want > 0",
                  (unsigned long long) t->file_offset);
            single_file_offset = t->file_offset;
            CHECK(floats_eq(t->data, {101.f, 102.f, 103.f, 104.f, 105.f, 106.f, 107.f, 108.f}),
                  "open_single(shard2): payload bytes mismatch");
        }
        CHECK(g.get_str("general.architecture") == "bnk-test",
              "open_single(shard2): general.architecture mismatch");
    }

    // open() regression: shard 1 still pulls in its sibling, unchanged.
    {
        GgufModel g;
        g.open(shard1);
        const TensorRef * t1 = g.find("shard1.weight");
        const TensorRef * t2 = g.find("shard2.weight");
        CHECK(t1 != nullptr && t2 != nullptr, "open(shard1): both shard tensors must be found");
        CHECK(g.shard_paths().size() == 2, "open(shard1): shard_paths=%zu, want 2", g.shard_paths().size());
        if (t1 && t2) {
            CHECK(t1->shard == 0 && t2->shard == 1, "open(shard1): shard indices %d/%d, want 0/1",
                  t1->shard, t2->shard);
            CHECK(floats_eq(t1->data, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f}),
                  "open(shard1): shard1 payload mismatch");
            CHECK(floats_eq(t2->data, {101.f, 102.f, 103.f, 104.f, 105.f, 106.f, 107.f, 108.f}),
                  "open(shard1): shard2 payload mismatch");
        }
    }

    // open_metadata on the truncated fixture: metadata filled, data null, no throw.
    {
        GgufModel g;
        g.open_metadata(truncated);
        const TensorRef * t = g.find("truncated.weight");
        CHECK(t != nullptr, "open_metadata(truncated): truncated.weight not found");
        if (t) {
            CHECK(t->data == nullptr, "open_metadata(truncated): data must be null, never mapped");
            CHECK(t->type == GGML_TYPE_F32, "open_metadata(truncated): type %d, want F32", (int) t->type);
            CHECK(t->ne[0] == 4 && t->ne[1] == 2, "open_metadata(truncated): ne=[%lld %lld], want [4 2]",
                  (long long) t->ne[0], (long long) t->ne[1]);
            CHECK(t->nbytes == 8 * sizeof(float), "open_metadata(truncated): nbytes=%zu, want %zu",
                  t->nbytes, 8 * sizeof(float));
            CHECK(t->file_offset > 0, "open_metadata(truncated): file_offset=%llu, want > 0",
                  (unsigned long long) t->file_offset);
            CHECK(g.tensors().size() == 1, "open_metadata(truncated): tensors=%zu, want 1",
                  g.tensors().size());
        }
    }

    // open_metadata on a complete split shard: still null data (payload never validated/mapped).
    {
        GgufModel g;
        g.open_metadata(shard2);
        const TensorRef * t = g.find("shard2.weight");
        CHECK(t != nullptr && t->data == nullptr,
              "open_metadata(shard2): metadata with null data expected");
        if (t)
            CHECK(t->file_offset == single_file_offset,
                  "open_metadata(shard2): file_offset=%llu, want the open_single offset %llu",
                  (unsigned long long) t->file_offset, (unsigned long long) single_file_offset);
    }

    // open_single on the truncated fixture: the existing bounds check must reject it.
    {
        GgufModel g;
        bool threw = false;
        try {
            g.open_single(truncated);
        } catch (const std::exception & e) {
            threw = std::string(e.what()).find("tensor out of file bounds") != std::string::npos;
            CHECK(threw, "open_single(truncated): wrong error: %s", e.what());
        }
        CHECK(threw, "open_single(truncated): must throw 'tensor out of file bounds'");
    }

    return fails;
}

// ---- --config-only: manifest parsing and validation -------------------------
//
// Synthetic shapes (tests/make_nemosand_fixtures.py): E=8, 3 streams,
// ngram=4, heads=8, head_dim=32 -> n_cols=24, row_dim=768, kv 32x768,
// gate 3x8, recipient vocab 20, donor vocab 16, table Q8_0 512 rows at
// row_base 1000.

template <typename F> static bool throws_containing(F && f, const std::string & needle) {
    try {
        f();
    } catch (const std::exception & e) {
        if (std::string(e.what()).find(needle) != std::string::npos) return true;
        printf("FAIL wrong error (want substring '%s'): %s\n", needle.c_str(), e.what());
        return false;
    }
    printf("FAIL expected a throw containing '%s', but nothing was thrown\n", needle.c_str());
    return false;
}

static int test_config_only(const std::string & dir) {
    auto man = [&](const char * name) { return dir + "/" + name; };
    const std::string valid = man("nemosand-manifest.json");
    if (!fs::exists(valid)) {
        printf("FAIL fixture missing: %s (run the build once so make_nemosand_fixtures.py runs)\n", valid.c_str());
        return 1;
    }

    // CLI-over-environment precedence in the resolver.
    CHECK(resolve_nemosand_manifest("cli.json", "env.json") == "cli.json",
          "resolve: CLI must win over environment");
    CHECK(resolve_nemosand_manifest(nullptr, "env.json") == "env.json",
          "resolve: environment used when CLI is absent");
    CHECK(resolve_nemosand_manifest("", "env.json") == "env.json",
          "resolve: empty CLI falls back to environment");
    CHECK(resolve_nemosand_manifest("cli.json", nullptr) == "cli.json", "resolve: CLI alone");
    CHECK(resolve_nemosand_manifest(nullptr, nullptr).empty(), "resolve: neither gives empty");
    CHECK(resolve_nemosand_manifest("", "").empty(), "resolve: both empty gives empty");

    // The valid manifest: every downstream field.
    NemosandConfig cfg;
    bool loaded = true;
    try {
        cfg = load_nemosand_manifest(valid);
    } catch (const std::exception & e) {
        loaded = false;
        CHECK(false, "valid manifest must load: %s", e.what());
    }
    if (loaded) {
        CHECK(cfg.runtime.enabled && cfg.active(), "valid manifest must be active");
        CHECK(cfg.manifest_dir == dir, "manifest_dir=%s want %s", cfg.manifest_dir.c_str(), dir.c_str());
        CHECK(cfg.version == 1 && cfg.layer == 1, "version/layer %d/%d, want 1/1", cfg.version, cfg.layer);
        CHECK(cfg.table.path == dir + "/nemosand-table.gguf", "table.path=%s", cfg.table.path.c_str());
        CHECK(cfg.table.tensor == "blk.1.engram_embed.weight", "table.tensor=%s", cfg.table.tensor.c_str());
        CHECK(cfg.table.row_base == 1000, "table.row_base=%llu", (unsigned long long) cfg.table.row_base);
        CHECK(cfg.table.format == "auto", "table.format=%s", cfg.table.format.c_str());
        CHECK(cfg.hash.metadata_path == dir + "/nemosand-meta.json", "hash.metadata_path=%s",
              cfg.hash.metadata_path.c_str());
        CHECK(cfg.hash.metadata_layer == 1 && cfg.hash.slot == 0, "hash layer/slot %d/%d",
              cfg.hash.metadata_layer, cfg.hash.slot);
        CHECK(cfg.hash.multipliers.size() == 4 && cfg.hash.multipliers[0] == 1001 &&
                  cfg.hash.multipliers[1] == 2002 && cfg.hash.multipliers[2] == 3003 &&
                  cfg.hash.multipliers[3] == 4004,
              "hash.multipliers must be the layer_multipliers_u64 slot-0 slice (not the string decoys)");
        CHECK(cfg.hash.head_offsets.size() == 24 && cfg.hash.head_offsets[0] == 1000 &&
                  cfg.hash.head_offsets[23] == 1230,
              "hash.head_offsets slice wrong (size %zu)", cfg.hash.head_offsets.size());
        CHECK(cfg.hash.head_primes.size() == 24 && cfg.hash.head_primes[0] == 11 && cfg.hash.head_primes[23] == 34,
              "hash.head_primes must come from head_vocab_sizes (size %zu)", cfg.hash.head_primes.size());
        CHECK(cfg.hash.pad_id == 2 && cfg.hash.pad_mapped == 2, "pad %lld/%lld",
              (long long) cfg.hash.pad_id, (long long) cfg.hash.pad_mapped);
        CHECK(cfg.hash.ngram == 4 && cfg.hash.heads == 8 && cfg.hash.head_dim == 32 && cfg.hash.window == 8,
              "hash ngram/heads/head_dim/window %d/%d/%d/%d", cfg.hash.ngram, cfg.hash.heads,
              cfg.hash.head_dim, cfg.hash.window);
        CHECK(cfg.hash.mode == "true" && cfg.hash.shuffle_seed == 42, "hash mode/seed %s/%llu",
              cfg.hash.mode.c_str(), (unsigned long long) cfg.hash.shuffle_seed);
        CHECK(cfg.n_cols == 24 && cfg.row_dim == 768, "derived n_cols/row_dim %d/%d, want 24/768",
              cfg.n_cols, cfg.row_dim);
        CHECK(cfg.tokenizer.recipient_gguf == dir + "/nemosand-recipient.gguf", "recipient_gguf=%s",
              cfg.tokenizer.recipient_gguf.c_str());
        CHECK(cfg.tokenizer.donor_gguf == dir + "/nemosand-donor.gguf", "donor_gguf=%s",
              cfg.tokenizer.donor_gguf.c_str());
        CHECK(cfg.tokenizer.token_map_path == dir + "/nemosand-token-map.bin", "token_map_path=%s",
              cfg.tokenizer.token_map_path.c_str());
        CHECK(cfg.tokenizer.token_map_size == 20 && cfg.tokenizer.token_map_endian == "little",
              "token_map size/endian %lld/%s", (long long) cfg.tokenizer.token_map_size,
              cfg.tokenizer.token_map_endian.c_str());
        CHECK(cfg.tokenizer.bridge_argv.size() == 2 && cfg.tokenizer.bridge_argv[0] == "python3" &&
                  cfg.tokenizer.bridge_argv[1] == dir + "/nemosand-bridge.py",
              "bridge argv must keep argv[0] and resolve the script against the manifest dir");
        CHECK(cfg.adapter.kv_path == dir + "/nemosand-kv.bin" && cfg.adapter.kv_format == "f16" &&
                  cfg.adapter.kv_rows == 32 && cfg.adapter.kv_cols == 768,
              "adapter kv path/format/shape wrong");
        CHECK(cfg.adapter.gate_path == dir + "/nemosand-gate.bin" && cfg.adapter.gate_format == "f32" &&
                  cfg.adapter.gate_rows == 3 && cfg.adapter.gate_cols == 8,
              "adapter gate path/format/shape wrong");
        CHECK(cfg.adapter.endian == "little", "adapter endian=%s", cfg.adapter.endian.c_str());
        CHECK(cfg.runtime.alpha == 0.8 && cfg.runtime.tau == 0.05 && cfg.runtime.smooth_temp == 0.0 &&
                  cfg.runtime.keep == 1.0,
              "runtime alpha/tau/smooth_temp/keep wrong");
        CHECK(std::fabs(cfg.runtime.rms_eps - 1e-5) < 1e-12, "runtime.rms_eps=%g", cfg.runtime.rms_eps);
        CHECK(cfg.runtime.stream_mask[0] == 0.0 && cfg.runtime.stream_mask[1] == 0.0 &&
                  cfg.runtime.stream_mask[2] == 1.0,
              "runtime.stream_mask wrong");
        CHECK(cfg.runtime.think_bridge_mode == 0, "runtime.think_bridge_mode=%d", cfg.runtime.think_bridge_mode);
    }

    // Decimal-string multipliers (no layer_multipliers_u64): same values.
    {
        NemosandConfig c2 = load_nemosand_manifest(man("nemosand-manifest-strings.json"));
        CHECK(c2.hash.multipliers.size() == 4 && c2.hash.multipliers[0] == 1001 &&
                  c2.hash.multipliers[3] == 4004,
              "string multipliers must parse with the u64 range check");
    }

    // Rejections, each pinning the relevant validation.
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-missing.json")); }, "missing"),
          "missing table file must be rejected");
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-badtype.json")); }, "type"),
          "wrong tensor type must be rejected");
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-badshape.json")); }, "shape"),
          "wrong tensor shape must be rejected");
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-fmt.json")); }, "format"),
          "table-format mismatch must be rejected");
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-adapter-shape.json")); }, "kv_rows"),
          "declared adapter-shape mismatch must be rejected");
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-adapter-bytes.json")); }, "bytes"),
          "wrong adapter byte count must be rejected");
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-badrow.json")); }, "row"),
          "invalid row range must be rejected");
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-tokenmap-size.json")); },
                            "token_map"),
          "invalid int64 token-map size must be rejected");
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-tokenmap-range.json")); },
                            "token_map"),
          "token-map entry outside the donor vocabulary must be rejected");
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-meta-layer.json")); }, "ple_layers"),
          "ple_layers[slot] != metadata_layer must be rejected");
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-meta-overflow.json")); },
                            "multiplier"),
          "multiplier string beyond u64 must be rejected");
    // Json numbers are doubles: a numeric entry above 2^53-1 has already been
    // rounded by the parser, so it must be rejected (use string form), while
    // the exact string form of the largest u64 is accepted verbatim. The
    // guard sits in the shared u64 entry parser, so row_base is pinned too.
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-meta-numoverflow.json")); },
                            "string form"),
          "numeric multiplier above 2^53-1 must be rejected with a use-string-form error");
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-rowbase-big.json")); },
                            "string form"),
          "numeric row_base above 2^53-1 must be rejected with a use-string-form error");
    {
        NemosandConfig cmax = load_nemosand_manifest(man("nemosand-manifest-meta-stringmax.json"));
        CHECK(cmax.hash.multipliers.size() == 4 && cmax.hash.multipliers[0] == 18446744073709551615ULL &&
                  cmax.hash.multipliers[1] == 2002,
              "string \"18446744073709551615\" must be accepted exactly");
    }
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-rms.json")); }, "rms_eps"),
          "rms_eps differing from the recipient model must be rejected");
    CHECK(throws_containing([&] { load_nemosand_manifest(man("nemosand-manifest-keep.json")); }, "keep"),
          "keep != 1.0 must be rejected");

    // Recipient-tokenizer agreement with the --model file.
    {
        const std::string recipient = man("nemosand-recipient.gguf");
        const std::string copy = man("nemosand-recipient-copy.gguf");    // identical tokenizer metadata
        const std::string other = man("nemosand-recipient-other.gguf");  // different tokens
        bool same_ok = true, copy_ok = true;
        try {
            load_nemosand_manifest(valid, recipient);
        } catch (const std::exception & e) {
            same_ok = false;
            CHECK(false, "recipient == model must load: %s", e.what());
        }
        try {
            load_nemosand_manifest(valid, copy);
        } catch (const std::exception & e) {
            copy_ok = false;
            CHECK(false, "identical tokenizer metadata must load: %s", e.what());
        }
        CHECK(same_ok && copy_ok, "recipient/model agreement cases");
        CHECK(throws_containing([&] { load_nemosand_manifest(valid, other); }, "tokenizer"),
              "recipient-tokenizer mismatch must be rejected");
    }

    // Disabled / alpha=0: exact no-op. Every referenced file is missing and
    // other runtime fields are deliberately invalid; loading must still
    // succeed and report inactive.
    {
        NemosandConfig off = load_nemosand_manifest(man("nemosand-manifest-disabled.json"));
        CHECK(!off.runtime.enabled && !off.active(), "enabled=false manifest must be inactive");
        NemosandConfig zero = load_nemosand_manifest(man("nemosand-manifest-alpha0.json"));
        CHECK(!zero.runtime.enabled && !zero.active() && zero.runtime.alpha == 0.0,
              "alpha=0 manifest must be inactive");
    }

    return fails;
}

int main(int argc, char ** argv) {
    std::string flag_dir;
    bool gguf_only = argc <= 1, config_only = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gguf-only") gguf_only = true;
        else if (a == "--config-only") config_only = true, gguf_only = false;
        else if (a == "--fixture-dir" && i + 1 < argc) flag_dir = argv[++i];
        else {
            fprintf(stderr, "usage: test_nemosand [--gguf-only] [--config-only] [--fixture-dir DIR]\n");
            return 1;
        }
    }
    const std::string dir = fixture_dir(flag_dir, argv[0]);
    int f = 0;
    if (gguf_only) {
        f += test_gguf_only(dir);
        if (f) printf("nemosand gguf-only: %d FAILURE(S)\n", f);
        else printf("nemosand gguf-only: all OK (fixtures in %s)\n", dir.c_str());
    }
    if (config_only) {
        const int before = fails;
        f += test_config_only(dir);
        if (fails > before) printf("nemosand config-only: %d FAILURE(S)\n", fails - before);
        else printf("nemosand config-only: all OK (fixtures in %s)\n", dir.c_str());
    }
    return f ? 1 : 0;
}
