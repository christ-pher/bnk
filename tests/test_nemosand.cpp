// tests/test_nemosand.cpp [--gguf-only] [--config-only] [--hash-only]
//     [--bridge-only] [--sidecar-only] [--engine-only] [--fixture-dir DIR]
//
// NemoSand sidecar tests. --gguf-only: single-shard and metadata-only GGUF
// opening (GgufModel::open_single / open_metadata) on the tiny fixtures
// written by tests/make_nemosand_fixtures.py into
// <build>/test-fixtures/nemosand/ at build time. --config-only: manifest
// parsing/validation (src/chonk/nemosand_config.*) on the synthetic
// nemosand-manifest*.json fixtures in the same directory. --hash-only: the
// donor-ID hasher (src/chonk/nemosand_hash.*) against the synthetic vectors
// in tests/fixtures/nemosand_hash_vectors.json. --bridge-only: recipient
// context construction and the persistent bridge process protocol
// (src/chonk/nemosand_bridge.*) against small fake bridge scripts. --sidecar-only: the
// table/adapter loader, gather/dequantize/scatter, and the CUDA gate
// (src/chonk/nemosand_sidecar.*, src/chonk/nemosand_ops.cu) on tiny synthetic
// Q8_0 and MXFP4 GGUF tables written into a temp dir by this test. --engine-only:
// the ChonkEngine insertion hook ordering (flush_write -> sidecar -> block), window
// preparation (single + batched multi-slot, image placeholders, rollback/replay,
// checkpoint and park/restore), and the load-option validation, on an unloaded
// engine with a seam-installed synthetic sidecar stack (no model weights).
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
#include <cerrno>
#include <csignal>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <unistd.h>

#include "chonk/chonk_engine.h"
#include "chonk/nemosand_bridge.h"
#include "chonk/nemosand_config.h"
#include "chonk/nemosand_hash.h"
#include "chonk/nemosand_sidecar.h"
#include "core/gguf_model.h"
#include "engine/generate.h"
#include "kernels/gemv.h"
#include "server/json.h"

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

    // Reused object: a second open_metadata must return only the new file's
    // tensors (prior ctx_/tensors_/maps_ state must not leak into the result).
    {
        GgufModel g;
        g.open_metadata(truncated);
        CHECK(g.find("truncated.weight") != nullptr && g.tensors().size() == 1,
              "reused open_metadata: first open must yield truncated.weight only");
        g.open_metadata(shard2);
        const TensorRef * t = g.find("shard2.weight");
        CHECK(t != nullptr && t->data == nullptr,
              "reused open_metadata: second open must yield shard2.weight metadata");
        CHECK(g.find("truncated.weight") == nullptr,
              "reused open_metadata: tensors from the previous file must not survive a reopen");
        CHECK(g.tensors().size() == 1 && g.tensors()[0].name == "shard2.weight",
              "reused open_metadata: tensors=%zu, want only shard2.weight", g.tensors().size());
        if (t)
            CHECK(t->file_offset == single_file_offset,
                  "reused open_metadata: file_offset=%llu, want the open_single offset %llu",
                  (unsigned long long) t->file_offset, (unsigned long long) single_file_offset);
    }
    {
        GgufModel g;
        g.open_single(shard2);
        g.open_metadata(truncated);
        const TensorRef * t = g.find("truncated.weight");
        CHECK(t != nullptr && t->data == nullptr,
              "reused open_single->open_metadata: must yield truncated.weight metadata");
        CHECK(g.find("shard2.weight") == nullptr && g.tensors().size() == 1,
              "reused open_single->open_metadata: shard2 tensors/mappings must not survive");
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

    // Malformed version/layer numerals must never reach an unchecked cast to
    // int before the disabled check. On an active manifest they fail cleanly
    // at the req_int checks below; on a disabled manifest the field is simply
    // not assigned (0), preserving the exact no-op behavior.
    {
        const fs::path tdir =
            fs::temp_directory_path() / ("nemosand-config-test-" + std::to_string((long long) getpid()));
        std::error_code ec;
        fs::create_directories(tdir, ec);
        auto bad_manifest = [&](const char * name, const std::string & text) {
            const fs::path p = tdir / name;
            std::ofstream out(p, std::ios::binary);
            out << text;
            out.close();
            return p.string();
        };
        const std::string off_tail = ", \"runtime\": {\"enabled\": false, \"alpha\": 0.8}}";
        const std::string on_tail = ", \"runtime\": {\"enabled\": true, \"alpha\": 0.8}}";
        // Active: malformed numerals fail cleanly (a throw, never UB).
        CHECK(throws_containing(
                  [&] { load_nemosand_manifest(bad_manifest("v-range-on.json", "{\"version\": 2147483648, \"layer\": 1" + on_tail)); },
                  "version"),
              "config: active version above INT_MAX must fail cleanly instead of an unchecked cast");
        CHECK(throws_containing(
                  [&] { load_nemosand_manifest(bad_manifest("v-huge-on.json", "{\"version\": 1e20, \"layer\": 1" + on_tail)); },
                  "version"),
              "config: active huge finite version must fail cleanly instead of an unchecked cast");
        CHECK(throws_containing(
                  [&] { load_nemosand_manifest(bad_manifest("l-frac-on.json", "{\"version\": 1, \"layer\": 1.5" + on_tail)); },
                  "layer"),
              "config: active fractional layer must fail cleanly instead of an unchecked cast");
        CHECK(throws_containing(
                  [&] { load_nemosand_manifest(bad_manifest("l-range-on.json", "{\"version\": 1, \"layer\": -2147483649" + on_tail)); },
                  "layer"),
              "config: active layer below INT_MIN must fail cleanly instead of an unchecked cast");
        // Disabled: the malformed field is not assigned (0, not the garbage an
        // unchecked cast would produce), and loading stays an inactive no-op.
        auto disabled_cfg = [&](const char * name, const std::string & text) {
            NemosandConfig c;
            bool ok = true;
            try {
                c = load_nemosand_manifest(bad_manifest(name, text));
            } catch (const std::exception & e) {
                ok = false;
                CHECK(false, "config: a disabled manifest with a malformed numeral must still load: %s", e.what());
            }
            CHECK(ok && !c.active(), "config: disabled manifest with a malformed numeral must be inactive");
            return c;
        };
        {
            const NemosandConfig c =
                disabled_cfg("v-range-off.json", "{\"version\": 2147483648, \"layer\": 1" + off_tail);
            CHECK(c.version == 0 && c.layer == 1,
                  "config: version above INT_MAX must not be assigned on a disabled manifest (got %d)", c.version);
        }
        {
            const NemosandConfig c =
                disabled_cfg("v-huge-off.json", "{\"version\": 1e20, \"layer\": 1" + off_tail);
            CHECK(c.version == 0 && c.layer == 1,
                  "config: a huge finite version must not be assigned on a disabled manifest (got %d)", c.version);
        }
        {
            const NemosandConfig c =
                disabled_cfg("l-frac-off.json", "{\"version\": 1, \"layer\": 1.5" + off_tail);
            CHECK(c.version == 1 && c.layer == 0,
                  "config: a fractional layer must not be assigned on a disabled manifest (got %d)", c.layer);
        }
        {
            const NemosandConfig c =
                disabled_cfg("l-range-off.json", "{\"version\": 1, \"layer\": -2147483649" + off_tail);
            CHECK(c.version == 1 && c.layer == 0,
                  "config: layer below INT_MIN must not be assigned on a disabled manifest (got %d)", c.layer);
        }
        {
            NemosandConfig off;
            bool ok = true;
            try {
                off = load_nemosand_manifest(
                    bad_manifest("v-ok.json", "{\"version\": 1, \"layer\": 1" + off_tail));
            } catch (const std::exception & e) {
                ok = false;
                CHECK(false, "config: a valid disabled manifest must still load: %s", e.what());
            }
            CHECK(ok && !off.active() && off.version == 1 && off.layer == 1,
                  "config: valid disabled manifest must remain an inactive no-op with version/layer preserved");
        }
        fs::remove_all(tdir, ec);
    }

    return fails;
}

// ---- --hash-only: donor-ID hashing against the synthetic vectors ----------
//
// tests/fixtures/nemosand_hash_vectors.json: token_map[i]=i for
// 0<=i<129280, donor ids [101,205,309,412], pad_mapped=2, and the actual
// layer-1 slot-0 multipliers/offsets/primes from ds41_engram_meta.json. All
// 24 expected rows are asserted, for both hash modes.

static std::string read_file_text(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static std::vector<uint64_t> json_u64s(const Json & v) {
    std::vector<uint64_t> out;
    for (const auto & e : v.a) out.push_back((uint64_t) e.n);
    return out;
}

static std::string hash_vectors_path(const char * argv0) {
    std::vector<std::string> cand;
    if (const char * env = getenv("NEMOSAND_HASH_VECTORS")) cand.push_back(env);
#ifdef NEMOSAND_SOURCE_DIR
    cand.push_back(std::string(NEMOSAND_SOURCE_DIR) + "/tests/fixtures/nemosand_hash_vectors.json");
#endif
    cand.push_back("tests/fixtures/nemosand_hash_vectors.json");
    if (argv0 && argv0[0]) {
        std::error_code ec;
        fs::path exe = fs::absolute(argv0, ec);
        if (!ec) {
            cand.push_back((exe.parent_path() / ".." / "tests" / "fixtures" /
                            "nemosand_hash_vectors.json").lexically_normal().string());
            cand.push_back((exe.parent_path() / "tests" / "fixtures" /
                            "nemosand_hash_vectors.json").lexically_normal().string());
        }
    }
    for (const auto & c : cand)
        if (fs::exists(c)) return c;
    return cand.empty() ? std::string() : cand[0];
}

static int test_hash_only(const char * argv0) {
    const std::string path = hash_vectors_path(argv0);
    const std::string text = read_file_text(path);
    if (text.empty()) {
        ++fails;
        printf("FAIL hash vector fixture missing: %s (pass NEMOSAND_HASH_VECTORS)\n", path.c_str());
        return fails;
    }
    Json fx;
    try {
        fx = Json::parse(text);
    } catch (const std::exception & e) {
        ++fails;
        printf("FAIL hash vector fixture parse: %s\n", e.what());
        return fails;
    }
    const std::vector<uint64_t> multipliers = json_u64s(fx["multipliers"]);
    const std::vector<uint64_t> offsets = json_u64s(fx["head_offsets"]);
    const std::vector<uint64_t> primes = json_u64s(fx["head_primes"]);
    const int64_t pad_mapped = (int64_t) fx["pad_mapped"].n;
    const uint64_t seed = (uint64_t) fx["shuffle_seed"].n;
    const int slot = (int) fx["slot"].n;

    std::vector<int64_t> identity(129280);
    for (size_t i = 0; i < identity.size(); ++i) identity[i] = (int64_t) i;

    auto donor_item = [](std::vector<int32_t> donor) {
        NemosandDonorItem it;
        it.pos = donor.empty() ? 0 : (int32_t) donor.size() - 1;
        it.global_pos = 0;
        it.dead = false;
        it.donor = std::move(donor);
        return it;
    };
    auto rows_of = [&](const NemosandHasher & h, const std::vector<int32_t> & donor) {
        return h(donor_item(donor));
    };

    // True mode: all 24 rows, and the second row is 16964531.
    {
        NemosandHasher h(identity, multipliers, offsets, primes, pad_mapped, 4, 8, false, seed, slot);
        const NemosandHashItem got = rows_of(h, {101, 205, 309, 412});
        const std::vector<uint64_t> want = json_u64s(fx["true"]);
        CHECK(!got.dead, "true vectors: item must be alive");
        CHECK(got.rows == want, "true vectors: all 24 rows must match");
        CHECK(got.rows.size() == 24 && got.rows[1] == 16964531, "true vectors: second row must be 16964531");
    }
    // Shuffled mode (SplitMix64 within each bucket): all 24 rows.
    {
        NemosandHasher h(identity, multipliers, offsets, primes, pad_mapped, 4, 8, true, seed, slot);
        const NemosandHashItem got = rows_of(h, {101, 205, 309, 412});
        CHECK(!got.dead, "shuffled vectors: item must be alive");
        CHECK(got.rows == json_u64s(fx["shuffled"]), "shuffled vectors: all 24 rows must match");
    }
    // Historical dead: [101,-1,309,412] stays alive; the dead older token and
    // every older position are pad-blocked.
    {
        NemosandHasher h(identity, multipliers, offsets, primes, pad_mapped, 4, 8, false, seed, slot);
        const NemosandHashItem got = rows_of(h, {101, -1, 309, 412});
        CHECK(!got.dead, "historical dead: current token is alive, so the item must be alive");
        CHECK(got.rows == json_u64s(fx["historical_dead"]["true"]),
              "historical dead: all 24 pad-blocked rows must match");
    }
    // Dead current (native contract, unlike the Python reference's pad rows):
    // dead=true, no rows.
    {
        NemosandHasher h(identity, multipliers, offsets, primes, pad_mapped, 4, 8, false, seed, slot);
        const NemosandHashItem dead_cur = rows_of(h, {101, 205, 309, -1});
        CHECK(dead_cur.dead && dead_cur.rows.empty(),
              "dead current: native contract is dead with no row ids (zero gathered rows, keep=0)");
        const NemosandHashItem empty = rows_of(h, {});
        CHECK(empty.dead && empty.rows.empty(), "empty donor list: native contract is dead with no rows");
        NemosandDonorItem bridge_dead;
        bridge_dead.dead = true;
        bridge_dead.donor = {101, 205, 309, 412};
        const NemosandHashItem bd = h(bridge_dead);
        CHECK(bd.dead && bd.rows.empty(), "bridge-dead item must stay dead in the hasher");
    }
    // Unmapped ids through the token map behave like the -1 sentinel.
    {
        std::vector<int64_t> m(500);
        for (size_t i = 0; i < m.size(); ++i) m[i] = (int64_t) i;
        m[205] = -1;  // an older donor token with no mapping
        NemosandHasher h(m, multipliers, offsets, primes, pad_mapped, 4, 8, false, seed, slot);
        const NemosandHashItem got = rows_of(h, {101, 205, 309, 412});
        CHECK(!got.dead && got.rows == json_u64s(fx["historical_dead"]["true"]),
              "unmapped older donor id must pad-block exactly like the -1 sentinel");
        m[412] = -1;  // now the current token is unmapped too
        NemosandHasher h2(m, multipliers, offsets, primes, pad_mapped, 4, 8, false, seed, slot);
        const NemosandHashItem dead_cur = rows_of(h2, {101, 205, 309, 412});
        CHECK(dead_cur.dead && dead_cur.rows.empty(), "unmapped current donor id must be dead");
        const NemosandHashItem beyond = rows_of(h2, {101, 205, 309, 999999});
        CHECK(beyond.dead && beyond.rows.empty(), "current donor id beyond the token map must be dead");
    }

    // Little-endian int64 token-map decoding (byte-assembled, not a memcpy).
    {
        const fs::path dir = fs::temp_directory_path() / ("nemosand-hash-test-" + std::to_string((long long) getpid()));
        std::error_code ec;
        fs::create_directories(dir, ec);
        const std::vector<int64_t> values = {1, -1, 412, (int64_t) 0x0102030405060708ULL, 0};
        const fs::path file = dir / "token-map.bin";
        {
            std::ofstream out(file, std::ios::binary);
            for (int64_t v : values) {
                const uint64_t u = (uint64_t) v;
                for (int b = 0; b < 8; ++b) out.put((char) ((u >> (8 * b)) & 0xff));
            }
        }
        std::vector<int64_t> got;
        bool ok = true;
        try {
            got = load_nemosand_token_map(file.string());
        } catch (const std::exception & e) {
            ok = false;
            CHECK(false, "LE token-map load must succeed: %s", e.what());
        }
        CHECK(ok && got == values, "LE int64 token-map decoding must reproduce the exact values");
        {
            std::ofstream out(file, std::ios::binary);
            out << "1234567";  // 7 bytes: not a whole number of int64 entries
        }
        CHECK(throws_containing([&] { load_nemosand_token_map(file.string()); }, "token_map"),
              "a token-map file whose size is not a multiple of 8 must be rejected");
        CHECK(throws_containing([&] { load_nemosand_token_map((dir / "missing.bin").string()); },
                                "token_map"),
              "a missing token-map file must be rejected");
        fs::remove_all(dir, ec);
    }

    return fails;
}

// ---- --bridge-only: context construction and the bridge process protocol ----

static bool write_text_file(const fs::path & path, const std::string & text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    return (bool) out;
}

static int test_bridge_only(const std::string & dir) {
    // Context construction: last `window` ids of history+current per token,
    // pos0 must equal the history size, and history is never appended to.
    {
    std::vector<int32_t> history(100);
        for (size_t i = 0; i < history.size(); ++i) history[i] = (int32_t) i;
        const int32_t cur[] = {1000, 1001};
        const std::vector<NemosandContext> ctxs = nemosand_build_contexts(history, cur, 2, 100, 4);
        CHECK(ctxs.size() == 2, "contexts: one per current token, got %zu", ctxs.size());
        if (ctxs.size() == 2) {
            CHECK(ctxs[0].global_pos == 100 && ctxs[0].ids == std::vector<int32_t>({97, 98, 99, 1000}),
                  "contexts: first context must be the last 4 ids ending at token 0");
            CHECK(ctxs[1].global_pos == 101 && ctxs[1].ids == std::vector<int32_t>({98, 99, 1000, 1001}),
                  "contexts: second context must slide by one token");
        }
        CHECK(history.size() == 100 && history.back() == 99,
              "contexts: building contexts must not append to the history");
        CHECK(throws_containing([&] { nemosand_build_contexts(history, cur, 2, 99, 4); }, "history"),
              "contexts: pos0 != history.size() must throw");
        CHECK(throws_containing([&] { nemosand_build_contexts(history, cur, 2, 100, 0); }, "window"),
              "contexts: window < 1 must throw");
        // A large global position truncates from the causal suffix only.
        std::vector<int32_t> big(100000);
        for (size_t i = 0; i < big.size(); ++i) big[i] = (int32_t) i;
        const std::vector<NemosandContext> bctx = nemosand_build_contexts(big, cur, 1, 100000, 8);
        CHECK(bctx.size() == 1 && bctx[0].global_pos == 100000 && bctx[0].ids.size() == 8 &&
                  bctx[0].ids.back() == 1000 && bctx[0].ids.front() == 99993,
              "contexts: a large global_pos must still yield only the causal suffix window");
    }

    // Two consecutive single-token decodes: the second request carries the
    // first generated token exactly once (through the recipient history).
    {
        std::vector<int32_t> history;
        const int32_t gen1 = 42, gen2 = 43;
        const auto c1 = nemosand_build_contexts(history, &gen1, 1, 0, 8);
        history.push_back(gen1);  // the engine appends after execution, exactly once
        const auto c2 = nemosand_build_contexts(history, &gen2, 1, (int32_t) history.size(), 8);
        CHECK(c1.size() == 1 && c1[0].ids == std::vector<int32_t>({42}) && c1[0].global_pos == 0,
              "decode sequence: first context is the generated token alone");
        CHECK(c2.size() == 1 && c2[0].ids == std::vector<int32_t>({42, 43}) &&
                  c2[0].global_pos == 1,
              "decode sequence: second context must include the first generated token exactly once");
    }

    // The persistent process protocol, against fake bridge scripts that echo
    // the recipient context back as the donor list.
    const fs::path tdir = fs::temp_directory_path() / ("nemosand-bridge-test-" + std::to_string((long long) getpid()));
    {
        std::error_code ec;
        fs::create_directories(tdir, ec);
    }
    // Like the real bridge: echo the suffix after the last negative (image
    // placeholder) id; a negative current id is dead with no donor ids.
    const std::string echo_script =
        "import sys, json\n"
        "for line in sys.stdin:\n"
        "    if not line.strip():\n"
        "        continue\n"
        "    req = json.loads(line)\n"
        "    items = []\n"
        "    for it in req[\"items\"]:\n"
        "        ctx = it[\"context\"]\n"
        "        start = 0\n"
        "        for k, v in enumerate(ctx):\n"
        "            if v < 0:\n"
        "                start = k + 1\n"
        "        dead = ctx[-1] < 0 or start > len(ctx) - 1\n"
        "        items.append({\"pos\": it[\"pos\"], \"global_pos\": it[\"global_pos\"],\n"
        "                      \"dead\": dead, \"donor\": [] if dead else ctx[start:]})\n"
        "    sys.stdout.write(json.dumps({\"id\": req[\"id\"], \"items\": items}) + \"\\n\")\n"
        "    sys.stdout.flush()\n";
    const std::string badpos_script =
        "import sys, json\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    items = [{\"pos\": it[\"pos\"] + 1, \"global_pos\": it[\"global_pos\"], \"dead\": False,\n"
        "              \"donor\": it[\"context\"]} for it in req[\"items\"]]\n"
        "    sys.stdout.write(json.dumps({\"id\": req[\"id\"], \"items\": items}) + \"\\n\")\n"
        "    sys.stdout.flush()\n";
    const std::string badcount_script =
        "import sys, json\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    items = [{\"pos\": it[\"pos\"], \"global_pos\": it[\"global_pos\"], \"dead\": False,\n"
        "              \"donor\": it[\"context\"]} for it in req[\"items\"]][:-1]\n"
        "    sys.stdout.write(json.dumps({\"id\": req[\"id\"], \"items\": items}) + \"\\n\")\n"
        "    sys.stdout.flush()\n";
    const std::string error_script =
        "import sys, json\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    sys.stdout.write(json.dumps({\"id\": req[\"id\"], \"error\": \"boom from fake bridge\"}) + \"\\n\")\n"
        "    sys.stdout.flush()\n";
    const fs::path echo_py = tdir / "echo_bridge.py", badpos_py = tdir / "badpos_bridge.py",
                   badcount_py = tdir / "badcount_bridge.py", error_py = tdir / "error_bridge.py";
    CHECK(write_text_file(echo_py, echo_script), "fake echo bridge script must be written");
    CHECK(write_text_file(badpos_py, badpos_script), "fake badpos bridge script must be written");
    CHECK(write_text_file(badcount_py, badcount_script), "fake badcount bridge script must be written");
    CHECK(write_text_file(error_py, error_script), "fake error bridge script must be written");

    auto ctx = [](int32_t global_pos, std::vector<int32_t> ids) {
        NemosandContext c;
        c.global_pos = global_pos;
        c.ids = std::move(ids);
        return c;
    };

    pid_t bridge_pid = -1;
    {
        NemosandBridge bridge({"python3", echo_py.string()}, "", 8, 0, 0);
        bridge_pid = bridge.pid();
        CHECK(bridge_pid > 0, "bridge: the child pid must be recorded");
        const std::vector<NemosandDonorItem> got =
            bridge.request({ctx(5, {10, 11, 12}), ctx(6, {11, 12, 13})});
        CHECK(got.size() == 2, "bridge: items must come back in request order, got %zu", got.size());
        if (got.size() == 2) {
            CHECK(got[0].pos == 2 && got[0].global_pos == 5 && !got[0].dead &&
                      got[0].donor == std::vector<int32_t>({10, 11, 12}),
                  "bridge: first item pos/global/dead/donor mismatch");
            CHECK(got[1].pos == 2 && got[1].global_pos == 6 && !got[1].dead &&
                      got[1].donor == std::vector<int32_t>({11, 12, 13}),
                  "bridge: second item mismatch");
        }
        // A second request on the same persistent process (next id).
        const std::vector<NemosandDonorItem> got2 = bridge.request({ctx(7, {42})});
        CHECK(got2.size() == 1 && got2[0].donor == std::vector<int32_t>({42}) &&
                  got2[0].pos == 0 && got2[0].global_pos == 7,
              "bridge: a follow-up request on the persistent process must work");
        CHECK(bridge.request({}).empty(), "bridge: an empty request returns no items");
        CHECK(throws_containing([&] { bridge.request({ctx(0, {})}); }, "empty"),
              "bridge: an empty context must throw before sending");
        CHECK(throws_containing([&] { bridge.request({ctx(0, std::vector<int32_t>(9, 1))}); }, "window"),
              "bridge: an overlong context must throw before sending");
    }
    // Cleanup reaped the recorded child: it is gone, not a zombie.
    {
        errno = 0;
        const int rc = (bridge_pid > 0) ? ::kill(bridge_pid, 0) : -1;
        CHECK(bridge_pid > 0 && rc == -1 && errno == ESRCH,
              "bridge: destruction must reap the recorded child pid via waitpid");
    }

    // Donor bounds are validated before hashing.
    {
        NemosandBridge bridge({"python3", echo_py.string()}, "", 8, 0, 100);
        CHECK(throws_containing([&] { bridge.request({ctx(0, {999})}); }, "donor"),
              "bridge: a donor id outside the donor vocabulary must throw");
    }
    // Protocol mismatches throw.
    {
        NemosandBridge bridge({"python3", badpos_py.string()}, "", 8, 0, 0);
        CHECK(throws_containing([&] { bridge.request({ctx(3, {1, 2})}); }, "pos"),
              "bridge: a mismatched relative pos must throw");
    }
    {
        NemosandBridge bridge({"python3", badcount_py.string()}, "", 8, 0, 0);
        CHECK(throws_containing([&] { bridge.request({ctx(3, {1, 2}), ctx(4, {2, 3})}); }, "count"),
              "bridge: a mismatched item count must throw");
    }
    {
        NemosandBridge bridge({"python3", error_py.string()}, "", 8, 0, 0);
        CHECK(throws_containing([&] { bridge.request({ctx(3, {1, 2})}); }, "boom from fake bridge"),
              "bridge: an error response must throw with the bridge message");
    }
    // A disabled config never starts a process.
    {
        const NemosandConfig off = load_nemosand_manifest(dir + "/nemosand-manifest-disabled.json");
        CHECK(!off.active(), "bridge: the disabled fixture manifest must be inactive");
        CHECK(throws_containing([&] { NemosandBridge b(off); (void) b; }, "enabled"),
              "bridge: constructing from a disabled config must throw (no process started)");
    }

    {
        std::error_code ec;
        fs::remove_all(tdir, ec);
    }
    return fails;
}

// ---- --sidecar-only: table/adapter loading, gather, and the CUDA gate -----
//
// Synthetic shapes: head_dim=32 (one quant block), ngram=3, heads=2 -> n_cols=4,
// row_dim=128, E=4 -> KV 16x128, gate 3x4, table 16 rows at row_base 100. Each
// table row dequantizes to head_dim values for one [token][column] slice.

static void sc_put_u16(std::vector<uint8_t> & b, uint16_t v) {
    b.push_back((uint8_t) (v & 0xff));
    b.push_back((uint8_t) ((v >> 8) & 0xff));
}
static void sc_put_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
}
static void sc_put_u64(std::vector<uint8_t> & b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
}
static void sc_put_str(std::vector<uint8_t> & b, const std::string & s) {
    sc_put_u64(b, (uint64_t) s.size());
    b.insert(b.end(), s.begin(), s.end());
}
static bool sc_write_bytes(const fs::path & path, const std::vector<uint8_t> & data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write((const char *) data.data(), (std::streamsize) data.size());
    return (bool) out;
}
static bool sc_write_table(const fs::path & path, int ggml_type, int64_t rows, int64_t cols,
                           const std::vector<uint8_t> & payload, int truncate_to = -1) {
    std::vector<uint8_t> h = {'G', 'G', 'U', 'F'};
    sc_put_u32(h, 3);
    sc_put_u64(h, 1);  // tensor count
    sc_put_u64(h, 1);  // metadata count
    sc_put_str(h, "general.architecture");
    sc_put_u32(h, 8);  // GGUF_TYPE_STRING
    sc_put_str(h, "bnk-test");
    sc_put_str(h, "blk.1.engram_embed.weight");
    sc_put_u32(h, 2);
    sc_put_u64(h, (uint64_t) cols);
    sc_put_u64(h, (uint64_t) rows);
    sc_put_u32(h, (uint32_t) ggml_type);
    sc_put_u64(h, 0);
    while (h.size() % 32) h.push_back(0);
    std::vector<uint8_t> file = h;
    if (truncate_to >= 0) {
        const size_t n = std::min<size_t>((size_t) truncate_to, payload.size());
        file.insert(file.end(), payload.begin(), payload.begin() + (ptrdiff_t) n);
    } else {
        file.insert(file.end(), payload.begin(), payload.end());
        while (file.size() % 32) file.push_back(0);
    }
    return sc_write_bytes(path, file);
}

static float sc_q8_expected(int r, int j) { return r == 3 ? (float) (j - 16) : (float) (r + 1); }
static std::vector<uint8_t> sc_q8_payload() {
    std::vector<uint8_t> b;
    for (int r = 0; r < 16; ++r) {
        sc_put_u16(b, ggml_fp32_to_fp16(1.0f));
        for (int j = 0; j < 32; ++j) b.push_back((uint8_t) (int8_t) (r == 3 ? (j - 16) : (r + 1)));
    }
    return b;
}
static const int sc_mx_kvalues[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
static int sc_mx_code(int r, int j) { return r == 5 ? (j * 7 + 3) % 16 : 7; }
static float sc_mx_expected(int r, int j) {
    return (float) sc_mx_kvalues[sc_mx_code(r, j)] * std::ldexp(1.0f, (120 + r) - 128);
}
static std::vector<uint8_t> sc_mx_payload() {
    std::vector<uint8_t> b;
    for (int r = 0; r < 16; ++r) {
        b.push_back((uint8_t) (120 + r));  // E8M0 scale byte: 2^(byte-128)
        for (int i = 0; i < 16; ++i)
            b.push_back((uint8_t) (sc_mx_code(r, i) | (sc_mx_code(r, i + 16) << 4)));
    }
    return b;
}

static std::vector<uint8_t> sc_f16_bytes(const std::vector<float> & vals) {
    std::vector<uint8_t> b;
    for (float v : vals) sc_put_u16(b, ggml_fp32_to_fp16(v));
    return b;
}
static std::vector<uint8_t> sc_f32_bytes(const std::vector<float> & vals) {
    std::vector<uint8_t> b;
    for (float v : vals) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        sc_put_u32(b, bits);
    }
    return b;
}
static float sc_f16_roundtrip(float v) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)); }

static NemosandConfig sc_cfg(const std::string & table, const std::string & kv, const std::string & gate) {
    NemosandConfig c;
    c.version = 1;
    c.layer = 1;
    c.table.path = table;
    c.table.tensor = "blk.1.engram_embed.weight";
    c.table.row_base = 100;
    c.table.format = "auto";
    c.hash.ngram = 3;
    c.hash.heads = 2;
    c.hash.head_dim = 32;
    c.hash.window = 8;
    c.hash.mode = "true";
    c.hash.shuffle_seed = 42;
    c.hash.pad_id = 2;
    c.hash.pad_mapped = 2;
    c.n_cols = 4;
    c.row_dim = 128;
    c.tokenizer.token_map_endian = "little";
    c.adapter.kv_path = kv;
    c.adapter.kv_format = "f16";
    c.adapter.kv_rows = 16;
    c.adapter.kv_cols = 128;
    c.adapter.gate_path = gate;
    c.adapter.gate_format = "f32";
    c.adapter.gate_rows = 3;
    c.adapter.gate_cols = 4;
    c.adapter.endian = "little";
    c.runtime.enabled = true;
    c.runtime.alpha = 0.8;
    c.runtime.tau = 0.05;
    c.runtime.smooth_temp = 0.0;
    c.runtime.keep = 1.0;
    c.runtime.rms_eps = 1e-5;
    c.runtime.stream_mask[0] = 0.0;
    c.runtime.stream_mask[1] = 0.0;
    c.runtime.stream_mask[2] = 1.0;
    c.hidden_dim = 4;
    c.streams = 3;
    return c;
}

static std::vector<float> sc_copy_dev(const float * d, size_t n) {
    std::vector<float> out(n, -9999.f);
    if (n) {
        const cudaError_t e = cudaMemcpy(out.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
        CHECK(e == cudaSuccess, "sidecar test: device->host copy failed: %s", cudaGetErrorString(e));
    }
    return out;
}

static void sc_table_case(const fs::path & dir, bool mx, const std::vector<float> & kv_host,
                          const std::vector<float> & gate_host) {
    const std::string kv_path = (dir / "kv.bin").string(), gate_path = (dir / "gate.bin").string();
    const std::string table = (dir / (mx ? "table_mx.gguf" : "table_q8.gguf")).string();
    CHECK(sc_write_table(table, mx ? GGML_TYPE_MXFP4 : GGML_TYPE_Q8_0, 16, 32,
                         mx ? sc_mx_payload() : sc_q8_payload()),
          "sidecar %s: table fixture must be written", mx ? "mxfp4" : "q8_0");
    auto expected = [&](int r, int j) { return mx ? sc_mx_expected(r, j) : sc_q8_expected(r, j); };

    std::unique_ptr<NemosandSidecar> sc;
    bool ok = true;
    try {
        sc.reset(new NemosandSidecar(sc_cfg(table, kv_path, gate_path)));
    } catch (const std::exception & e) {
        ok = false;
        CHECK(false, "sidecar %s: construction must succeed: %s", mx ? "mxfp4" : "q8_0", e.what());
    }
    if (!ok || !sc) return;
    CHECK(sc->layer() == 1, "sidecar: layer=%d, want 1", sc->layer());
    CHECK(sc->n_cols() == 4 && sc->row_dim() == 128 && sc->head_dim() == 32 && sc->hidden_dim() == 4 &&
              sc->streams() == 3,
          "sidecar: derived dimensions wrong");
    {
        const QMat & kvq = sc->kv_matrix();
        CHECK(kvq.rows == 16 && kvq.cols == 128 && kvq.type == GGML_TYPE_F32,
              "sidecar: KV matrix shape/type wrong (rows %lld cols %lld type %d)",
              (long long) kvq.rows, (long long) kvq.cols, kvq.type);
        const std::vector<float> got = sc_copy_dev((const float *) kvq.data, kv_host.size());
        bool same = got.size() == kv_host.size();
        for (size_t i = 0; same && i < got.size(); ++i)
            same = std::fabs(got[i] - sc_f16_roundtrip(kv_host[i])) < 1e-6f;
        CHECK(same, "sidecar: F16 KV adapter must convert to the exact F32 values");
        const std::vector<float> gw = sc_copy_dev(sc->gate_weights(), gate_host.size());
        bool gsame = gw.size() == gate_host.size();
        for (size_t i = 0; gsame && i < gw.size(); ++i) gsame = std::fabs(gw[i] - gate_host[i]) < 1e-6f;
        CHECK(gsame, "sidecar: F32 gate adapter values must upload exactly");
    }

    auto alive = [](std::vector<uint64_t> rows) {
        NemosandHashItem it;
        it.dead = false;
        it.rows = std::move(rows);
        return it;
    };
    auto dead = []() {
        NemosandHashItem it;
        it.dead = true;
        return it;
    };
    const std::vector<NemosandHashItem> items = {alive({101, 105, 102, 109}), dead(),
                                                 alive({100, 115, 103, 107})};
    {
        cudaStream_t fresh = nullptr;
        CHECK(cudaStreamCreate(&fresh) == cudaSuccess, "sidecar test: stream create");
        CHECK(throws_containing([&] { sc->gather(fresh); }, "prepare"),
              "sidecar gather: calling gather before prepare must throw");
        cudaStreamDestroy(fresh);
    }
    CHECK(throws_containing([&] { sc->prepare(items, 2); }, "size"),
          "sidecar prepare: items.size() != T must throw");
    CHECK(throws_containing([&] { sc->prepare({alive({99, 105, 102, 109})}, 1); }, "row"),
          "sidecar prepare: a row below row_base must throw");
    CHECK(throws_containing([&] { sc->prepare({alive({116, 105, 102, 109})}, 1); }, "row"),
          "sidecar prepare: a row past the tensor end must throw");
    CHECK(throws_containing([&] { sc->prepare({alive({101, 102})}, 1); }, "rows"),
          "sidecar prepare: a live item with the wrong row count must throw");
    {
        NemosandHashItem bad = alive({101, 105, 102, 109});
        bad.dead = true;
        CHECK(throws_containing([&] { sc->prepare({bad}, 1); }, "dead"),
              "sidecar prepare: a dead item carrying rows must throw");
    }

    sc->prepare(items, 3);
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess, "sidecar test: stream create");
    sc->gather(stream);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sidecar test: gather stream sync");

    const int locals[2][4] = {{1, 5, 2, 9}, {0, 15, 3, 7}};
    const std::vector<float> eng = sc_copy_dev(sc->engram_rows(), 3 * 128);
    bool eng_ok = eng.size() == 3 * 128;
    for (int t = 0; t < 3 && eng_ok; ++t)
        for (int c = 0; c < 4 && eng_ok; ++c)
            for (int j = 0; j < 32; ++j) {
                const float want = (t == 1) ? 0.f : expected(locals[t == 0 ? 0 : 1][c], j);
                if (std::fabs(eng[((size_t) t * 4 + c) * 32 + j] - want) > 1e-5f) eng_ok = false;
            }
    CHECK(eng_ok, "sidecar %s: [token][column][head_dim] gather order, row-base translation, "
                  "and dead-row zeroing must match the known rows",
          mx ? "mxfp4" : "q8_0");
    const std::vector<float> live = sc_copy_dev(sc->live_keep(), 3);
    CHECK(live == std::vector<float>({1.f, 0.f, 1.f}), "sidecar: per-token liveness must be {1,0,1}");

    CHECK(sc->kv_output() != nullptr, "sidecar: KV output buffer must exist after prepare");
    gemv(sc->kv_matrix(), nullptr, sc->engram_rows(), sc->row_dim(), 3, const_cast<float *>(sc->kv_output()),
         16, false, stream);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sidecar test: KV projection sync");
    const std::vector<float> kvout = sc_copy_dev(sc->kv_output(), 3 * 16);
    bool kv_ok = kvout.size() == 48;
    std::vector<float> eng_want(3 * 128, 0.f);
    for (int t = 0; t < 3; ++t)
        for (int c = 0; c < 4; ++c)
            for (int j = 0; j < 32; ++j)
                eng_want[((size_t) t * 4 + c) * 32 + j] = (t == 1) ? 0.f : expected(locals[t == 0 ? 0 : 1][c], j);
    for (int t = 0; t < 3 && kv_ok; ++t)
        for (int r = 0; r < 16; ++r) {
            double want = 0;
            for (int c = 0; c < 128; ++c) want += (double) eng_want[(size_t) t * 128 + c] * sc_f16_roundtrip(kv_host[(size_t) r * 128 + c]);
            const float got = kvout[(size_t) t * 16 + r];
            if (std::fabs(got - (float) want) > 1e-2 + 1e-4 * std::fabs(want)) kv_ok = false;
        }
    CHECK(kv_ok, "sidecar: token-major KV projection (rows 0..3E keys, then the value row) must match");

    sc->prepare({dead()}, 1);
    sc->gather(stream);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sidecar test: all-dead gather sync");
    const std::vector<float> eng_dead = sc_copy_dev(sc->engram_rows(), 128);
    bool dead_ok = eng_dead.size() == 128;
    for (float v : eng_dead) dead_ok = dead_ok && (v == 0.f);
    CHECK(dead_ok, "sidecar: an all-dead window must gather exact zeros");
    CHECK(sc_copy_dev(sc->live_keep(), 1) == std::vector<float>({0.f}),
          "sidecar: an all-dead window must report liveness zero");
    sc->prepare({}, 0);
    sc->gather(stream);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sidecar test: zero-token gather sync");

    // Consecutive prepare/gather cycles on one stream with NO caller sync
    // between a gather and the next prepare: prepare must synchronize the
    // last gather stream itself before overwriting/freeing staging. Async
    // copies queued on the same stream capture each cycle's engram rows so
    // all cycles can be verified after a single final sync.
    {
        const int cycles = 6, TT = 3;
        float * pinned = nullptr;
        CHECK(cudaHostAlloc((void **) &pinned, (size_t) cycles * TT * 128 * sizeof(float),
                            cudaHostAllocDefault) == cudaSuccess,
              "sidecar test: pinned capture buffer");
        for (int k = 0; k < cycles; ++k) {
            std::vector<NemosandHashItem> cyc;
            for (int t = 0; t < TT; ++t) {
                NemosandHashItem it;
                it.dead = false;
                for (int c = 0; c < 4; ++c) it.rows.push_back((uint64_t) (100 + ((k * 3 + t + c) % 16)));
                cyc.push_back(std::move(it));
            }
            sc->prepare(cyc, TT);
            sc->gather(stream);
            CHECK(cudaMemcpyAsync(pinned + (size_t) k * TT * 128, sc->engram_rows(),
                                  (size_t) TT * 128 * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                  "sidecar test: cycle capture copy");
        }
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sidecar test: cycle sync");
        bool cyc_ok = pinned != nullptr;
        for (int k = 0; k < cycles && cyc_ok; ++k)
            for (int t = 0; t < TT && cyc_ok; ++t)
                for (int c = 0; c < 4 && cyc_ok; ++c)
                    for (int j = 0; j < 32; ++j)
                        if (std::fabs(pinned[(((size_t) k * TT + t) * 4 + c) * 32 + j] -
                                      expected((k * 3 + t + c) % 16, j)) > 1e-5f)
                            cyc_ok = false;
        CHECK(cyc_ok, "sidecar: consecutive prepare/gather cycles without caller sync must not corrupt "
                      "earlier cycles' gathered rows");
        cudaFreeHost(pinned);
    }

    // reserve() + fixed-size staging (the graph mode the engine enables when
    // CUDA graphs are on): a dead token stages table row 0 into every slice
    // (the gate ignores it via live_keep == 0), live_keep still reports dead,
    // and the prepared rows are exactly T*n_cols regardless of liveness.
    {
        sc->reserve(8);
        sc->set_pad_all_rows(true);
        sc->prepare({dead()}, 1);
        sc->gather(stream);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sidecar pad test: gather sync");
        const std::vector<float> eng_pad = sc_copy_dev(sc->engram_rows(), 128);
        bool pad_ok = eng_pad.size() == 128;
        for (int c = 0; c < 4 && pad_ok; ++c)
            for (int j = 0; j < 32; ++j)
                if (std::fabs(eng_pad[(size_t) c * 32 + j] - expected(0, j)) > 1e-5f) pad_ok = false;
        CHECK(pad_ok, "sidecar pad: a dead token in fixed-size staging must gather table row 0 in "
                      "every slice (values the gate ignores)");
        CHECK(sc_copy_dev(sc->live_keep(), 1) == std::vector<float>({0.f}),
              "sidecar pad: fixed-size staging must still report a dead token as not live");
        sc->set_pad_all_rows(false);
    }
    cudaStreamDestroy(stream);
}

static void sc_rejections(const fs::path & dir) {
    const std::string kv_path = (dir / "kv.bin").string(), gate_path = (dir / "gate.bin").string();
    const std::string table = (dir / "table_q8.gguf").string();
    CHECK(sc_write_table(table, GGML_TYPE_Q8_0, 16, 32, sc_q8_payload()), "sidecar rejections: table write");
    auto expect_ctor_throws = [&](NemosandConfig c, const std::string & needle, const char * what) {
        CHECK(throws_containing([&] { NemosandSidecar s(c); (void) s; }, needle), "%s", what);
    };
    {
        NemosandConfig c = sc_cfg(table, kv_path, gate_path);
        c.runtime.enabled = false;
        expect_ctor_throws(c, "active", "sidecar: an inactive config must be rejected");
    }
    {
        NemosandConfig c = sc_cfg(table, kv_path, gate_path);
        c.adapter.endian = "big";
        expect_ctor_throws(c, "endian", "sidecar: a non-little-endian adapter marker must be rejected");
    }
    {
        NemosandConfig c = sc_cfg(table, kv_path, gate_path);
        c.tokenizer.token_map_endian = "big";
        expect_ctor_throws(c, "endian", "sidecar: a non-little-endian token-map marker must be rejected");
    }
    {
        const fs::path short_kv = dir / "kv-short.bin";
        CHECK(sc_write_bytes(short_kv, std::vector<uint8_t>(10, 0)), "sidecar: short KV fixture");
        expect_ctor_throws(sc_cfg(table, short_kv.string(), gate_path), "bytes",
                           "sidecar: a short KV adapter file must be rejected");
    }
    {
        const fs::path short_gate = dir / "gate-short.bin";
        CHECK(sc_write_bytes(short_gate, std::vector<uint8_t>(8, 0)), "sidecar: short gate fixture");
        expect_ctor_throws(sc_cfg(table, kv_path, short_gate.string()), "bytes",
                           "sidecar: a short gate adapter file must be rejected");
    }
    {
        NemosandConfig c = sc_cfg(table, kv_path, gate_path);
        c.adapter.kv_rows = 15;
        expect_ctor_throws(c, "shape", "sidecar: a declared KV shape mismatch must be rejected");
    }
    {
        NemosandConfig c = sc_cfg(table, kv_path, gate_path);
        c.table.format = "mxfp4";
        expect_ctor_throws(c, "format", "sidecar: a table-format mismatch must be rejected");
    }
    {
        const std::string f32_table = (dir / "table_f32.gguf").string();
        CHECK(sc_write_table(f32_table, GGML_TYPE_F32, 16, 32, sc_f32_bytes(std::vector<float>(16 * 32, 0.f))),
              "sidecar: F32 table fixture");
        expect_ctor_throws(sc_cfg(f32_table, kv_path, gate_path), "type",
                           "sidecar: an F32 table tensor must be rejected");
    }
    {
        const std::string wide_table = (dir / "table_wide.gguf").string();
        CHECK(sc_write_table(wide_table, GGML_TYPE_Q8_0, 16, 64, std::vector<uint8_t>(16 * 68, 0)),
              "sidecar: wide table fixture");
        expect_ctor_throws(sc_cfg(wide_table, kv_path, gate_path), "shape",
                           "sidecar: a table wider than head_dim must be rejected");
    }
    {
        const std::string trunc_table = (dir / "table_trunc.gguf").string();
        CHECK(sc_write_table(trunc_table, GGML_TYPE_Q8_0, 16, 32, sc_q8_payload(), 10),
              "sidecar: truncated table fixture");
        expect_ctor_throws(sc_cfg(trunc_table, kv_path, gate_path), "bounds",
                           "sidecar: a truncated table payload must be rejected");
    }
}

// Scalar reference for the gate, following the task's formulas in double.
static double sc_sigmoid(double x) { return x >= 0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x)); }
static void sc_ref_gate(std::vector<float> & S, const std::vector<float> & kv, const std::vector<float> & gw,
                        const std::vector<float> & live, int T, int E, float eps, const NemosandGateParams & p) {
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < 3; ++s) {
            if (live[t] == 0.f || p.mask[s] == 0.f) continue;
            float * srow = &S[((size_t) t * 3 + s) * E];
            const float * krow = &kv[(size_t) t * 4 * E + (size_t) s * E];
            const float * vrow = &kv[(size_t) t * 4 * E + (size_t) 3 * E];
            double ssx = 0, ssk = 0;
            for (int e = 0; e < E; ++e) {
                ssx += (double) srow[e] * srow[e];
                ssk += (double) krow[e] * krow[e];
            }
            const double invx = 1.0 / std::sqrt(ssx / E + eps), invk = 1.0 / std::sqrt(ssk / E + eps);
            double dot = 0;
            for (int e = 0; e < E; ++e) dot += (srow[e] * invx) * (krow[e] * invk) * gw[(size_t) s * E + e];
            dot /= std::sqrt((double) E);
            const double mag = std::sqrt(std::max(std::fabs(dot), 1e-6));
            double gate = sc_sigmoid(dot < 0 ? -mag : mag);
            if (p.smooth_temp == 0.f) {
                gate = std::min(1.0, std::max(0.0, gate - p.tau));
            } else {
                const double ind =
                    std::min(1.0, std::max(0.0, 1.03019738 * sc_sigmoid((gate - p.tau) / p.smooth_temp) - 0.03019738));
                gate *= ind;
            }
            gate *= p.mask[s];
            gate *= live[t];
            gate *= p.alpha;
            if (gate == 0) continue;
            for (int e = 0; e < E; ++e) srow[e] = (float) (srow[e] + vrow[e] * gate);
        }
}

static float * sc_dev_from_host(const std::vector<float> & h) {
    float * d = nullptr;
    CHECK(cudaMalloc(&d, h.size() * sizeof(float)) == cudaSuccess, "sidecar gate test: cudaMalloc");
    if (d && !h.empty())
        CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "sidecar gate test: upload");
    return d;
}

static void sc_gate_case() {
    const int E = 8, T = 3;
    std::vector<float> S0((size_t) T * 3 * E), kv((size_t) T * 4 * E), gw((size_t) 3 * E);
    for (size_t i = 0; i < S0.size(); ++i) S0[i] = (float) ((int) ((i * 7) % 13) - 6) * 0.45f + 0.2f;
    for (size_t i = 0; i < gw.size(); ++i) gw[i] = (float) ((int) (i % 5) - 2) * 0.8f + 0.3f;
    auto srow = [&](std::vector<float> & v, int t, int s) -> float * { return &v[((size_t) t * 3 + s) * E]; };
    auto krow = [&](int t, int s) -> float * { return &kv[(size_t) t * 4 * E + (size_t) s * E]; };
    // Token 0: stream 0 has a zero key (dot == 0, masked in case 1); stream 1 a
    // positive multiple of the residual; stream 2 a positive near-multiple.
    // Token 2: stream 2 a negative multiple (negative dot).
    for (int e = 0; e < E; ++e) {
        krow(0, 1)[e] = 2.f * srow(S0, 0, 1)[e];
        krow(0, 2)[e] = 1.5f * srow(S0, 0, 2)[e] + 0.25f * (float) ((e % 3) - 1);
        krow(2, 1)[e] = srow(S0, 2, 1)[e];
        krow(2, 2)[e] = -1.5f * srow(S0, 2, 2)[e];
        for (int t = 0; t < T; ++t) {
            krow(t, 0)[e] = (t == 1) ? ((e % 4) - 1.5f) : 0.f;
            if (t == 1) {
                krow(1, 1)[e] = ((e % 3) - 1.f);
                krow(1, 2)[e] = (1.f - (e % 2));
            }
            kv[((size_t) t * 4 + 3) * E + e] = (float) (e - 3) * 0.6f + (float) t * 1.3f;
        }
    }
    const std::vector<float> live = {1.f, 0.f, 1.f};
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess, "sidecar gate test: stream create");

    auto run_case = [&](const NemosandGateParams & p, const char * label, bool bit_exact_all) {
        std::vector<float> expected = S0;
        sc_ref_gate(expected, kv, gw, live, T, E, 1e-5f, p);
        float * sd = sc_dev_from_host(S0), * kvd = sc_dev_from_host(kv), * gwd = sc_dev_from_host(gw),
              * lived = sc_dev_from_host(live);
        nemosand_gate(sd, kvd, gwd, lived, T, E, 1e-5f, p, stream);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sidecar gate test: gate sync (%s)", label);
        const std::vector<float> got = sc_copy_dev(sd, S0.size());
        bool ok = got.size() == S0.size();
        int bad = -1;
        for (int t = 0; t < T && ok; ++t)
            for (int s = 0; s < 3 && ok; ++s)
                for (int e = 0; e < E; ++e) {
                    const size_t i = ((size_t) t * 3 + s) * E + e;
                    const bool bit_exact = bit_exact_all || live[t] == 0.f || p.mask[s] == 0.f;
                    if (bit_exact) {
                        uint32_t a = 0, b = 0;
                        std::memcpy(&a, &got[i], 4);
                        std::memcpy(&b, &S0[i], 4);
                        if (a != b) { ok = false; bad = (int) i; }
                    } else if (std::fabs(got[i] - expected[i]) > 2e-4 + 2e-4 * std::fabs(expected[i])) {
                        ok = false; bad = (int) i;
                    }
                }
        CHECK(ok, "sidecar gate (%s): mismatch at flat index %d (got %.6g want %.6g)", label, bad,
              bad >= 0 ? got[(size_t) bad] : 0.f, bad >= 0 ? expected[(size_t) bad] : 0.f);
        cudaFree(sd);
        cudaFree(kvd);
        cudaFree(gwd);
        cudaFree(lived);
    };

    NemosandGateParams p1{};
    p1.alpha = 0.8f; p1.tau = 0.05f; p1.smooth_temp = 0.f; p1.mask[0] = 0.f; p1.mask[1] = 0.f; p1.mask[2] = 1.f;
    run_case(p1, "tau, mask {0,0,1}, dead token, zero key on a masked stream", false);
    NemosandGateParams p2{};
    p2.alpha = 1.f; p2.tau = 0.f; p2.smooth_temp = 0.f; p2.mask[0] = 1.f; p2.mask[1] = 0.f; p2.mask[2] = 0.f;
    run_case(p2, "dot == 0 on the unmasked stream", false);
    NemosandGateParams p3{};
    p3.alpha = 0.9f; p3.tau = 0.35f; p3.smooth_temp = 0.1f; p3.mask[0] = 0.f; p3.mask[1] = 0.f; p3.mask[2] = 1.f;
    run_case(p3, "rectified smooth-step", false);
    NemosandGateParams p4{};
    p4.alpha = 1.f; p4.tau = 0.99f; p4.smooth_temp = 0.f; p4.mask[0] = 1.f; p4.mask[1] = 0.f; p4.mask[2] = 0.f;
    run_case(p4, "tau above every gate leaves S bit-identical", true);
    cudaStreamDestroy(stream);
}

// The same head_dim-wide fixture table must pass the manifest loader AND the
// sidecar (the loader previously demanded ne[0] == row_dim, which no real
// donor table satisfies).
static void sc_loader_case(const std::string & dir) {
    const std::string man = dir + "/nemosand-manifest.json";
    if (!fs::exists(man)) {
        CHECK(false, "loader/sidecar: fixture manifest missing: %s (run the build once)", man.c_str());
        return;
    }
    NemosandConfig cfg;
    bool loaded = true;
    try {
        cfg = load_nemosand_manifest(man);
    } catch (const std::exception & e) {
        loaded = false;
        CHECK(false, "loader/sidecar: manifest must load: %s", e.what());
    }
    if (!loaded) return;
    std::unique_ptr<NemosandSidecar> sc;
    bool ok = true;
    try {
        sc.reset(new NemosandSidecar(cfg));
    } catch (const std::exception & e) {
        ok = false;
        CHECK(false, "loader/sidecar: sidecar must accept the loader-validated table: %s", e.what());
    }
    if (!ok || !sc) return;
    CHECK(sc->layer() == 1 && sc->head_dim() == 32 && sc->hidden_dim() == 8,
          "loader/sidecar: derived dimensions wrong");
    NemosandHashItem item;
    item.dead = false;
    item.rows = cfg.hash.head_offsets;
    sc->prepare({item}, 1);
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess, "loader/sidecar: stream create");
    sc->gather(stream);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "loader/sidecar: gather sync");
    CHECK(sc_copy_dev(sc->live_keep(), 1) == std::vector<float>({1.f}),
          "loader/sidecar: the bucket-offset row set must be live");
    const std::vector<float> eng = sc_copy_dev(sc->engram_rows(), (size_t) cfg.row_dim);
    bool zero = eng.size() == (size_t) cfg.row_dim;
    for (float v : eng) zero = zero && (v == 0.f);
    CHECK(zero, "loader/sidecar: the all-zero fixture table must gather exact zeros");
    cudaStreamDestroy(stream);
}

static int test_sidecar_only(const std::string & dir) {
    const fs::path tdir =
        fs::temp_directory_path() / ("nemosand-sidecar-test-" + std::to_string((long long) getpid()));
    {
        std::error_code ec;
        fs::create_directories(tdir, ec);
    }
    std::vector<float> kv_host(16 * 128), gate_host(3 * 4);
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 128; ++c)
            kv_host[(size_t) r * 128 + c] = (float) (((r * 5 + c * 11) % 9) - 4) + (c % 2 ? 0.5f : 0.f);
    gate_host = {1.f, -0.5f, 2.f, 0.25f, -1.f, 0.5f, 0.75f, -2.f, 0.125f, 1.5f, -0.25f, 3.f};
    CHECK(sc_write_bytes(tdir / "kv.bin", sc_f16_bytes(kv_host)), "sidecar: KV fixture must be written");
    CHECK(sc_write_bytes(tdir / "gate.bin", sc_f32_bytes(gate_host)), "sidecar: gate fixture must be written");
    sc_table_case(tdir, false, kv_host, gate_host);
    sc_table_case(tdir, true, kv_host, gate_host);
    sc_rejections(tdir);
    sc_loader_case(dir);
    sc_gate_case();
    {
        std::error_code ec;
        fs::remove_all(tdir, ec);
    }
    return fails;
}

// ---- --engine-only: Chonk hook ordering, preparation, and fail-fast guards --
//
// An unloaded ChonkEngine with a seam-installed synthetic sidecar stack (tiny
// Q8_0 table/adapter/token-map fixtures + an echo bridge script, written into
// a temp dir). The guards must throw before touching any engine state, so they
// are exercised here without model weights; the hook runs on a scratch stage.

static bool eng_write_i64s(const fs::path & path, const std::vector<int64_t> & vals) {
    std::vector<uint8_t> bytes;
    for (int64_t v : vals) sc_put_u64(bytes, (uint64_t) v);
    return sc_write_bytes(path, bytes);
}

static NemosandConfig eng_cfg(const fs::path & dir, const std::vector<float> & kv_host,
                              const std::vector<float> & gate_host) {
    CHECK(sc_write_bytes(dir / "kv.bin", sc_f16_bytes(kv_host)), "engine fixture: KV adapter");
    CHECK(sc_write_bytes(dir / "gate.bin", sc_f32_bytes(gate_host)), "engine fixture: gate adapter");
    CHECK(sc_write_table((dir / "table_q8.gguf").string(), GGML_TYPE_Q8_0, 16, 32, sc_q8_payload()),
          "engine fixture: table");
    std::vector<int64_t> tmap(20);
    for (size_t i = 0; i < tmap.size(); ++i) tmap[i] = (int64_t) i;
    tmap[5] = -1;  // recipient token 5 has no donor mapping: a dead current token
    CHECK(eng_write_i64s(dir / "token-map.bin", tmap), "engine fixture: token map");
    // Like the real bridge: echo the suffix after the last negative (image
    // placeholder) id; a negative current id is dead with no donor ids.
    const std::string echo_script =
        "import sys, json\n"
        "for line in sys.stdin:\n"
        "    if not line.strip():\n"
        "        continue\n"
        "    req = json.loads(line)\n"
        "    items = []\n"
        "    for it in req[\"items\"]:\n"
        "        ctx = it[\"context\"]\n"
        "        start = 0\n"
        "        for k, v in enumerate(ctx):\n"
        "            if v < 0:\n"
        "                start = k + 1\n"
        "        dead = ctx[-1] < 0 or start > len(ctx) - 1\n"
        "        items.append({\"pos\": it[\"pos\"], \"global_pos\": it[\"global_pos\"],\n"
        "                      \"dead\": dead, \"donor\": [] if dead else ctx[start:]})\n"
        "    sys.stdout.write(json.dumps({\"id\": req[\"id\"], \"items\": items}) + \"\\n\")\n"
        "    sys.stdout.flush()\n";
    CHECK(write_text_file(dir / "echo_bridge.py", echo_script), "engine fixture: echo bridge");

    NemosandConfig c = sc_cfg((dir / "table_q8.gguf").string(), (dir / "kv.bin").string(),
                              (dir / "gate.bin").string());
    c.hash.window = 4;
    c.hash.multipliers = {1001, 2002, 3003};
    c.hash.head_offsets = {100, 100, 100, 100};  // every bucket lands inside the 16-row table
    c.hash.head_primes = {16, 16, 16, 16};
    c.tokenizer.token_map_path = (dir / "token-map.bin").string();
    c.tokenizer.token_map_size = 20;
    c.tokenizer.bridge_argv = {"python3", (dir / "echo_bridge.py").string()};
    c.manifest_path = "";
    return c;
}

static int test_engine_only(const std::string & dir) {
    // Load-option validation (the static guard load() calls): slots, stages,
    // graphs, MTP, vision, parking and offload are all allowed now; the only
    // rejection left is a manifest layer outside the loaded block range.
    {
        NemosandConfig cfg = sc_cfg("t", "k", "g");
        EngineOptions full;
        full.slots = 3;
        full.use_graphs = true;
        full.mtp = "mtp.gguf";
        full.mmproj = "mmproj.gguf";
        full.park_gib = 8;
        full.idle_park_secs = 60;
        full.expert_cache_gib = 4;
        full.stage_cache_gib = {4, 4};
        bool passed = true;
        try {
            ChonkEngine::nemosand_check_load(cfg, full, 2, 0, 48, true);
        } catch (const std::exception & e) {
            passed = false;
            CHECK(false, "engine guards: the full serving configuration must pass: %s", e.what());
        }
        CHECK(passed, "engine guards: multi-slot/multi-stage/graphs/MTP/vision/parking/offload must pass");
        auto bad_opt = [&](EngineOptions o, int n_stages, int b0, int b1, bool offload, const char * needle,
                           const char * what) {
            CHECK(throws_containing([&] { ChonkEngine::nemosand_check_load(cfg, o, n_stages, b0, b1, offload); },
                                    needle),
                  "%s", what);
        };
        bad_opt(full, 1, 0, 1, false, "layer", "guards: manifest layer past the loaded blocks rejected");
        bad_opt(full, 1, 2, 5, false, "layer", "guards: manifest layer before the loaded blocks rejected");
        bad_opt(full, 2, 0, 1, true, "layer", "guards: layer outside every stage of a truncated load rejected");
        // A disabled config imposes no constraints at all.
        {
            NemosandConfig off = cfg;
            off.runtime.enabled = false;
            EngineOptions o;
            o.slots = 4; o.use_graphs = true; o.mtp = "m"; o.mmproj = "v"; o.park_gib = 8; o.expert_cache_gib = 2;
            bool ok_pass = true;
            try {
                ChonkEngine::nemosand_check_load(off, o, 4, 0, 0, true);
            } catch (const std::exception & e) {
                ok_pass = false;
                CHECK(false, "engine guards: a disabled config must not constrain load: %s", e.what());
            }
            CHECK(ok_pass, "engine guards: disabled config takes the original path (no load constraints)");
        }
    }

    // Load integration: an active manifest with the full serving configuration
    // passes phase 1 and fails later on the fixture (the tiny recipient is not
    // a nemochonk model, so a passed guard surfaces as the architecture error
    // instead of a nemosand option rejection).
    {
        const std::string recipient = dir + "/nemosand-recipient.gguf";
        const std::string valid = dir + "/nemosand-manifest.json";
        auto load_err = [&](const std::string & manifest, const EngineOptions & o) {
            std::string err;
            try {
                ChonkEngine e;
                EngineOptions oo = o;
                oo.nemosand_manifest = manifest;
                e.load(recipient, oo);
            } catch (const std::exception & ex) {
                err = ex.what();
            }
            return err;
        };
        EngineOptions base;
        base.slots = 3;
        base.use_graphs = true;
        base.mtp = "mtp.gguf";
        base.mmproj = "mmproj.gguf";
        base.park_gib = 4;
        base.expert_cache_gib = 2;
        base.gpus = {0};
        std::string err = load_err(valid, base);
        CHECK(err.find("nemochonk:") != std::string::npos && err.find("nemosand:") == std::string::npos &&
                  err.find("slot") == std::string::npos && err.find("graph") == std::string::npos,
              "engine load: an active manifest with the full serving configuration must pass the "
              "nemosand load guards and fail on the fixture architecture instead (got: %s)",
              err.c_str());
        for (const char * man_name : {"nemosand-manifest-disabled.json", "nemosand-manifest-alpha0.json"}) {
            EngineOptions o;
            o.slots = 2;
            o.use_graphs = true;
            o.mtp = "mtp.gguf";
            err = load_err(dir + "/" + man_name, o);
            CHECK(err.find("nemochonk:") != std::string::npos &&
                      err.find("nemosand") == std::string::npos,
                  "engine load: %s must not activate sidecar guards or artifacts (got: %s)", man_name,
                  err.c_str());
        }
    }

    // A disabled engine: no sidecar, preparation is a no-op.
    {
        ChonkEngine e;
        CHECK(!e.nemosand_active(), "engine disabled: a fresh engine must have no active sidecar");
        const int32_t tok = 3;
        bool ok = true;
        try {
            e.prepare_nemosand(0, &tok, 1, 0);
        } catch (const std::exception & ex) {
            ok = false;
            CHECK(false, "engine disabled: prepare_nemosand must be a no-op: %s", ex.what());
        }
        CHECK(ok, "engine disabled: prepare_nemosand is an exact no-op");
    }

    // Seam-installed active engine: guard battery, preparation, and hook ordering.
    const fs::path tdir =
        fs::temp_directory_path() / ("nemosand-engine-test-" + std::to_string((long long) getpid()));
    {
        std::error_code ec;
        fs::create_directories(tdir, ec);
    }
    std::vector<float> kv_host(16 * 128), gate_host(3 * 4);
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 128; ++c)
            kv_host[(size_t) r * 128 + c] = (float) (((r * 5 + c * 11) % 9) - 4) + (c % 2 ? 0.5f : 0.f);
    gate_host = {1.f, -0.5f, 2.f, 0.25f, -1.f, 0.5f, 0.75f, -2.f, 0.125f, 1.5f, -0.25f, 3.f};
    const NemosandConfig cfg = eng_cfg(tdir, kv_host, gate_host);

    ChonkEngine eng;
    NemosandSidecar *raw_sc = nullptr;
    {
        auto bridge = std::make_unique<NemosandBridge>(cfg);
        auto hasher = std::make_unique<NemosandHasher>(cfg);
        auto sc = std::make_unique<NemosandSidecar>(cfg);
        raw_sc = sc.get();
        eng.nemosand_test_install(std::make_unique<NemosandConfig>(cfg), std::move(bridge), std::move(hasher),
                                  std::move(sc));
    }
    CHECK(eng.nemosand_active(), "engine fixture: the seam-installed sidecar must be active");
    CHECK(raw_sc != nullptr && raw_sc->layer() == 1 && raw_sc->hidden_dim() == 4,
          "engine fixture: sidecar dimensions wrong");

    std::vector<int32_t> history(100);
    for (size_t i = 0; i < history.size(); ++i) history[i] = (int32_t) ((i * 7) % 17) + 1;
    eng.nemosand_test_history(0, history);

    // Supported-path battery: none of the formerly guarded entry points may
    // throw a sidecar error any more. On this unloaded engine the stageful
    // paths throw their ordinary state errors instead (no stages, nothing
    // pending); forward()/forward_batch()/prefill() are not called here
    // because run() dereferences pinned token buffers that only load()
    // allocates -- their preparation is exercised below at the
    // prepare/hook seam instead.
    {
        const int32_t one_tok[] = {7};
        const EngineApi::BatchWin w1{0, one_tok, 1, true};
        bool no_throw = true;
        try {
            eng.checkpoint();
            (void) eng.rollback(0);
            eng.select_conversation({1, 2});
            eng.select_conversation({});
            (void) eng.reusable({1});
            (void) eng.can_fork();
            eng.drop_parked_all();
            eng.spec_discard();
            eng.spec_abort();
        } catch (const std::exception & e) {
            no_throw = false;
            CHECK(false, "supported paths: checkpoint/rollback/selection/reuse/fork/park/spec-discard "
                         "must not throw while the sidecar is active: %s",
                  e.what());
        }
        CHECK(no_throw, "supported paths: checkpoint/rollback/selection/reuse/fork query/park drop/"
                        "spec discard+abort must run with the sidecar active");
        CHECK(eng.can_fork(), "supported paths: can_fork must answer normally with the sidecar active");
        CHECK(throws_containing([&] { eng.spec_confirm(); }, "lookahead"),
              "supported paths: spec_confirm with nothing pending must fail with the ordinary lookahead error");
        CHECK(throws_containing([&] { eng.commit(1); }, "no verify"),
              "supported paths: commit with no verify window pending must fail with the ordinary commit error");
        CHECK(throws_containing([&] { eng.forward_pipe({w1}, 0, {}, 1); }, "2-GPU"),
              "supported paths: forward_pipe on an unloaded engine must fail on the pipeline shape, "
              "not on a sidecar guard");
        bool built_first = false;
        CHECK(throws_containing(
                  [&] {
                      eng.forward_pipe_overlap(
                          [&] { built_first = true; return std::vector<EngineApi::BatchWin>{w1}; }, 0, {w1}, 1);
                  },
                  "2-GPU"),
              "supported paths: forward_pipe_overlap must fall back to forward_pipe (shape error here)");
        CHECK(built_first, "supported paths: forward_pipe_overlap fallback must build the first lane");
        CHECK(throws_containing([&] { eng.forward_lookahead(w1, 0, nullptr, false); }, "lookahead"),
              "supported paths: forward_lookahead without a lookahead setup must fail with the ordinary error");
        CHECK(!eng.lookahead_ok(),
              "supported paths: lookahead_ok must be false here only because no stages/MTP are loaded");
    }

    // Preparation: bounded contexts from prior history (window 4 over a
    // 100-token history), pos0/slot validation, no early history mutation,
    // and exactly-once preparation per window.
    const int32_t cur2[] = {7, 8};
    CHECK(throws_containing([&] { eng.prepare_nemosand(0, cur2, 2, 101); }, "pos0"),
          "prepare: pos0 beyond the history size must throw (pos0 < size is the legal prefix case, below)");
    CHECK(throws_containing([&] { eng.prepare_nemosand(1, cur2, 2, 100); }, "slot"),
          "prepare: a slot that does not exist must throw (a non-current existing slot prepares fine, below)");
    {
        bool ok = true;
        try {
            eng.prepare_nemosand(0, cur2, 2, 100);
        } catch (const std::exception & e) {
            ok = false;
            CHECK(false, "prepare: a valid window over a long history must prepare: %s", e.what());
        }
        CHECK(ok, "prepare: bounded contexts over a 100-token history must succeed (window truncates)");
    }
    CHECK(eng.history() == history, "prepare: must not modify ConvSlot::history");
    // A stale prepared window (graph replay never runs apply on the CPU, or a
    // run aborted between prepare and apply) must not wedge the engine: the
    // next prepare drops it and re-prepares from history.
    eng.prepare_nemosand(0, cur2, 2, 100);

    // Hook ordering with pend_wr == nullptr: flush is a no-op, the trace is
    // flush_write -> nemosand -> block, and the result is gate(S0) exactly
    // (masked streams bit-identical, per the scalar reference).
    const int E = 4, T = 2;
    std::vector<float> S0((size_t) T * 3 * E);
    for (size_t i = 0; i < S0.size(); ++i) S0[i] = (float) ((int) ((i * 11) % 13) - 6) * 0.4f + 0.3f;
    std::vector<std::string> trace;
    eng.nemosand_trace = [&](const char * phase) { trace.emplace_back(phase); };
    {
        const std::vector<float> got = eng.nemosand_test_hook(T, S0, nullptr, {}, nullptr);
        CHECK(trace == std::vector<std::string>({"flush_write", "nemosand", "block"}),
              "hook: order with pend_wr == nullptr must be flush_write -> nemosand -> block");
        std::vector<float> expected = S0;
        sc_ref_gate(expected, sc_copy_dev(raw_sc->kv_output(), (size_t) T * 4 * E),
                    sc_copy_dev(raw_sc->gate_weights(), (size_t) 3 * E),
                    sc_copy_dev(raw_sc->live_keep(), T), T, E, raw_sc->rms_eps(), raw_sc->gate_params());
        bool same = got.size() == expected.size();
        for (size_t i = 0; same && i < got.size(); ++i)
            same = std::fabs(got[i] - expected[i]) <= 2e-4 + 2e-4 * std::fabs(expected[i]);
        CHECK(same, "hook: with no pending write the result must be gate(S0) (flush no-op, then gate)");
        CHECK(sc_copy_dev(raw_sc->live_keep(), T) == std::vector<float>({1.f, 1.f}),
              "prepare: both current tokens must be live through the echo bridge and hasher");
    }

    // Hook ordering with a pending write: the flush is applied BEFORE the
    // gate reads the residual, proven numerically against both orders.
    {
        eng.prepare_nemosand(0, cur2, 2, 100);
        WideWr wr;
        wr.w[0] = 2.f; wr.w[1] = 1.f; wr.w[2] = 0.5f;
        wr.r[0] = 0.25f; wr.r[1] = 0.5f; wr.r[2] = 0.f;
        std::vector<float> u((size_t) T * E);
        for (size_t i = 0; i < u.size(); ++i) u[i] = (float) ((int) ((i * 5) % 7) - 3) * 0.7f;
        auto flushed = [&](const std::vector<float> & in) {
            std::vector<float> out = in;
            for (int t = 0; t < T; ++t)
                for (int s = 0; s < 3; ++s)
                    for (int e = 0; e < E; ++e) {
                        const size_t i = ((size_t) t * 3 + s) * E + e;
                        out[i] = in[i] * wr.r[s] + wr.w[s] * u[(size_t) t * E + e];
                    }
            return out;
        };
        bool cleared = false;
        trace.clear();
        const std::vector<float> got = eng.nemosand_test_hook(T, S0, &wr, u, &cleared);
        CHECK(trace == std::vector<std::string>({"flush_write", "nemosand", "block"}),
              "hook: order with a pending write must be flush_write -> nemosand -> block");
        CHECK(cleared, "hook: flush_write must clear the pending write before the gate");
        const std::vector<float> kv = sc_copy_dev(raw_sc->kv_output(), (size_t) T * 4 * E);
        const std::vector<float> gw = sc_copy_dev(raw_sc->gate_weights(), (size_t) 3 * E);
        const std::vector<float> live = sc_copy_dev(raw_sc->live_keep(), T);
        std::vector<float> want = flushed(S0);
        sc_ref_gate(want, kv, gw, live, T, E, raw_sc->rms_eps(), raw_sc->gate_params());
        std::vector<float> wrong = S0;
        sc_ref_gate(wrong, kv, gw, live, T, E, raw_sc->rms_eps(), raw_sc->gate_params());
        wrong = flushed(wrong);
        bool same = got.size() == want.size(), differs = false;
        for (size_t i = 0; i < got.size(); ++i) {
            same = same && std::fabs(got[i] - want[i]) <= 2e-4 + 2e-4 * std::fabs(want[i]);
            differs = differs || std::fabs(got[i] - wrong[i]) > 1e-3;
        }
        CHECK(same, "hook: the result must be gate(flush(S0)) — the pending write lands before the gate reads S");
        CHECK(differs, "hook: flush(S0) fixture must discriminate the wrong order flush(gate(S0))");
    }

    // A dead current token (token-map entry -1) prepares live=0 and the gate
    // leaves S bit-identical.
    {
        const int32_t dead_tok[] = {5};
        eng.prepare_nemosand(0, dead_tok, 1, 100);
        eng.nemosand_trace = nullptr;
        const std::vector<float> s1(S0.begin(), S0.begin() + (size_t) 3 * E);
        const std::vector<float> got = eng.nemosand_test_hook(1, s1, nullptr, {}, nullptr);
        CHECK(sc_copy_dev(raw_sc->live_keep(), 1) == std::vector<float>({0.f}),
              "prepare: an unmapped current token must be dead");
        bool identical = got.size() == s1.size();
        for (size_t i = 0; i < s1.size(); ++i) identical = identical && std::memcmp(&got[i], &s1[i], 4) == 0;
        CHECK(identical, "hook: a dead token must leave S bit-identical");
    }

    // A missing prepared window fails loudly instead of running unprepared.
    {
        trace.clear();
        eng.nemosand_trace = [&](const char * phase) { trace.emplace_back(phase); };
        CHECK(throws_containing([&] { eng.nemosand_test_hook(1, std::vector<float>((size_t) 3 * E, 1.f), nullptr, {}, nullptr); },
                                "prepared"),
              "hook: applying without a prepared window must throw");
        CHECK(trace == std::vector<std::string>({"flush_write", "nemosand"}),
              "hook: a missing window must fail inside the sidecar step, before block");
        eng.nemosand_trace = nullptr;
    }

    // ---- Full-support additions at the seam level: two-slot batched
    // preparation (numerics vs per-slot single forwards), checkpoint +
    // rollback/replay, image placeholder tokens, and prepare after
    // park/restore. forward_batch/forward_pipe/lookahead themselves need
    // loaded stages, so they are covered by the battery above and live runs;
    // the preparation arithmetic they delegate to is proven here.
    {
        auto same_rows = [](const std::vector<float> & a, const std::vector<float> & b) {
            bool same = a.size() == b.size();
            for (size_t i = 0; same && i < a.size(); ++i)
                same = std::fabs(a[i] - b[i]) <= 2e-4 + 2e-4 * std::fabs(b[i]);
            return same;
        };
        const std::vector<float> s1row(S0.begin(), S0.begin() + (size_t) 3 * E);

        std::vector<int32_t> hist1(50);
        for (size_t i = 0; i < hist1.size(); ++i) hist1[i] = (int32_t) ((i * 5) % 13) + 1;
        eng.nemosand_test_history(1, hist1);
        CHECK(eng.current_slot() == 0, "batch fixture: slot 1 must be seeded as a non-current slot");
        const int32_t tokB[] = {3, 9};
        std::vector<float> SB(S0.size());
        for (size_t i = 0; i < SB.size(); ++i) SB[i] = (float) ((int) ((i * 7) % 11) - 5) * 0.5f + 0.2f;
        eng.prepare_nemosand(0, cur2, 2, 100);
        const std::vector<float> rows_slot0 = eng.nemosand_test_hook(2, S0, nullptr, {}, nullptr);
        eng.prepare_nemosand(1, tokB, 2, 50);  // slot 1 prepares fine while slot 0 is current
        const std::vector<float> rows_slot1 = eng.nemosand_test_hook(2, SB, nullptr, {}, nullptr);
        std::vector<float> Sall = S0;
        Sall.insert(Sall.end(), SB.begin(), SB.end());
        std::vector<std::string> btrace;
        eng.nemosand_trace = [&](const char * phase) { btrace.emplace_back(phase); };
        eng.prepare_nemosand_batch({{0, cur2, 2, 100}, {1, tokB, 2, 50}});
        const std::vector<float> rows_batch = eng.nemosand_test_hook(4, Sall, nullptr, {}, nullptr);
        eng.nemosand_trace = nullptr;
        CHECK(btrace == std::vector<std::string>({"flush_write", "nemosand", "block"}),
              "batch: the concatenated window must run the hook exactly once, in order");
        CHECK(rows_batch.size() == Sall.size() &&
                  same_rows(std::vector<float>(rows_batch.begin(), rows_batch.begin() + (long) S0.size()),
                            rows_slot0) &&
                  same_rows(std::vector<float>(rows_batch.begin() + (long) S0.size(), rows_batch.end()),
                            rows_slot1),
              "batch: two-slot concatenated rows must match the per-slot single forwards");
        CHECK(eng.history() == history, "batch: preparation must not append to slot 0 history");
        eng.select(1);
        CHECK(eng.history() == hist1, "batch: preparation must not append to slot 1 history");
        eng.select(0);

        // Checkpoint + rollback/replay: rows after a rollback must reproduce
        // the pre-rollback rows bit for bit (contexts rebuild from history).
        std::vector<int32_t> h102 = history;
        h102.insert(h102.end(), cur2, cur2 + 2);
        eng.nemosand_test_history(0, h102);
        {
            bool ok = true;
            try {
                eng.checkpoint();
            } catch (const std::exception & e) {
                ok = false;
                CHECK(false, "checkpoint: must work with the sidecar active: %s", e.what());
            }
            CHECK(ok, "checkpoint: must record a snapshot with the sidecar active");
        }
        const int32_t tok9[] = {9};
        eng.prepare_nemosand(0, tok9, 1, 102);
        const std::vector<float> rows_pre = eng.nemosand_test_hook(1, s1row, nullptr, {}, nullptr);
        std::vector<int32_t> h103 = h102;
        h103.push_back(9);
        eng.nemosand_test_history(0, h103);
        const int rp = eng.rollback(102);
        CHECK(rp == 102 && eng.history() == h102,
              "rollback: must truncate history to the checkpoint at 102 (got %d)", rp);
        CHECK(eng.reusable(h103) == 102, "rollback: the checkpoint at 102 must stay reusable");
        eng.prepare_nemosand(0, tok9, 1, 102);
        const std::vector<float> rows_post = eng.nemosand_test_hook(1, s1row, nullptr, {}, nullptr);
        bool identical = rows_pre.size() == rows_post.size();
        for (size_t i = 0; identical && i < rows_pre.size(); ++i)
            identical = std::memcmp(&rows_pre[i], &rows_post[i], 4) == 0;
        CHECK(identical, "rollback+replay: re-preparing the same token after rollback must "
                         "reproduce the pre-rollback rows bit for bit");

        // Prefix prepare (pos0 < history.size(), the lookahead stage-1 replay
        // shape): contexts must come from the [0, pos0) prefix, exactly as if
        // the history had been truncated there.
        eng.prepare_nemosand(0, tok9, 1, 100);
        const std::vector<float> rows_prefix = eng.nemosand_test_hook(1, s1row, nullptr, {}, nullptr);
        eng.nemosand_test_history(0, std::vector<int32_t>(h102.begin(), h102.begin() + 100));
        eng.prepare_nemosand(0, tok9, 1, 100);
        const std::vector<float> rows_h100 = eng.nemosand_test_hook(1, s1row, nullptr, {}, nullptr);
        bool prefix_same = rows_prefix.size() == rows_h100.size();
        for (size_t i = 0; prefix_same && i < rows_prefix.size(); ++i)
            prefix_same = std::memcmp(&rows_prefix[i], &rows_h100[i], 4) == 0;
        CHECK(prefix_same, "prefix: pos0 < history size must prepare exactly like the truncated history");
        eng.nemosand_test_history(0, h102);

        // Image placeholders: a current negative id is dead (S untouched); a
        // historical one is a suffix break and the suffix after it is alive.
        const int32_t img_tok[] = {-3};
        eng.prepare_nemosand(0, img_tok, 1, 102);
        const std::vector<float> rows_img = eng.nemosand_test_hook(1, s1row, nullptr, {}, nullptr);
        CHECK(sc_copy_dev(raw_sc->live_keep(), 1) == std::vector<float>({0.f}),
              "image: a current image token must prepare dead (keep=0), not throw");
        bool img_identical = rows_img.size() == s1row.size();
        for (size_t i = 0; img_identical && i < s1row.size(); ++i)
            img_identical = std::memcmp(&rows_img[i], &s1row[i], 4) == 0;
        CHECK(img_identical, "image: a dead image token must leave S bit-identical");
        std::vector<int32_t> h1img = hist1;
        h1img.push_back(-2);
        h1img.push_back(11);
        eng.nemosand_test_history(1, h1img);
        eng.prepare_nemosand(1, tok9, 1, (int) h1img.size());
        (void) eng.nemosand_test_hook(1, s1row, nullptr, {}, nullptr);
        CHECK(sc_copy_dev(raw_sc->live_keep(), 1) == std::vector<float>({1.f}),
              "image: a token after a historical image placeholder must prepare live");

        // Park/restore: park a 3000-token conversation by selecting away,
        // reset the slot, restore it with an extending prompt, and confirm
        // preparation reproduces the pre-park rows.
        std::vector<int32_t> big(3000);
        for (size_t i = 0; i < big.size(); ++i) big[i] = (int32_t) ((i * 3) % 15) + 1;
        eng.nemosand_test_history(0, big);
        eng.checkpoint();
        eng.prepare_nemosand(0, tok9, 1, 3000);
        const std::vector<float> rows_park_pre = eng.nemosand_test_hook(1, s1row, nullptr, {}, nullptr);
        eng.nemosand_test_park_gib(1.0);
        eng.select_conversation({1, 2, 3});
        CHECK(eng.parked() == 1, "park: selecting away from a 3000-token conversation must park it");
        eng.reset();
        CHECK(eng.history().empty(), "park fixture: reset must clear the live slot");
        std::vector<int32_t> prompt2 = big;
        prompt2.push_back(9);
        eng.select_conversation(prompt2);
        CHECK(eng.parked() == 0 && eng.history() == big,
              "park: an extending prompt must restore the parked conversation (parked=%d, history=%zu)",
              eng.parked(), eng.history().size());
        eng.prepare_nemosand(0, tok9, 1, 3000);
        const std::vector<float> rows_park_post = eng.nemosand_test_hook(1, s1row, nullptr, {}, nullptr);
        bool park_identical = rows_park_pre.size() == rows_park_post.size();
        for (size_t i = 0; park_identical && i < rows_park_pre.size(); ++i)
            park_identical = std::memcmp(&rows_park_pre[i], &rows_park_post[i], 4) == 0;
        CHECK(park_identical, "park/restore: preparing after restore must reproduce the pre-park rows");
    }

    // Same-object reload with a disabled manifest must take the exact no-op
    // path: the previously seam-installed sidecar stack (and prepared flag)
    // must be gone, not left installed with a null config. load() proceeds
    // past the (disabled) manifest and fails on the non-nemochonk recipient
    // fixture, exactly as a fresh disabled engine does.
    {
        EngineOptions o;
        o.slots = 2;
        o.use_graphs = true;
        o.mtp = "mtp.gguf";
        o.nemosand_manifest = dir + "/nemosand-manifest-disabled.json";
        std::string err;
        try {
            eng.load(dir + "/nemosand-recipient.gguf", o);
        } catch (const std::exception & e) {
            err = e.what();
        }
        CHECK(err.find("nemochonk:") != std::string::npos &&
                  err.find("sidecar stack is incomplete") == std::string::npos,
              "reload: disabled manifest must not leave a stale sidecar stack (got: %s)", err.c_str());
        CHECK(!eng.nemosand_active(), "reload: disabled manifest must clear the installed sidecar");
        const int32_t tok = 3;
        bool ok = true;
        try {
            eng.prepare_nemosand(0, &tok, 1, 0);
        } catch (const std::exception & e) {
            ok = false;
            CHECK(false, "reload: prepare_nemosand must be a no-op after a disabled reload: %s", e.what());
        }
        CHECK(ok, "reload: prepare_nemosand must be an exact no-op after a disabled reload");
        bool fork_ok = true;
        try {
            (void) eng.can_fork();
        } catch (const std::exception & e) {
            fork_ok = false;
            CHECK(false, "reload: nemosand guards must not fire after a disabled reload: %s", e.what());
        }
        CHECK(fork_ok, "reload: guards must not fire after a disabled reload");
    }

    {
        std::error_code ec;
        fs::remove_all(tdir, ec);
    }
    return fails;
}

int main(int argc, char ** argv) {
    std::string flag_dir;
    bool gguf_only = false, config_only = false, hash_only = false, bridge_only = false, sidecar_only = false,
         engine_only = false;
    bool any_mode = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gguf-only") gguf_only = true, any_mode = true;
        else if (a == "--config-only") config_only = true, any_mode = true;
        else if (a == "--hash-only") hash_only = true, any_mode = true;
        else if (a == "--bridge-only") bridge_only = true, any_mode = true;
        else if (a == "--sidecar-only") sidecar_only = true, any_mode = true;
        else if (a == "--engine-only") engine_only = true, any_mode = true;
        else if (a == "--fixture-dir" && i + 1 < argc) flag_dir = argv[++i];
        else {
            fprintf(stderr,
                    "usage: test_nemosand [--gguf-only] [--config-only] [--hash-only] [--bridge-only] "
                    "[--sidecar-only] [--engine-only] [--fixture-dir DIR]\n");
            return 1;
        }
    }
    if (!any_mode) gguf_only = true;  // historical default with no mode flags
    const std::string dir = fixture_dir(flag_dir, argv[0]);
    int f = 0;
    if (gguf_only) {
        const int before = fails;
        f += test_gguf_only(dir);
        if (fails > before) printf("nemosand gguf-only: %d FAILURE(S)\n", fails - before);
        else printf("nemosand gguf-only: all OK (fixtures in %s)\n", dir.c_str());
    }
    if (config_only) {
        const int before = fails;
        f += test_config_only(dir);
        if (fails > before) printf("nemosand config-only: %d FAILURE(S)\n", fails - before);
        else printf("nemosand config-only: all OK (fixtures in %s)\n", dir.c_str());
    }
    if (hash_only) {
        const int before = fails;
        f += test_hash_only(argv[0]);
        if (fails > before) printf("nemosand hash-only: %d FAILURE(S)\n", fails - before);
        else printf("nemosand hash-only: all OK\n");
    }
    if (bridge_only) {
        const int before = fails;
        f += test_bridge_only(dir);
        if (fails > before) printf("nemosand bridge-only: %d FAILURE(S)\n", fails - before);
        else printf("nemosand bridge-only: all OK (fixtures in %s)\n", dir.c_str());
    }
    if (sidecar_only) {
        const int before = fails;
        f += test_sidecar_only(dir);
        if (fails > before) printf("nemosand sidecar-only: %d FAILURE(S)\n", fails - before);
        else printf("nemosand sidecar-only: all OK\n");
    }
    if (engine_only) {
        const int before = fails;
        f += test_engine_only(dir);
        if (fails > before) printf("nemosand engine-only: %d FAILURE(S)\n", fails - before);
        else printf("nemosand engine-only: all OK (fixtures in %s)\n", dir.c_str());
    }
    return (f || fails) ? 1 : 0;
}
