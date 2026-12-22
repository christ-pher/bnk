// tests/test_nemosand.cpp [--gguf-only] [--fixture-dir DIR]
//
// NemoSand sidecar tests. This task adds the first mode, --gguf-only:
// single-shard and metadata-only GGUF opening (GgufModel::open_single /
// open_metadata) on the tiny fixtures written by tests/make_nemosand_fixtures.py
// into <build>/test-fixtures/nemosand/ at build time.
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

int main(int argc, char ** argv) {
    std::string flag_dir;
    bool gguf_only = argc <= 1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gguf-only") gguf_only = true;
        else if (a == "--fixture-dir" && i + 1 < argc) flag_dir = argv[++i];
        else {
            fprintf(stderr, "usage: test_nemosand [--gguf-only] [--fixture-dir DIR]\n");
            return 1;
        }
    }
    if (!gguf_only) return 1;
    const std::string dir = fixture_dir(flag_dir, argv[0]);
    const int f = test_gguf_only(dir);
    if (f) printf("nemosand gguf-only: %d FAILURE(S)\n", f);
    else printf("nemosand gguf-only: all OK (fixtures in %s)\n", dir.c_str());
    return f ? 1 : 0;
}
