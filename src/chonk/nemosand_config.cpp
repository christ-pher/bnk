#include "chonk/nemosand_config.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

#include "core/gguf_model.h"
#include "ggml.h"
#include "server/json.h"

namespace bnk {
namespace {

namespace fs = std::filesystem;

[[noreturn]] void fail(const std::string & msg) { throw std::runtime_error("nemosand: " + msg); }

std::string i128_str(__int128 v) {
    if (!v) return "0";
    const bool neg = v < 0;
    if (neg) v = -v;
    std::string s;
    while (v) {
        s.push_back(char('0' + (int) (v % 10)));
        v /= 10;
    }
    if (neg) s.push_back('-');
    return std::string(s.rbegin(), s.rend());
}

std::string read_text(const std::string & path, const std::string & what) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot read " + what + " file: " + path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

uint64_t stat_regular(const std::string & path, const std::string & what) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) fail("missing " + what + " file: " + path);
    const uint64_t size = fs::file_size(path, ec);
    if (ec) fail("cannot stat " + what + " file: " + path);
    return size;
}

std::string resolve_rel(const std::string & dir, const std::string & rel) {
    const fs::path p(rel);
    if (p.is_absolute()) return p.lexically_normal().string();
    return (fs::path(dir) / p).lexically_normal().string();
}

bool same_file(const std::string & a, const std::string & b) {
    std::error_code ec;
    if (fs::equivalent(a, b, ec) && !ec) return true;
    ec.clear();
    return fs::weakly_canonical(a, ec) == fs::weakly_canonical(b, ec);
}

// ---- strict JSON field access ---------------------------------------------

const Json & req_obj(const Json & parent, const char * key, const std::string & ctx) {
    if (parent.kind != Json::Obj || !parent.has(key) || parent[key].kind != Json::Obj)
        fail(ctx + "." + key + " must be an object");
    return parent[key];
}

std::string req_str(const Json & obj, const char * key, const std::string & ctx) {
    if (obj.kind != Json::Obj || !obj.has(key) || obj[key].kind != Json::Str || obj[key].s.empty())
        fail(ctx + "." + key + " must be a non-empty string");
    return obj[key].s;
}

int64_t req_int(const Json & obj, const char * key, const std::string & ctx) {
    if (obj.kind != Json::Obj || !obj.has(key) || obj[key].kind != Json::Num ||
        !std::isfinite(obj[key].n) || std::floor(obj[key].n) != obj[key].n ||
        obj[key].n < (double) std::numeric_limits<int64_t>::min() ||
        obj[key].n >= 9223372036854775808.0)
        fail(ctx + "." + key + " must be an integer");
    return (int64_t) obj[key].n;
}

double req_num(const Json & obj, const char * key, const std::string & ctx) {
    if (obj.kind != Json::Obj || !obj.has(key) || obj[key].kind != Json::Num || !std::isfinite(obj[key].n))
        fail(ctx + "." + key + " must be a finite number");
    return obj[key].n;
}

uint64_t parse_u64_string(const std::string & s, const std::string & ctx) {
    if (s.empty()) fail(ctx + " is not a decimal unsigned-64 value: ''");
    __int128 v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') fail(ctx + " is not a decimal unsigned-64 value: '" + s + "'");
        v = v * 10 + (c - '0');
        if (v > (__int128) std::numeric_limits<uint64_t>::max())
            fail(ctx + " out of unsigned-64 range: '" + s + "'");
    }
    return (uint64_t) v;
}

uint64_t parse_u64_entry(const Json & v, const std::string & ctx) {
    if (v.kind == Json::Str) return parse_u64_string(v.s, ctx);
    if (v.kind == Json::Num && std::isfinite(v.n) && v.n >= 0 && std::floor(v.n) == v.n) {
        // Json stores numbers as doubles: above 2^53-1 the value has already
        // been rounded by the parser, and casting it would silently change
        // hash multipliers (and row_base) to wrong-but-plausible values. The
        // string form stays exact, so require it beyond the safe range.
        if (v.n > 9007199254740991.0)
            fail(ctx + " exceeds 2^53-1 and cannot be represented exactly as a JSON number; use string form");
        return (uint64_t) v.n;
    }
    fail(ctx + " must be a decimal unsigned-64 value");
}

uint64_t req_u64(const Json & obj, const char * key, const std::string & ctx) {
    if (obj.kind != Json::Obj || !obj.has(key)) fail(ctx + "." + key + " is required");
    return parse_u64_entry(obj[key], ctx + "." + key);
}

int64_t parse_i64_entry(const Json & v, const std::string & ctx) {
    if (v.kind != Json::Num || !std::isfinite(v.n) || std::floor(v.n) != v.n ||
        v.n < (double) std::numeric_limits<int64_t>::min() || v.n >= 9223372036854775808.0)
        fail(ctx + " must be an integer");
    return (int64_t) v.n;
}

// ---- recipient / donor GGUF metadata (header only, payload never mapped) --

struct VocabInfo {
    uint64_t hidden_dim = 0;  // valid only for nemochonk shape sources
    uint64_t streams = 0;
    double rms_eps = 0;
    int64_t vocab = 0;
    std::vector<std::string> tokens;
    std::string tok_model;
    int64_t bos = -1, eos = -1, pad = -1;
};

VocabInfo read_vocab(const std::string & path, const std::string & what, bool shapes) {
    GgufModel g;
    try {
        g.open_metadata(path);
    } catch (const std::exception & e) {
        fail(what + " GGUF metadata unreadable: " + path + " (" + e.what() + ")");
    }
    VocabInfo v;
    v.tokens = g.get_str_arr("tokenizer.ggml.tokens");
    v.tok_model = g.get_str("tokenizer.ggml.model");
    if (g.has_key("tokenizer.ggml.bos_token_id")) v.bos = (int64_t) g.get_u64("tokenizer.ggml.bos_token_id");
    if (g.has_key("tokenizer.ggml.eos_token_id")) v.eos = (int64_t) g.get_u64("tokenizer.ggml.eos_token_id");
    if (g.has_key("tokenizer.ggml.padding_token_id"))
        v.pad = (int64_t) g.get_u64("tokenizer.ggml.padding_token_id");
    int64_t vocab_key = g.has_key("nemochonk.vocab_size") ? (int64_t) g.get_u64("nemochonk.vocab_size") : -1;
    v.vocab = !v.tokens.empty() ? (int64_t) v.tokens.size() : vocab_key;
    if (v.vocab <= 0) fail(what + " vocabulary missing in GGUF: " + path);
    if (shapes) {
        v.hidden_dim = g.get_u64("nemochonk.embedding_length");
        if (!v.hidden_dim) fail(what + " GGUF missing nemochonk.embedding_length: " + path);
        v.streams = g.has_key("nemochonk.wide.streams") ? g.get_u64("nemochonk.wide.streams") : 3;
        if (v.streams != 3) fail(what + " GGUF nemochonk.wide.streams must be 3, got " + std::to_string(v.streams));
        if (!g.has_key("nemochonk.attention.layer_norm_rms_epsilon"))
            fail(what + " GGUF missing nemochonk.attention.layer_norm_rms_epsilon: " + path);
        v.rms_eps = g.get_f64("nemochonk.attention.layer_norm_rms_epsilon");
        if (!(v.rms_eps > 0) || !std::isfinite(v.rms_eps)) fail(what + " GGUF rms epsilon invalid: " + path);
    }
    return v;
}

void check_same_tokenizer(const VocabInfo & recipient, const VocabInfo & model) {
    auto differ = [&](const char * what) {
        fail(std::string("recipient tokenizer ") + what + " differs from the model tokenizer metadata");
    };
    if (recipient.tokens.empty() || model.tokens.empty()) differ("tokens (missing)");
    if (recipient.tokens != model.tokens) differ("tokens");
    if (!recipient.tok_model.empty() && !model.tok_model.empty() && recipient.tok_model != model.tok_model)
        differ("model");
    if (recipient.bos >= 0 && model.bos >= 0 && recipient.bos != model.bos) differ("bos_token_id");
    if (recipient.eos >= 0 && model.eos >= 0 && recipient.eos != model.eos) differ("eos_token_id");
    if (recipient.pad >= 0 && model.pad >= 0 && recipient.pad != model.pad) differ("padding_token_id");
}

// ---- hash metadata ---------------------------------------------------------

struct MetaSlice {
    std::vector<uint64_t> multipliers, offsets, primes;
};

std::vector<uint64_t> u64_array(const Json & obj, const char * key, const std::string & ctx) {
    if (obj.kind != Json::Obj || !obj.has(key) || obj[key].kind != Json::Arr)
        fail(ctx + "." + key + " must be an array");
    std::vector<uint64_t> out;
    for (size_t i = 0; i < obj[key].a.size(); ++i)
        out.push_back(parse_u64_entry(obj[key].a[i], ctx + "." + key + "[" + std::to_string(i) + "]"));
    return out;
}

MetaSlice slice_meta_entry(const Json & e, const std::string & ctx, int64_t ngram, int64_t n_cols) {
    const char * mult_key = e.has("layer_multipliers_u64") ? "layer_multipliers_u64" : "layer_multipliers";
    const char * prime_key = e.has("head_vocab_sizes") ? "head_vocab_sizes"
                           : e.has("head_primes")        ? "head_primes"
                                                         : "primes";
    MetaSlice s;
    s.multipliers = u64_array(e, mult_key, ctx);
    s.offsets = u64_array(e, "head_offsets", ctx);
    s.primes = u64_array(e, prime_key, ctx);
    if ((int64_t) s.multipliers.size() != ngram)
        fail(ctx + ": multiplier count " + std::to_string(s.multipliers.size()) + ", expected " +
             std::to_string(ngram));
    if ((int64_t) s.offsets.size() != n_cols || (int64_t) s.primes.size() != n_cols)
        fail(ctx + ": head_offsets/head_vocab_sizes count must equal n_cols=" + std::to_string(n_cols));
    return s;
}

MetaSlice load_hash_meta(const std::string & path, int64_t metadata_layer, int64_t slot, int64_t ngram,
                         int64_t n_cols) {
    Json root;
    try {
        root = Json::parse(read_text(path, "hash metadata"));
    } catch (const std::exception & e) {
        fail(std::string("invalid hash metadata JSON in ") + path + ": " + e.what());
    }
    if (root.kind != Json::Obj) fail("hash metadata must be a JSON object: " + path);

    // Nested shape: a per-entry array ("layers"/"ple_entries"/"entries").
    for (const char * key : {"layers", "ple_entries", "entries"}) {
        if (!root.has(key) || root[key].kind != Json::Arr) continue;
        const Json & arr = root[key];
        if (slot < 0 || slot >= (int64_t) arr.a.size()) fail(std::string(key) + "[slot] out of range in hash metadata");
        const Json & e = arr.a[(size_t) slot];
        if (e.kind != Json::Obj) fail("hash metadata entry must be an object");
        for (const char * lk : {"layer", "metadata_layer", "ple_layer"})
            if (e.has(lk) && parse_i64_entry(e[lk], "metadata entry layer") != metadata_layer)
                fail("hash metadata entry layer != metadata_layer");
        return slice_meta_entry(e, "hash metadata entry", ngram, n_cols);
    }

    // Flat shape: concatenated per-layer arrays selected by ple_layers[slot].
    if (!root.has("ple_layers") || root["ple_layers"].kind != Json::Arr)
        fail("hash metadata missing ple_layers array: " + path);
    std::vector<int64_t> layers;
    for (auto & v : root["ple_layers"].a) layers.push_back(parse_i64_entry(v, "ple_layers entry"));
    if (slot < 0 || slot >= (int64_t) layers.size()) fail("ple_layers[slot] out of range in hash metadata");
    if (layers[(size_t) slot] != metadata_layer)
        fail("ple_layers[" + std::to_string(slot) + "]=" + std::to_string(layers[(size_t) slot]) +
             " != metadata_layer=" + std::to_string(metadata_layer));

    const char * mult_key = root.has("layer_multipliers_u64") ? "layer_multipliers_u64" : "layer_multipliers";
    const char * prime_key = root.has("head_vocab_sizes") ? "head_vocab_sizes"
                           : root.has("head_primes")        ? "head_primes"
                                                             : "primes";
    const std::vector<uint64_t> mult = u64_array(root, mult_key, "hash metadata");
    const std::vector<uint64_t> offs = u64_array(root, "head_offsets", "hash metadata");
    const std::vector<uint64_t> primes = u64_array(root, prime_key, "hash metadata");
    const int64_t n_layers = (int64_t) layers.size();
    if ((int64_t) mult.size() != n_layers * ngram)
        fail(std::string("hash metadata multiplier dimension mismatch: ") + mult_key + " has " +
             std::to_string(mult.size()) + " entries, expected ple_layers*ngram=" +
             std::to_string(n_layers * ngram));
    if ((int64_t) offs.size() != n_layers * n_cols || (int64_t) primes.size() != n_layers * n_cols)
        fail("hash metadata head dimension mismatch: head_offsets/head_vocab_sizes must have ple_layers*n_cols=" +
             std::to_string(n_layers * n_cols) + " entries");
    auto slice = [&](const std::vector<uint64_t> & v, int64_t per) {
        return std::vector<uint64_t>(v.begin() + (size_t) (slot * per), v.begin() + (size_t) ((slot + 1) * per));
    };
    return {slice(mult, ngram), slice(offs, n_cols), slice(primes, n_cols)};
}

NemosandConfig load_impl(const std::string & path, const std::string & model_path) {
    NemosandConfig cfg;
    cfg.manifest_path = path;
    {
        const fs::path parent = fs::path(path).parent_path();
        cfg.manifest_dir = parent.empty() ? "." : parent.string();
    }
    Json root;
    try {
        root = Json::parse(read_text(path, "manifest"));
    } catch (const std::exception & e) {
        fail(std::string("invalid manifest JSON in ") + path + ": " + e.what());
    }
    if (root.kind != Json::Obj) fail("manifest must be a JSON object: " + path);
    // Version/layer are preserved for a disabled manifest too, but only after
    // validation: casting an unchecked double (non-finite, fractional, or out
    // of int range) to int is undefined behavior. Guard the assignment with
    // the req_int predicates (finite, integral, in int range -- a subset of
    // its int64 range): a malformed numeral is simply not assigned (leaving
    // 0), so a disabled manifest keeps its exact no-op behavior, while an
    // active manifest still fails cleanly at the req_int checks below.
    auto opt_int = [&](const char * key, int & out) {
        if (!root.has(key) || root[key].kind != Json::Num) return;
        const double n = root[key].n;
        if (!std::isfinite(n) || std::floor(n) != n || n < (double) std::numeric_limits<int>::min() ||
            n > (double) std::numeric_limits<int>::max())
            return;
        out = (int) n;
    };
    opt_int("version", cfg.version);
    opt_int("layer", cfg.layer);

    // Disabled / alpha=0: exact no-op after the enabled/alpha fields.
    if (root.has("runtime") && root["runtime"].kind == Json::Obj) {
        const Json & rt = root["runtime"];
        bool disabled = false;
        double alpha = 0;
        if (rt.has("enabled")) {
            if (rt["enabled"].kind == Json::Bool) disabled = !rt["enabled"].b;
            else if (rt["enabled"].kind == Json::Num) disabled = rt["enabled"].n == 0;
        }
        if (rt.has("alpha") && rt["alpha"].kind == Json::Num && std::isfinite(rt["alpha"].n)) {
            alpha = rt["alpha"].n;
            if (alpha == 0.0) disabled = true;
        }
        if (disabled) {
            cfg.runtime.enabled = false;
            cfg.runtime.alpha = alpha;
            return cfg;
        }
    }

    if (req_int(root, "version", "manifest") != 1) fail("manifest.version must be 1");
    cfg.version = 1;
    const int64_t layer = req_int(root, "layer", "manifest");
    if (layer != 1) fail("manifest.layer must be 1 in this spike, got " + std::to_string(layer));
    cfg.layer = 1;

    const Json & table = req_obj(root, "table", "manifest");
    const Json & hash = req_obj(root, "hash", "manifest");
    const Json & tok = req_obj(root, "tokenizer", "manifest");
    const Json & adapter = req_obj(root, "adapter", "manifest");
    const Json & runtime = req_obj(root, "runtime", "manifest");

    // Table fields.
    cfg.table.path = resolve_rel(cfg.manifest_dir, req_str(table, "path", "table"));
    cfg.table.tensor = req_str(table, "tensor", "table");
    cfg.table.row_base = req_u64(table, "row_base", "table");
    cfg.table.format = table.has("format") ? req_str(table, "format", "table") : "auto";
    if (cfg.table.format != "auto" && cfg.table.format != "mxfp4" && cfg.table.format != "q8_0")
        fail("table.format must be auto, mxfp4 or q8_0, got '" + cfg.table.format + "'");

    // Hash fields.
    cfg.hash.metadata_path = resolve_rel(cfg.manifest_dir, req_str(hash, "metadata", "hash"));
    const int64_t metadata_layer = req_int(hash, "metadata_layer", "hash");
    if (metadata_layer != layer) fail("hash.metadata_layer must equal layer=1 in this spike");
    const int64_t slot = req_int(hash, "slot", "hash");
    if (slot != 0) fail("hash.slot must be 0 in this spike, got " + std::to_string(slot));
    cfg.hash.metadata_layer = (int) metadata_layer;
    cfg.hash.slot = (int) slot;
    const int64_t ngram = req_int(hash, "ngram", "hash");
    const int64_t heads = req_int(hash, "heads", "hash");
    const int64_t head_dim = req_int(hash, "head_dim", "hash");
    if (ngram < 2 || heads < 1 || head_dim < 1) fail("hash ngram/heads/head_dim must be >= 2/1/1");
    cfg.hash.ngram = (int) ngram;
    cfg.hash.heads = (int) heads;
    cfg.hash.head_dim = (int) head_dim;
    cfg.hash.pad_id = req_int(hash, "pad_id", "hash");
    if (cfg.hash.pad_id < 0) fail("hash.pad_id must be nonnegative");
    cfg.hash.pad_mapped = req_int(hash, "pad_mapped", "hash");
    const int64_t window = req_int(hash, "window", "hash");
    if (window < 1) fail("hash.window must be positive");
    cfg.hash.window = (int) window;
    cfg.hash.mode = req_str(hash, "mode", "hash");
    if (cfg.hash.mode != "true" && cfg.hash.mode != "shuffled")
        fail("hash.mode must be 'true' or 'shuffled', got '" + cfg.hash.mode + "'");
    cfg.hash.shuffle_seed = req_u64(hash, "shuffle_seed", "hash");

    const __int128 n_cols_wide = (__int128) (ngram - 1) * heads;
    const __int128 row_dim_wide = n_cols_wide * head_dim;
    if (n_cols_wide < 1 || row_dim_wide < 1 || row_dim_wide > 1000000000)
        fail("derived hash dimensions out of range");
    const int64_t n_cols = (int64_t) n_cols_wide;
    cfg.n_cols = (int) n_cols;
    cfg.row_dim = (int) row_dim_wide;

    // Tokenizer fields.
    cfg.tokenizer.recipient_gguf = resolve_rel(cfg.manifest_dir, req_str(tok, "recipient_gguf", "tokenizer"));
    cfg.tokenizer.donor_gguf = resolve_rel(cfg.manifest_dir, req_str(tok, "donor_gguf", "tokenizer"));
    cfg.tokenizer.token_map_path = resolve_rel(cfg.manifest_dir, req_str(tok, "token_map", "tokenizer"));
    cfg.tokenizer.token_map_size = req_int(tok, "token_map_size", "tokenizer");
    if (cfg.tokenizer.token_map_size <= 0) fail("tokenizer.token_map_size must be positive");
    cfg.tokenizer.token_map_endian = req_str(tok, "token_map_endian", "tokenizer");
    if (cfg.tokenizer.token_map_endian != "little")
        fail("tokenizer.token_map_endian must be 'little', got '" + cfg.tokenizer.token_map_endian + "'");
    if (!tok.has("bridge") || tok["bridge"].kind != Json::Arr || tok["bridge"].a.empty())
        fail("tokenizer.bridge must be a non-empty argv array");
    auto path_arg = [](const std::string & s) {
        return s.find('/') != std::string::npos ||
               (s.size() > 3 && s.compare(s.size() - 3, 3, ".py") == 0);
    };
    std::vector<std::string> bridge_scripts;
    for (size_t i = 0; i < tok["bridge"].a.size(); ++i) {
        const Json & a = tok["bridge"].a[i];
        if (a.kind != Json::Str || a.s.empty()) fail("tokenizer.bridge argv entries must be non-empty strings");
        // argv[0] resolves through PATH; path arguments after it (the bridge
        // script) resolve against the manifest directory, flags and plain
        // arguments pass through untouched.
        if (i == 0 || a.s[0] == '-' || !path_arg(a.s)) cfg.tokenizer.bridge_argv.push_back(a.s);
        else {
            bridge_scripts.push_back(resolve_rel(cfg.manifest_dir, a.s));
            cfg.tokenizer.bridge_argv.push_back(bridge_scripts.back());
        }
    }

    // Adapter fields.
    cfg.adapter.kv_path = resolve_rel(cfg.manifest_dir, req_str(adapter, "kv", "adapter"));
    cfg.adapter.kv_format = req_str(adapter, "kv_format", "adapter");
    if (cfg.adapter.kv_format != "f16") fail("adapter.kv_format must be 'f16' in this spike");
    cfg.adapter.kv_rows = req_int(adapter, "kv_rows", "adapter");
    cfg.adapter.kv_cols = req_int(adapter, "kv_cols", "adapter");
    cfg.adapter.gate_path = resolve_rel(cfg.manifest_dir, req_str(adapter, "gate", "adapter"));
    cfg.adapter.gate_format = req_str(adapter, "gate_format", "adapter");
    if (cfg.adapter.gate_format != "f32") fail("adapter.gate_format must be 'f32' in this spike");
    cfg.adapter.gate_rows = req_int(adapter, "gate_rows", "adapter");
    cfg.adapter.gate_cols = req_int(adapter, "gate_cols", "adapter");
    cfg.adapter.endian = req_str(adapter, "endian", "adapter");
    if (cfg.adapter.endian != "little") fail("adapter.endian must be 'little' in this spike");

    // Runtime fields.
    if (!runtime.has("enabled") || runtime["enabled"].kind != Json::Bool)
        fail("runtime.enabled must be a boolean");
    cfg.runtime.alpha = req_num(runtime, "alpha", "runtime");
    if (!(cfg.runtime.alpha > 0)) fail("runtime.alpha must be positive when enabled");
    cfg.runtime.tau = req_num(runtime, "tau", "runtime");
    cfg.runtime.smooth_temp = req_num(runtime, "smooth_temp", "runtime");
    if (cfg.runtime.tau < 0 || cfg.runtime.smooth_temp < 0)
        fail("runtime.tau and runtime.smooth_temp must be nonnegative");
    cfg.runtime.keep = req_num(runtime, "keep", "runtime");
    if (cfg.runtime.keep != 1.0) fail("runtime.keep must be 1.0 in this spike");
    const double rms_eps = req_num(runtime, "rms_eps", "runtime");
    if (!(rms_eps > 0)) fail("runtime.rms_eps must be positive");
    if (!runtime.has("stream_mask") || runtime["stream_mask"].kind != Json::Arr ||
        runtime["stream_mask"].a.size() != 3)
        fail("runtime.stream_mask must have three entries");
    for (int s = 0; s < 3; ++s) {
        const Json & v = runtime["stream_mask"].a[s];
        if (v.kind != Json::Num || !std::isfinite(v.n) || v.n < 0 || v.n > 1)
            fail("runtime.stream_mask entries must be finite values in [0,1]");
        cfg.runtime.stream_mask[s] = v.n;
    }
    const int64_t think_mode = req_int(runtime, "think_bridge_mode", "runtime");
    if (think_mode != 0) fail("runtime.think_bridge_mode must be 0 in this spike");
    cfg.runtime.think_bridge_mode = 0;

    // Every referenced regular file must exist before any GGUF is opened.
    const uint64_t table_size = stat_regular(cfg.table.path, "table");
    stat_regular(cfg.hash.metadata_path, "hash metadata");
    stat_regular(cfg.tokenizer.recipient_gguf, "recipient");
    stat_regular(cfg.tokenizer.donor_gguf, "donor");
    const uint64_t token_map_bytes = stat_regular(cfg.tokenizer.token_map_path, "token_map");
    const uint64_t kv_bytes = stat_regular(cfg.adapter.kv_path, "adapter kv");
    const uint64_t gate_bytes = stat_regular(cfg.adapter.gate_path, "adapter gate");
    for (const auto & script : bridge_scripts) stat_regular(script, "bridge script");

    // Recipient shapes: from the --model file when given, else the recipient GGUF.
    VocabInfo recipient = read_vocab(cfg.tokenizer.recipient_gguf, "recipient", model_path.empty());
    VocabInfo shapes = recipient;
    if (!model_path.empty()) {
        VocabInfo model = read_vocab(model_path, "model", true);
        if (!same_file(cfg.tokenizer.recipient_gguf, model_path)) check_same_tokenizer(recipient, model);
        shapes = model;
    }
    const VocabInfo donor = read_vocab(cfg.tokenizer.donor_gguf, "donor", false);
    cfg.hidden_dim = (int) shapes.hidden_dim;
    cfg.streams = (int) shapes.streams;
    cfg.recipient_vocab = recipient.vocab;
    cfg.donor_vocab = donor.vocab;

    // Declared adapter shapes must match the recipient-derived ones exactly.
    const int64_t E = (int64_t) shapes.hidden_dim;
    const int64_t streams = (int64_t) shapes.streams;
    if (cfg.adapter.kv_rows != (streams + 1) * E || cfg.adapter.kv_cols != row_dim_wide ||
        cfg.adapter.gate_rows != streams || cfg.adapter.gate_cols != E)
        fail("declared adapter shapes (kv_rows=" + std::to_string(cfg.adapter.kv_rows) +
             " kv_cols=" + std::to_string(cfg.adapter.kv_cols) + " gate_rows=" +
             std::to_string(cfg.adapter.gate_rows) + " gate_cols=" + std::to_string(cfg.adapter.gate_cols) +
             ") do not match the derived shapes (kv_rows=" + std::to_string((streams + 1) * E) +
             " kv_cols=" + std::to_string((int64_t) row_dim_wide) + " gate_rows=" + std::to_string(streams) +
             " gate_cols=" + std::to_string(E) + ")");
    // The gate uses the recipient model's validated epsilon.
    const double eps_tol = 1e-9 + 1e-6 * std::max(std::fabs(rms_eps), std::fabs(shapes.rms_eps));
    if (std::fabs(rms_eps - shapes.rms_eps) > eps_tol)
        fail("runtime.rms_eps=" + std::to_string(rms_eps) +
             " != recipient nemochonk.attention.layer_norm_rms_epsilon " + std::to_string(shapes.rms_eps));
    cfg.runtime.rms_eps = shapes.rms_eps;

    // Table tensor: type, shape, format, complete payload, global row range.
    const TensorRef * tensor = nullptr;
    uint64_t tensor_rows = 0;
    {
        GgufModel g;
        try {
            g.open_metadata(cfg.table.path);
        } catch (const std::exception & e) {
            fail(std::string("table GGUF metadata unreadable: ") + cfg.table.path + " (" + e.what() + ")");
        }
        tensor = g.find(cfg.table.tensor);
        if (!tensor) fail("table tensor not found: " + cfg.table.tensor + " in " + cfg.table.path);
        const bool mx = tensor->type == GGML_TYPE_MXFP4, q8 = tensor->type == GGML_TYPE_Q8_0;
        if (!mx && !q8)
            fail("table tensor '" + cfg.table.tensor + "' has unsupported type " +
                 std::string(ggml_type_name((ggml_type) tensor->type)) + " (expected MXFP4 or Q8_0)");
        if ((cfg.table.format == "mxfp4" && !mx) || (cfg.table.format == "q8_0" && !q8))
            fail("table format mismatch: manifest format '" + cfg.table.format + "' but tensor type is " +
                 std::string(ggml_type_name((ggml_type) tensor->type)));
        if (tensor->n_dims != 2 || tensor->ne[2] != 1 || tensor->ne[3] != 1 || tensor->ne[0] != head_dim ||
            tensor->ne[1] <= 0)
            fail("table tensor shape mismatch: '" + cfg.table.tensor + "' is [" +
                 std::to_string(tensor->ne[0]) + " x " + std::to_string(tensor->ne[1]) +
                 "], expected head_dim=" + std::to_string(head_dim) + " columns");
        tensor_rows = (uint64_t) tensor->ne[1];
        const __int128 want_bytes = (__int128) tensor_rows * ggml_row_size(tensor->type, tensor->ne[0]);
        if (want_bytes != (__int128) tensor->nbytes)
            fail("table tensor row bytes mismatch for '" + cfg.table.tensor + "'");
        if ((__int128) tensor->file_offset + tensor->nbytes > table_size)
            fail("table tensor out of file bounds (incomplete table file): " + cfg.table.path);
        if ((__int128) cfg.table.row_base + tensor_rows > std::numeric_limits<uint64_t>::max())
            fail("table row_base + rows overflows the global row range");
    }

    // Hash buckets must lie inside the tensor's global row range.
    const MetaSlice meta = load_hash_meta(cfg.hash.metadata_path, metadata_layer, slot, ngram, n_cols);
    cfg.hash.multipliers = meta.multipliers;
    cfg.hash.head_offsets = meta.offsets;
    cfg.hash.head_primes = meta.primes;
    for (int64_t j = 0; j < n_cols; ++j) {
        const uint64_t off = meta.offsets[(size_t) j], prime = meta.primes[(size_t) j];
        if (prime < 1) fail("hash head prime must be positive at head " + std::to_string(j));
        if ((__int128) off < cfg.table.row_base ||
            (__int128) off + prime > (__int128) cfg.table.row_base + tensor_rows)
            fail("hash bucket row range [" + std::to_string(off) + ", " +
                 i128_str((__int128) off + prime) + ") at head " + std::to_string(j) +
                 " lies outside the table global row range [" + std::to_string(cfg.table.row_base) + ", " +
                 i128_str((__int128) cfg.table.row_base + tensor_rows) + ")");
    }

    // Token map: exact int64 size, -1 or a donor-vocabulary id, pad agreement.
    if ((__int128) cfg.tokenizer.token_map_size * 8 != token_map_bytes)
        fail("token_map file bytes mismatch: " + cfg.tokenizer.token_map_path + " is " +
             std::to_string(token_map_bytes) + " bytes, expected token_map_size*8=" +
             i128_str((__int128) cfg.tokenizer.token_map_size * 8));
    {
        std::ifstream in(cfg.tokenizer.token_map_path, std::ios::binary);
        if (!in) fail("cannot read token_map file: " + cfg.tokenizer.token_map_path);
        std::vector<uint8_t> bytes((size_t) token_map_bytes);
        if (token_map_bytes && !in.read((char *) bytes.data(), (std::streamsize) bytes.size()))
            fail("cannot read token_map file: " + cfg.tokenizer.token_map_path);
        auto entry = [&](int64_t i) {
            uint64_t u = 0;
            for (int b = 0; b < 8; ++b) u |= (uint64_t) bytes[(size_t) i * 8 + b] << (8 * b);  // little endian
            return (int64_t) u;
        };
        for (int64_t i = 0; i < cfg.tokenizer.token_map_size; ++i) {
            const int64_t v = entry(i);
            if (v != -1 && (v < 0 || v >= donor.vocab))
                fail("token_map entry " + std::to_string(i) + "=" + std::to_string(v) +
                     " is neither -1 nor within the donor vocabulary (" + std::to_string(donor.vocab) + ")");
        }
        if (cfg.hash.pad_id < cfg.tokenizer.token_map_size &&
            entry(cfg.hash.pad_id) != cfg.hash.pad_mapped)
            fail("token_map[pad_id]=" + std::to_string(entry(cfg.hash.pad_id)) +
                 " != hash.pad_mapped=" + std::to_string(cfg.hash.pad_mapped));
    }

    // Raw adapter byte counts for the declared (== derived) shapes.
    if ((__int128) cfg.adapter.kv_rows * cfg.adapter.kv_cols * 2 != kv_bytes)
        fail("adapter kv file bytes mismatch: " + cfg.adapter.kv_path + " is " + std::to_string(kv_bytes) +
             " bytes, expected kv_rows*kv_cols*2");
    if ((__int128) cfg.adapter.gate_rows * cfg.adapter.gate_cols * 4 != gate_bytes)
        fail("adapter gate file bytes mismatch: " + cfg.adapter.gate_path + " is " +
             std::to_string(gate_bytes) + " bytes, expected gate_rows*gate_cols*4");

    cfg.runtime.enabled = true;
    return cfg;
}

}  // namespace

std::string resolve_nemosand_manifest(const char * cli, const char * env) {
    if (cli && *cli) return cli;
    if (env && *env) return env;
    return "";
}

NemosandConfig load_nemosand_manifest(const std::string & path) { return load_impl(path, ""); }

NemosandConfig load_nemosand_manifest(const std::string & path, const std::string & model_path) {
    return load_impl(path, model_path);
}

}  // namespace bnk
