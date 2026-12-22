#include "chonk/nemosand_bridge.h"

#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <sys/wait.h>
#include <unistd.h>

#include "server/json.h"

namespace bnk {
namespace {

[[noreturn]] void fail(const std::string & msg) { throw std::runtime_error("nemosand bridge: " + msg); }

bool json_int(const Json & v, int64_t & out) {
    if (v.kind != Json::Num || !std::isfinite(v.n) || std::floor(v.n) != v.n ||
        v.n < (double) std::numeric_limits<int64_t>::min() || v.n >= 9223372036854775808.0)
        return false;
    out = (int64_t) v.n;
    return true;
}

int64_t req_int(const Json & obj, const char * key, const std::string & ctx) {
    int64_t v = 0;
    if (!obj.has(key) || !json_int(obj[key], v)) fail(ctx + "." + key + " must be an integer");
    return v;
}

}  // namespace

std::vector<NemosandContext> nemosand_build_contexts(const std::vector<int32_t> & history,
                                                     const int32_t * tokens, int32_t n_tokens,
                                                     int32_t pos0, int32_t window) {
    if (window < 1) fail("hash window must be positive, got " + std::to_string(window));
    if (n_tokens < 0) fail("n_tokens must be nonnegative, got " + std::to_string(n_tokens));
    if (n_tokens > 0 && tokens == nullptr) fail("tokens must not be null when n_tokens is positive");
    if (history.size() > (size_t) std::numeric_limits<int32_t>::max())
        fail("history size exceeds the int32 position range");
    if (pos0 < 0 || (int64_t) pos0 != (int64_t) history.size())
        fail("pos0=" + std::to_string(pos0) + " does not match history size " +
             std::to_string(history.size()));

    std::vector<NemosandContext> out;
    out.reserve((size_t) n_tokens);
    for (int32_t t = 0; t < n_tokens; ++t) {
        const int64_t global = (int64_t) pos0 + t;
        if (global > std::numeric_limits<int32_t>::max())
            fail("global position exceeds the int32 range at local token " + std::to_string(t));
        int64_t start = global - (window - 1);  // combined history+current index of the suffix start
        if (start < 0) start = 0;
        NemosandContext ctx;
        ctx.global_pos = (int32_t) global;
        ctx.ids.reserve((size_t) (global - start + 1));
        for (int64_t i = start; i <= global; ++i)
            ctx.ids.push_back(i < pos0 ? history[(size_t) i] : tokens[(size_t) (i - pos0)]);
        out.push_back(std::move(ctx));
    }
    return out;
}

std::vector<NemosandContext> nemosand_build_contexts(const std::vector<int32_t> & history,
                                                     const std::vector<int32_t> & tokens, int32_t pos0,
                                                     int32_t window) {
    if (tokens.size() > (size_t) std::numeric_limits<int32_t>::max())
        fail("token count exceeds the int32 range");
    return nemosand_build_contexts(history, tokens.data(), (int32_t) tokens.size(), pos0, window);
}

NemosandBridge::NemosandBridge(const NemosandConfig & cfg) {
    if (!cfg.active())
        fail("sidecar is not enabled (runtime.enabled=false or alpha=0); the bridge process is not started");
    if (cfg.runtime.think_bridge_mode != 0)
        fail("think_bridge_mode must be 0 in this spike, got " +
             std::to_string(cfg.runtime.think_bridge_mode));
    if (cfg.tokenizer.bridge_argv.empty()) fail("tokenizer.bridge argv is empty in the manifest");
    if (cfg.hash.window < 1) fail("hash window must be positive, got " + std::to_string(cfg.hash.window));
    std::vector<std::string> argv = cfg.tokenizer.bridge_argv;
    argv.push_back(cfg.manifest_path);  // the manifest path is the bridge process's only argument
    window_ = cfg.hash.window;
    recipient_vocab_ = cfg.recipient_vocab;
    donor_vocab_ = cfg.donor_vocab;
    start(std::move(argv));
}

NemosandBridge::NemosandBridge(std::vector<std::string> argv, std::string manifest_path, int32_t window,
                               int64_t recipient_vocab, int64_t donor_vocab)
    : window_(window), recipient_vocab_(recipient_vocab), donor_vocab_(donor_vocab) {
    if (argv.empty()) fail("bridge argv is empty");
    if (window_ < 1) fail("hash window must be positive, got " + std::to_string(window_));
    if (!manifest_path.empty()) argv.push_back(std::move(manifest_path));
    start(std::move(argv));
}

NemosandBridge::~NemosandBridge() { close_child(); }

NemosandBridge::NemosandBridge(NemosandBridge && other) noexcept
    : to_child_(other.to_child_),
      from_child_(other.from_child_),
      pid_(other.pid_),
      window_(other.window_),
      recipient_vocab_(other.recipient_vocab_),
      donor_vocab_(other.donor_vocab_),
      next_id_(other.next_id_) {
    other.to_child_ = nullptr;
    other.from_child_ = nullptr;
    other.pid_ = -1;
}

NemosandBridge & NemosandBridge::operator=(NemosandBridge && other) noexcept {
    if (this != &other) {
        close_child();
        to_child_ = other.to_child_;
        from_child_ = other.from_child_;
        pid_ = other.pid_;
        window_ = other.window_;
        recipient_vocab_ = other.recipient_vocab_;
        donor_vocab_ = other.donor_vocab_;
        next_id_ = other.next_id_;
        other.to_child_ = nullptr;
        other.from_child_ = nullptr;
        other.pid_ = -1;
    }
    return *this;
}

void NemosandBridge::start(std::vector<std::string> argv) {
    // A dead bridge must surface as an EPIPE error from request(), not as a
    // SIGPIPE that kills the host engine process.
    std::signal(SIGPIPE, SIG_IGN);

    int to_child[2] = {-1, -1}, from_child[2] = {-1, -1};
    if (::pipe(to_child) != 0 || ::pipe(from_child) != 0)
        fail(std::string("cannot create bridge pipes: ") + std::strerror(errno));

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(to_child[0]); ::close(to_child[1]);
        ::close(from_child[0]); ::close(from_child[1]);
        fail(std::string("cannot fork the bridge process: ") + std::strerror(errno));
    }
    if (pid == 0) {
        if (::dup2(to_child[0], STDIN_FILENO) < 0 || ::dup2(from_child[1], STDOUT_FILENO) < 0) _exit(127);
        ::close(to_child[0]); ::close(to_child[1]);
        ::close(from_child[0]); ::close(from_child[1]);
        std::vector<char *> args;
        args.reserve(argv.size() + 1);
        for (auto & a : argv) args.push_back(a.data());
        args.push_back(nullptr);
        ::execvp(args[0], args.data());  // argv[0] resolves through PATH
        _exit(127);
    }
    ::close(to_child[0]);
    ::close(from_child[1]);
    pid_ = pid;
    to_child_ = ::fdopen(to_child[1], "w");
    from_child_ = ::fdopen(from_child[0], "r");
    if (!to_child_ || !from_child_) {
        close_child();
        fail("cannot open bridge stdio streams");
    }
    ::setvbuf(to_child_, nullptr, _IOLBF, 0);
}

void NemosandBridge::close_child() noexcept {
    std::FILE * to = to_child_;
    std::FILE * from = from_child_;
    to_child_ = nullptr;
    from_child_ = nullptr;
    if (to) std::fclose(to);  // closing stdin lets a well-behaved bridge exit on EOF
    if (from) std::fclose(from);
    if (pid_ > 0) {
        int status = 0;
        pid_t rc;
        while ((rc = ::waitpid(pid_, &status, 0)) < 0 && errno == EINTR) {
        }
        (void) rc;
        pid_ = -1;
    }
}

std::vector<NemosandDonorItem> NemosandBridge::request(const std::vector<NemosandContext> & contexts) {
    if (contexts.empty()) return {};
    if (!to_child_ || !from_child_ || pid_ <= 0) fail("bridge process is not running");

    for (const NemosandContext & ctx : contexts) {
        if (ctx.ids.empty())
            fail("empty context at global_pos " + std::to_string(ctx.global_pos));
        if ((int64_t) ctx.ids.size() > window_)
            fail("context length " + std::to_string(ctx.ids.size()) +
                 " exceeds the hash window " + std::to_string(window_) + " at global_pos " +
                 std::to_string(ctx.global_pos));
        if (ctx.global_pos < 0)
            fail("invalid global_pos " + std::to_string(ctx.global_pos));
        if (recipient_vocab_ > 0) {
            for (int32_t id : ctx.ids) {
                // Negative ids are image placeholders (is_image_id): the bridge
                // treats them as suffix breaks / dead current tokens, so they
                // pass through instead of failing the range check.
                if (id >= recipient_vocab_)
                    fail("recipient token id " + std::to_string(id) + " out of range [0, " +
                         std::to_string(recipient_vocab_) + ") at global_pos " +
                         std::to_string(ctx.global_pos));
            }
        }
    }

    const uint64_t id = next_id_++;
    std::ostringstream os;
    os << "{\"id\":" << id << ",\"items\":[";
    for (size_t i = 0; i < contexts.size(); ++i) {
        const NemosandContext & ctx = contexts[i];
        if (i) os << ',';
        os << "{\"pos\":" << (ctx.ids.size() - 1) << ",\"global_pos\":" << ctx.global_pos << ",\"context\":[";
        for (size_t j = 0; j < ctx.ids.size(); ++j) os << (j ? "," : "") << ctx.ids[j];
        os << "]}";
    }
    os << "]}\n";
    const std::string line = os.str();
    if (std::fputs(line.c_str(), to_child_) == EOF || std::fflush(to_child_) != 0)
        fail("failed to write the request to the bridge process (pid " + std::to_string((long long) pid_) +
             "): " + std::strerror(errno));

    char * buf = nullptr;
    size_t cap = 0;
    const ssize_t n_read = ::getline(&buf, &cap, from_child_);
    if (n_read < 0) {
        std::free(buf);
        fail("the bridge process closed the stream without a response (pid " +
             std::to_string((long long) pid_) + ")");
    }
    const std::string text(buf, (size_t) n_read);
    std::free(buf);

    Json resp;
    try {
        resp = Json::parse(text);
    } catch (const std::exception & e) {
        fail(std::string("invalid JSON response: ") + e.what());
    }
    if (resp.kind != Json::Obj) fail("response must be a JSON object");
    const int64_t resp_id = req_int(resp, "id", "response");
    if (resp_id < 0 || (uint64_t) resp_id != id)
        fail("response id mismatch: got " + std::to_string(resp_id) + ", want " + std::to_string(id));
    if (resp.has("error")) {
        const std::string msg = resp["error"].kind == Json::Str ? resp["error"].s : std::string("unknown error");
        fail("bridge error: " + msg);
    }
    if (!resp.has("items") || resp["items"].kind != Json::Arr || resp["items"].a.size() != contexts.size())
        fail("response item count does not match the request count (" +
             std::to_string(contexts.size()) + ")");

    std::vector<NemosandDonorItem> out;
    out.reserve(contexts.size());
    for (size_t i = 0; i < contexts.size(); ++i) {
        const Json & item = resp["items"].a[i];
        const std::string ctx = "response item " + std::to_string(i);
        if (item.kind != Json::Obj) fail(ctx + " must be an object");
        const int64_t pos = req_int(item, "pos", ctx);
        const int64_t want_pos = (int64_t) contexts[i].ids.size() - 1;
        if (pos != want_pos)
            fail(ctx + " pos mismatch: got " + std::to_string(pos) + ", want " + std::to_string(want_pos));
        const int64_t global_pos = req_int(item, "global_pos", ctx);
        if (global_pos != contexts[i].global_pos)
            fail(ctx + " global_pos mismatch: got " + std::to_string(global_pos) + ", want " +
                 std::to_string(contexts[i].global_pos));
        if (!item.has("dead") || item["dead"].kind != Json::Bool) fail(ctx + ".dead must be a boolean");
        if (!item.has("donor") || item["donor"].kind != Json::Arr) fail(ctx + ".donor must be an array");

        NemosandDonorItem done;
        done.pos = (int32_t) pos;
        done.global_pos = (int32_t) global_pos;
        done.dead = item["dead"].b;
        for (const Json & d : item["donor"].a) {
            int64_t v = 0;
            if (!json_int(d, v) || v < std::numeric_limits<int32_t>::min() ||
                v > std::numeric_limits<int32_t>::max())
                fail(ctx + ".donor entries must be integers");
            if (v < 0 || (donor_vocab_ > 0 && v >= donor_vocab_))
                fail(ctx + " donor id " + std::to_string(v) + " out of bounds");
            done.donor.push_back((int32_t) v);
        }
        if (done.dead && !done.donor.empty()) fail(ctx + " is dead but carries donor ids");
        if (!done.dead && done.donor.empty()) fail(ctx + " is not dead but carries no donor ids");
        out.push_back(std::move(done));
    }
    return out;
}

}  // namespace bnk
