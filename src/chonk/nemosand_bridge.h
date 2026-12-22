// NemoSand retokenization bridge: recipient-window context construction and
// the persistent Python bridge process (serve/nemosand_bridge.py).
//
// A context carries the last `window` recipient ids ending at one current
// token, built from ConvSlot::history plus the current run window without
// mutating the history. The bridge process is stateless: native code sends
// every context afresh and lets the engine append history once after a run,
// so generated tokens enter the next request through the recipient history.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <sys/types.h>

#include "chonk/nemosand_config.h"

namespace bnk {

struct NemosandContext {
    int32_t global_pos = 0;
    std::vector<int32_t> ids;  // recipient ids ending at the current token
};

struct NemosandDonorItem {
    int32_t pos = 0;           // context-relative index of the current token
    int32_t global_pos = 0;
    bool dead = false;
    std::vector<int32_t> donor;  // donor token ids (empty when dead)
};

// Builds one bounded context per token in tokens[0, n_tokens): the context
// for local token t is the last min(window, pos0+t+1) ids of
// history+tokens[0..t], with global_pos = pos0+t. Throws unless
// pos0 == history.size(). The history is never modified.
std::vector<NemosandContext> nemosand_build_contexts(const std::vector<int32_t> & history,
                                                     const int32_t * tokens, int32_t n_tokens,
                                                     int32_t pos0, int32_t window);
std::vector<NemosandContext> nemosand_build_contexts(const std::vector<int32_t> & history,
                                                     const std::vector<int32_t> & tokens, int32_t pos0,
                                                     int32_t window);

// The persistent bridge process. The manifest constructor appends the
// manifest path to cfg.tokenizer.bridge_argv and throws without starting
// anything when the config is disabled. The argv constructor appends
// manifest_path (when non-empty) after argv; argv[0] resolves through PATH.
// Destruction closes the child's stdin and reaps it with waitpid on the
// recorded pid.
class NemosandBridge {
public:
    explicit NemosandBridge(const NemosandConfig & cfg);
    NemosandBridge(std::vector<std::string> argv, std::string manifest_path, int32_t window,
                   int64_t recipient_vocab = 0, int64_t donor_vocab = 0);
    ~NemosandBridge();

    NemosandBridge(const NemosandBridge &) = delete;
    NemosandBridge & operator=(const NemosandBridge &) = delete;
    NemosandBridge(NemosandBridge && other) noexcept;
    NemosandBridge & operator=(NemosandBridge && other) noexcept;

    // Sends one request ({"id":N,"items":[...]}) and returns the donor items
    // in request order after validating the response id, both position
    // fields, the item count, and every donor id bound.
    std::vector<NemosandDonorItem> request(const std::vector<NemosandContext> & contexts);

    pid_t pid() const { return pid_; }

private:
    void start(std::vector<std::string> argv);
    void close_child() noexcept;

    std::FILE * to_child_ = nullptr;
    std::FILE * from_child_ = nullptr;
    pid_t pid_ = -1;
    int32_t window_ = 0;
    int64_t recipient_vocab_ = 0;  // 0 = unknown (no native range check)
    int64_t donor_vocab_ = 0;      // 0 = unknown (only negativity is checked)
    uint64_t next_id_ = 1;
};

}  // namespace bnk
