// CPU-only: c++ -std=c++17 -Isrc tests/test_busy_slots.cpp -o test_busy_slots
#include "server/busy_slots.h"

#include <cstdio>
#include <memory>

struct Request { int slot; };

int main() {
    std::vector<std::unique_ptr<Request>> active;
    active.push_back(std::make_unique<Request>(Request{0}));
    active.push_back(std::make_unique<Request>(Request{1}));
    Request reader{2};
    Request * shown = &reader;
    auto check = [&](std::vector<int> expected) {
        return bnk::busy_slots(active, shown) == expected;
    };

    // Both decoders can finish inside the reader's prefill progress callback.
    if (!check({0, 1, 2})) return 1;
    active.erase(active.begin());
    if (!check({1, 2})) {
        std::fprintf(stderr, "The remaining decoder and the reader must both stay busy\n");
        return 1;
    }
    // If admission ends immediately the remaining decoder is still busy.
    shown = nullptr;
    if (!check({1})) return 1;
    shown = &reader;
    active.clear();
    if (!check({2})) return 1;
    shown = nullptr;
    if (!check({})) return 1;
    active.push_back(std::make_unique<Request>(reader));
    return check({2}) ? 0 : 1;
}
