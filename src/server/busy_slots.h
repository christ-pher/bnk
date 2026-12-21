#pragma once

#include <vector>

namespace bnk {

// The request being admitted is not in active until its entire prompt has been read.
template<class Requests, class Request>
std::vector<int> busy_slots(const Requests & active, const Request * reader) {
    std::vector<int> slots;
    for (const auto & a : active) slots.push_back(a->slot);
    if (reader) slots.push_back(reader->slot);
    return slots;
}

}  // namespace bnk
