// The engine for the model's architecture: the MoE engine (qwen4exp) or the dense one (qwen35).
// Shared by bnk (bnk_main.cpp) and bnk-bench (bnk_bench.cpp) so both build engines identically.
// The definition lives in make_engine.cpp; this header carries only the declaration.
#pragma once

#include <memory>
#include <string>

#include "engine/engine.h"
#include "engine/engine_api.h"

namespace bnk {

std::unique_ptr<EngineApi> make_engine(const std::string & model, const EngineOptions & opt);

}  // namespace bnk
