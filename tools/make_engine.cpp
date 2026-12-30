#include "make_engine.h"

#include <cstdlib>

#include "dense/dense_engine.h"
#include "deepseek/ds_engine.h"
#include "inkling/ink_engine.h"
#include "chonk/chonk_engine.h"
#include "muse/muse_engine.h"

namespace bnk {

std::unique_ptr<EngineApi> make_engine(const std::string & model, const EngineOptions & opt) {
    std::string arch;
    {
        GgufModel g;
        g.open(model);
        arch = g.get_str("general.architecture");
    }
    if (arch == "qwen35") {
        auto e = std::make_unique<DenseEngine>();
        e->load(model, opt);
        return e;
    }
    if (!opt.lora.empty()) throw std::runtime_error("--lora: only the dense engine (qwen35) applies adapters; this model is " + arch);
    if (arch == "inkling2_loop") {   // docs/INKLING-PLAN.md
        auto e = std::make_unique<InkEngine>();
        e->load(model, opt);
        return e;
    }
    if (arch == "nemochonk") {   // Mistral 5 Nano: docs/NEMOCHONK.md
        if ((opt.kv8 || opt.kv_mode == 1) && !getenv("BNK_CHONK_Q8")) setenv("BNK_CHONK_Q8", "1", 0);
        auto e = std::make_unique<ChonkEngine>();
        e->load(model, opt);
        return e;
    }
    if (arch == "muse-glimmer") {   // Meta Muse-Glimmer-1.5-30B: src/muse
        auto e = std::make_unique<MuseEngine>();
        e->load(model, opt);
        return e;
    }
    if (arch == "deepseek41") {   // docs/DEEPSEEK.md; --ple-gguf names the Engram file (default: beside the model)
        auto e = std::make_unique<DsEngine>();
        e->load(model, opt);
        return e;
    }
    auto e = std::make_unique<Engine>();
    e->load(model, opt);
    return e;
}

}  // namespace bnk
