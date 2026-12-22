// test_chonk MODEL TOKENS REF_IDS OUT [prefill|decode|verify] [P] [--streams STREAMS_OUT]
// Runs the NemoChonk engine over the token ids in TOKENS and writes, for tools/chonk_cmp.py to compare with the CPU
// reference (tools/chonk_ref.py --out):
//   OUT: per position, our log-probabilities at the reference's 64 top ids (REF_IDS: int32 [N][64]), our argmax and
//   the log-probability of the next token: float [N][64], int32 [N], float [N] (the last row's NLL is 0).
// prefill: the prompt path over every token; decode: the first P tokens as a prompt, the rest one token at a time;
// verify: the rest in windows of 8, each committed in part (as a speculative decode would) and the remainder read
// again. --streams: the residual streams after every block of a prefill (float [blocks][N][3][E]).
//
// NemoSand spike mode (tools/nemosand_check.py): selected when --nemosand-manifest/--manifest or
// BNK_NEMOSAND_MANIFEST names a manifest, or the named --model/--mode form is used:
//   test_chonk --model MODEL --tokens TOKENS --manifest MANIFEST --mode prefill|decode [--prompt P] --streams OUT
// One GPU, one slot, eager execution, no MTP/parking, and no Generator: prefill runs through
// ChonkEngine::prefill, decode prefills the first P tokens then forwards one token at a time
// (forward(..., 1, true)), and each window's residual-stream dump is appended to --streams before
// the next window clears it. REF_IDS/OUT are not used in this mode (a residual-only
// BNK_CHONK_BLOCKS load has no head). Without a manifest in any form the modes above run unchanged.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

#include "chonk/chonk_engine.h"

using namespace bnk;

int main(int argc, char ** argv) {
    auto usage = []() {
        fprintf(stderr,
                "usage: test_chonk MODEL TOKENS REF_IDS OUT [prefill|decode|verify] [P] [--streams FILE]\n"
                "       test_chonk --model MODEL --tokens TOKENS [--nemosand-manifest FILE] --mode prefill|decode "
                "[--prompt P] --streams FILE\n");
    };
    std::string streams_out, cli_manifest, named_model, named_tokens, named_ref, named_out, named_mode;
    int named_prompt = -1;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "test_chonk: %s needs a value\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        const char * v = nullptr;
        if (a == "--streams") {
            if (!(v = value("--streams"))) return 1;
            streams_out = v;
        } else if (a == "--nemosand-manifest" || a == "--manifest") {
            if (!(v = value("--nemosand-manifest"))) return 1;
            cli_manifest = v;
        } else if (a == "--model") {
            if (!(v = value("--model"))) return 1;
            named_model = v;
        } else if (a == "--tokens") {
            if (!(v = value("--tokens"))) return 1;
            named_tokens = v;
        } else if (a == "--ref" || a == "--ref-ids") {
            if (!(v = value("--ref"))) return 1;
            named_ref = v;
        } else if (a == "--out") {
            if (!(v = value("--out"))) return 1;
            named_out = v;
        } else if (a == "--mode") {
            if (!(v = value("--mode"))) return 1;
            named_mode = v;
        } else if (a == "--prompt" || a == "--P") {
            if (!(v = value("--prompt"))) return 1;
            named_prompt = atoi(v);
        } else if (a.rfind("--", 0) == 0) {
            fprintf(stderr, "test_chonk: unknown option %s\n", a.c_str());
            usage();
            return 1;
        } else {
            pos.push_back(a);
        }
    }
    const std::string manifest = resolve_nemosand_manifest(cli_manifest.c_str(), getenv("BNK_NEMOSAND_MANIFEST"));
    const bool spike = !manifest.empty() || !named_model.empty() || !named_mode.empty();
    // Positional fields fill whichever named fields are absent, in MODEL TOKENS REF OUT MODE P order.
    size_t pi = 0;
    auto take_pos = [&]() -> std::string { return pi < pos.size() ? pos[pi++] : std::string(); };
    const std::string model_path = !named_model.empty() ? named_model : take_pos();
    const std::string tokens_path = !named_tokens.empty() ? named_tokens : take_pos();
    const std::string ref_path = !named_ref.empty() ? named_ref : take_pos();
    const std::string out_path = !named_out.empty() ? named_out : take_pos();
    std::string mode = !named_mode.empty() ? named_mode : take_pos();
    if (mode.empty()) mode = "prefill";
    int P = named_prompt >= 0 ? named_prompt : (pi < pos.size() ? atoi(pos[pi].c_str()) : -1);
    if (model_path.empty() || tokens_path.empty() || (!spike && (ref_path.empty() || out_path.empty()))) {
        usage();
        return 1;
    }
    std::vector<int32_t> toks;
    {
        std::ifstream f(tokens_path);
        std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (char & ch : all) if (ch == ',') ch = ' ';
        size_t i = 0;
        while (i < all.size()) {
            char * end = nullptr;
            const long v = strtol(all.c_str() + i, &end, 10);
            if (end == all.c_str() + i) { ++i; continue; }
            toks.push_back((int32_t) v);
            i = end - all.c_str();
        }
    }
    const int N = (int) toks.size();
    if (P < 0) P = std::min(N - 1, 16);
    if (spike) {
        if (toks.empty() || (mode != "prefill" && mode != "decode") || streams_out.empty() ||
            (mode == "decode" && (P < 1 || P > N))) {
            fprintf(stderr,
                    "test_chonk (nemosand spike): --mode prefill|decode, a non-empty --tokens file and "
                    "--streams OUT are required, and decode needs 1 <= --prompt <= %d (got mode '%s', P=%d)\n",
                    N, mode.c_str(), P);
            return 1;
        }
    }
    std::vector<int32_t> ref_ids;
    if (!spike) {
        ref_ids.assign((size_t) N * 64, 0);
        FILE * f = fopen(ref_path.c_str(), "rb");
        if (!f || fread(ref_ids.data(), 4, ref_ids.size(), f) != ref_ids.size()) {
            fprintf(stderr, "cannot read %s\n", ref_path.c_str());
            return 1;
        }
        fclose(f);
    }
    EngineOptions opt;
    opt.max_ctx = std::max(4096, (N + 255) / 256 * 256 + 256);
    opt.verbose = true;
    if (spike) {
        opt.gpus = {0};
        opt.slots = 1;
        opt.use_graphs = false;
        opt.park_gib = 0;
        opt.mtp = "off";
        opt.nemosand_manifest = manifest;
    }
    ChonkEngine eng;
    try {
        eng.load(model_path, opt);
    } catch (const std::exception & e) {
        if (!spike) throw;
        fprintf(stderr, "test_chonk (nemosand spike): %s\n", e.what());
        return 1;
    }
    if (spike) {
        // Direct driver (no Generator): prefill the prompt, then one single-token forward per
        // decode token, appending each window's stream dump before the next window clears it.
        FILE * sf = fopen(streams_out.c_str(), "wb");
        if (!sf) {
            fprintf(stderr, "test_chonk (nemosand spike): cannot open %s for writing\n", streams_out.c_str());
            return 1;
        }
        eng.dump_streams = true;
        size_t windows = 0, blocks_written = 0;
        auto flush_streams = [&]() {
            for (const auto & s : eng.streams_dump) {
                fwrite(s.data(), 4, s.size(), sf);
                ++blocks_written;
            }
            eng.streams_dump.clear();
            fflush(sf);
            ++windows;
        };
        try {
            if (mode == "prefill") {
                eng.prefill(toks);
                flush_streams();
            } else {
                eng.prefill(std::vector<int32_t>(toks.begin(), toks.begin() + P));
                flush_streams();
                for (int p = P; p < N; ++p) {
                    eng.forward(&toks[p], 1, true);
                    flush_streams();
                }
            }
        } catch (const std::exception & e) {
            fclose(sf);
            fprintf(stderr, "test_chonk (nemosand spike): %s\n", e.what());
            return 1;
        }
        fclose(sf);
        printf("nemosand spike %s: %d tokens, %zu windows, %zu stream blocks written to %s\n", mode.c_str(), N,
               windows, blocks_written, streams_out.c_str());
        return 0;
    }
    const int V = eng.cfg().n_vocab;
    std::vector<float> lp((size_t) N * 64, 0.f), nll(N, 0.f);
    std::vector<int32_t> am(N, -1);
    std::vector<float> row(V);
    auto take = [&](int p, const float * lg) {
        double mx = -1e30;
        int a = 0;
        for (int i = 0; i < V; ++i) {
            if (lg[i] > mx) { mx = lg[i]; a = i; }
        }
        double z = 0;
        for (int i = 0; i < V; ++i) z += std::exp(lg[i] - mx);
        const double lse = mx + std::log(z);
        for (int j = 0; j < 64; ++j) lp[(size_t) p * 64 + j] = (float) (lg[ref_ids[(size_t) p * 64 + j]] - lse);
        am[p] = a;
        if (p + 1 < N) nll[p] = (float) -(lg[toks[p + 1]] - lse);
    };
    if (mode == "prefill") {
        eng.logits_hook = [&](int p0, int n, const float * dev) {
            std::vector<float> h((size_t) n * V);
            cudaMemcpy(h.data(), dev, h.size() * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < n; ++i) take(p0 + i, h.data() + (size_t) i * V);
        };
        eng.dump_streams = !streams_out.empty();
        std::vector<int32_t> all(toks.begin(), toks.end());
        if (N <= kChonkWin) {   // a short prompt runs as one window
            eng.forward(all.data(), N, true);
            for (int p = 0; p < N; ++p) {
                eng.logits_rows_host(1, row.data(), p);
                take(p, row.data());
            }
        } else {
            eng.prefill(all);
        }
        if (eng.dump_streams) {
            FILE * f = fopen(streams_out.c_str(), "wb");
            for (const auto & s : eng.streams_dump) fwrite(s.data(), 4, s.size(), f);
            fclose(f);
            printf("streams: %zu blocks written\n", eng.streams_dump.size());
        }
    } else {
        std::vector<int32_t> pre(toks.begin(), toks.begin() + P);
        eng.logits_hook = [&](int p0, int n, const float * dev) {
            std::vector<float> h((size_t) n * V);
            cudaMemcpy(h.data(), dev, h.size() * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < n; ++i) take(p0 + i, h.data() + (size_t) i * V);
        };
        if (P > kChonkWin) eng.prefill(pre);
        else {
            eng.forward(pre.data(), P, true);
            for (int p = 0; p < P; ++p) { eng.logits_rows_host(1, row.data(), p); take(p, row.data()); }
        }
        eng.logits_hook = nullptr;
        if (mode == "decode") {
            for (int p = P; p < N; ++p) {
                eng.forward(&toks[p], 1, true);
                eng.logits_rows_host(1, row.data(), 0);
                take(p, row.data());
            }
        } else {   // verify: windows of 8, keep 1 + (window index % 7) rows, re-read the rest
            int p = P, w = 0;
            while (p < N) {
                const int T = std::min(8, N - p);
                eng.forward(&toks[p], T, false);
                const int keep = std::min(T, 1 + (w++ % 7));
                for (int i = 0; i < keep; ++i) {
                    eng.logits_rows_host(1, row.data(), i);
                    take(p + i, row.data());
                }
                eng.commit(keep);
                p += keep;
            }
        }
    }
    FILE * f = fopen(out_path.c_str(), "wb");
    fwrite(lp.data(), 4, lp.size(), f);
    fwrite(am.data(), 4, am.size(), f);
    fwrite(nll.data(), 4, nll.size(), f);
    fclose(f);
    double mean = 0;
    for (int p = 0; p + 1 < N; ++p) mean += nll[p];
    printf("%s: %d tokens, mean next-token NLL %.4f\n", mode.c_str(), N, mean / std::max(1, N - 1));
    return 0;
}
