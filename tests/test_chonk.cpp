// test_chonk MODEL TOKENS REF_IDS OUT [prefill|decode|verify] [P] [--streams STREAMS_OUT]
// Runs the NemoChonk engine over the token ids in TOKENS and writes, for tools/chonk_cmp.py to compare with the CPU
// reference (tools/chonk_ref.py --out):
//   OUT: per position, our log-probabilities at the reference's 64 top ids (REF_IDS: int32 [N][64]), our argmax and
//   the log-probability of the next token: float [N][64], int32 [N], float [N] (the last row's NLL is 0).
// prefill: the prompt path over every token; decode: the first P tokens as a prompt, the rest one token at a time;
// verify: the rest in windows of 8, each committed in part (as a speculative decode would) and the remainder read
// again. --streams: the residual streams after every block of a prefill (float [blocks][N][3][E]).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "chonk/chonk_engine.h"

using namespace bnk;

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: test_chonk MODEL TOKENS REF_IDS OUT [prefill|decode|verify] [P] [--streams FILE]\n");
        return 1;
    }
    std::string streams_out;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--streams" && i + 1 < argc) streams_out = argv[++i];
        else pos.push_back(argv[i]);
    }
    const std::string mode = pos.size() > 4 ? pos[4] : "prefill";
    std::vector<int32_t> toks;
    {
        std::ifstream f(pos[1]);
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
    const int P = pos.size() > 5 ? atoi(pos[5].c_str()) : std::min(N - 1, 16);
    std::vector<int32_t> ref_ids((size_t) N * 64);
    {
        FILE * f = fopen(pos[2].c_str(), "rb");
        if (!f || fread(ref_ids.data(), 4, ref_ids.size(), f) != ref_ids.size()) {
            fprintf(stderr, "cannot read %s\n", pos[2].c_str());
            return 1;
        }
        fclose(f);
    }
    EngineOptions opt;
    opt.max_ctx = std::max(4096, (N + 255) / 256 * 256 + 256);
    opt.verbose = true;
    ChonkEngine eng;
    eng.load(pos[0], opt);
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
    FILE * f = fopen(pos[3].c_str(), "wb");
    fwrite(lp.data(), 4, lp.size(), f);
    fwrite(am.data(), 4, am.size(), f);
    fwrite(nll.data(), 4, nll.size(), f);
    fclose(f);
    double mean = 0;
    for (int p = 0; p + 1 < N; ++p) mean += nll[p];
    printf("%s: %d tokens, mean next-token NLL %.4f\n", mode.c_str(), N, mean / std::max(1, N - 1));
    return 0;
}
