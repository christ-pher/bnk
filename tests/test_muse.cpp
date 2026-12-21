// test_muse MODEL TOKENS REF_LOGITS [--gpus 0,1] [--tp 0|1] [--kv8 0|1] [--chunk N] [--max-kl X] [--max-rms X]
// Verifies MuseEngine across prefill, decode (eager & CUDA-graphed), verify windows with partial commit,
// multi-slot batched decode, and SWA checkpoint/rollback against a float32 reference logits file [N][V].
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "muse/muse_engine.h"

using namespace bnk;

static std::vector<int> int_list(const std::string & s) {
    std::vector<int> v;
    for (size_t a = 0, b; a < s.size(); a = b + 1) {
        b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        if (b > a) v.push_back(std::stoi(s.substr(a, b - a)));
    }
    return v;
}

struct Metrics {
    int n = 0, top1 = 0;
    double kl_sum = 0, kl_max = 0, rel_rms_max = 0, max_abs = 0;
    void add(const float * a, const float * b, int V) {
        int ia = 0, ib = 0;
        double num = 0, den = 0;
        for (int i = 0; i < V; ++i) {
            if (a[i] > a[ia]) ia = i;
            if (b[i] > b[ib]) ib = i;
            const double d = (double) a[i] - (double) b[i];
            num += d * d;
            den += (double) b[i] * (double) b[i];
            max_abs = std::max(max_abs, std::fabs(d));
        }
        rel_rms_max = std::max(rel_rms_max, std::sqrt(num / (den + 1e-30)));
        double za = 0, zb = 0;
        const double ma = a[ia], mb = b[ib];
        for (int i = 0; i < V; ++i) {
            za += std::exp((double) a[i] - ma);
            zb += std::exp((double) b[i] - mb);
        }
        double kl = 0;
        for (int i = 0; i < V; ++i) {
            const double pb = std::exp((double) b[i] - mb) / zb;
            if (pb > 1e-12) {
                const double lpa = ((double) a[i] - ma) - std::log(za);
                const double lpb = ((double) b[i] - mb) - std::log(zb);
                kl += pb * (lpb - lpa);
            }
        }
        kl_sum += kl;
        kl_max = std::max(kl_max, kl);
        top1 += (ia == ib);
        ++n;
    }
    double kl_mean() const { return n ? kl_sum / n : 0.0; }
    void print(const char * label) const {
        printf("  %-26s %3d rows | top1 %d/%d | KL mean %.6f max %.6f | max rel_rms %.4e | max |diff| %.4e\n",
               label, n, top1, n, kl_mean(), kl_max, rel_rms_max, max_abs);
    }
};

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs((double) a[i] - (double) b[i]));
    return m;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: test_muse MODEL TOKENS REF_LOGITS [--gpus 0,1] [--tp 0|1] [--kv8 0|1] [--chunk N]\n");
        return 1;
    }
    const std::string model_path = argv[1], tok_path = argv[2], ref_path = argv[3];
    EngineOptions opt;
    opt.max_ctx = 512;
    opt.slots = 2;
    opt.verbose = false;
    opt.prefill_chunk = 32;
    opt.prefill_min = 8;
    double max_kl = 0.02;
    double max_rms = 0.05;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--gpus") opt.gpus = int_list(next());
        else if (a == "--tp") opt.tp = std::stoi(next());
        else if (a == "--kv8") opt.kv8 = std::stoi(next()) != 0;
        else if (a == "--chunk") opt.prefill_chunk = std::stoi(next());
        else if (a == "--max-kl") max_kl = std::stod(next());
        else if (a == "--max-rms") max_rms = std::stod(next());
        else if (a == "--verbose") opt.verbose = true;
    }

    std::vector<int32_t> toks;
    {
        std::ifstream f(tok_path);
        int32_t t;
        while (f >> t) toks.push_back(t);
    }
    const int N = (int) toks.size();
    if (N < 24) {
        fprintf(stderr, "test_muse: need at least 24 tokens (got %d)\n", N);
        return 1;
    }

    MuseEngine eng;
    eng.load(model_path, opt);
    const int V = eng.cfg().n_vocab;

    std::vector<float> ref((size_t) N * V);
    {
        FILE * f = fopen(ref_path.c_str(), "rb");
        if (!f || fread(ref.data(), sizeof(float), ref.size(), f) != ref.size()) {
            fprintf(stderr, "test_muse: cannot read %zu floats from %s\n", ref.size(), ref_path.c_str());
            return 1;
        }
        fclose(f);
    }

    printf("test_muse: %s | gpus=%zu tp=%d kv=%s N=%d V=%d\n", model_path.c_str(), eng.devices().size(), opt.tp,
           opt.kv8 ? "q8" : "f16", N, V);

    int fails = 0;

    // 1. Decode step-by-step (with CUDA graphs)
    Metrics m_dec;
    std::vector<std::vector<float>> dec_logits(N);
    eng.select(0);
    eng.reset();
    for (int p = 0; p < N; ++p) {
        eng.forward(&toks[p], 1, true);
        dec_logits[p] = eng.logits_host(0);
        m_dec.add(dec_logits[p].data(), ref.data() + (size_t) p * V, V);
    }
    m_dec.print("decode (T=1, graphs)");
    if (m_dec.kl_mean() > max_kl || m_dec.rel_rms_max > max_rms) fails++;

    // 2. Decode eager (dump_all disables graphs) vs graphed decode
    eng.reset();
    eng.dump_all = true;
    double eager_diff = 0;
    for (int p = 0; p < N; ++p) {
        eng.forward(&toks[p], 1, true);
        auto lg = eng.logits_host(0);
        eager_diff = std::max(eager_diff, max_abs_diff(lg, dec_logits[p]));
    }
    eng.dump_all = false;
    printf("  %-26s max |graph - eager| %.4e\n", "graph vs eager", eager_diff);
    if (eager_diff > 1e-4) fails++;

    // 3. Prefill (multi-chunk crossing SWA window) + final logits check
    eng.reset();
    eng.prefill(toks);
    auto pf_last = eng.logits_host(0);
    Metrics m_pf;
    m_pf.add(pf_last.data(), ref.data() + (size_t) (N - 1) * V, V);
    m_pf.print("prefill (last token)");
    if (m_pf.kl_mean() > max_kl || m_pf.rel_rms_max > max_rms) fails++;

    // 4. Verify windows (T up to 12) with partial commit(c) and re-feeding rejected tail
    eng.reset();
    Metrics m_ver;
    int p = 0, wi = 0;
    std::vector<float> buf((size_t) kMaxWindowDense * V);
    while (p < N) {
        const int T = std::min(12, N - p);
        eng.forward(toks.data() + p, T, false);
        eng.logits_rows_host(T, buf.data(), 0);
        const int keep = std::min(T, 1 + (wi++ % 5));
        for (int r = 0; r < keep; ++r) {
            m_ver.add(buf.data() + (size_t) r * V, ref.data() + (size_t) (p + r) * V, V);
        }
        eng.commit(keep);
        p += keep;
    }
    m_ver.print("verify (T<=12, partial)");
    if (m_ver.kl_mean() > max_kl || m_ver.rel_rms_max > max_rms) fails++;

    // 5. Multi-slot batched decode (slot 0 and slot 1 at different offsets) vs solo decode from same prefixes
    std::vector<std::vector<float>> solo0(8), solo1(8);
    eng.select(0);
    eng.reset();
    eng.prefill(std::vector<int32_t>(toks.begin(), toks.begin() + 10));
    for (int step = 0; step < 8 && 20 + step < N; ++step) {
        eng.forward(&toks[10 + step], 1, true);
        solo0[step] = eng.logits_host(0);
    }
    eng.reset();
    eng.prefill(std::vector<int32_t>(toks.begin(), toks.begin() + 20));
    for (int step = 0; step < 8 && 20 + step < N; ++step) {
        eng.forward(&toks[20 + step], 1, true);
        solo1[step] = eng.logits_host(0);
    }
    eng.select(0);
    eng.reset();
    eng.prefill(std::vector<int32_t>(toks.begin(), toks.begin() + 10));
    eng.select(1);
    eng.reset();
    eng.prefill(std::vector<int32_t>(toks.begin(), toks.begin() + 20));
    double batch_diff = 0;
    for (int step = 0; step < 8 && 20 + step < N; ++step) {
        const int32_t t0 = toks[10 + step], t1 = toks[20 + step];
        eng.forward_batch({{0, &t0, 1, true}, {1, &t1, 1, true}});
        auto l0 = eng.logits_host(eng.row0_of(0));
        auto l1 = eng.logits_host(eng.row0_of(1));
        batch_diff = std::max(batch_diff, max_abs_diff(l0, solo0[step]));
        batch_diff = std::max(batch_diff, max_abs_diff(l1, solo1[step]));
    }
    printf("  %-26s max |batch - solo|  %.4e\n", "multi-slot batch", batch_diff);
    if (batch_diff > (opt.kv8 ? 6e-2 : 1e-2)) fails++;

    // 6. Checkpoint & rollback across SWA window wrap-around (bit-identical vs clean prefill+decode)
    eng.select(0);
    eng.reset();
    const int ck_pos = N / 2;
    eng.prefill(std::vector<int32_t>(toks.begin(), toks.begin() + ck_pos));
    std::vector<std::vector<float>> clean_tail(N - ck_pos);
    for (int q = ck_pos; q < N; ++q) {
        eng.forward(&toks[q], 1, true);
        clean_tail[q - ck_pos] = eng.logits_host(0);
    }
    eng.reset();
    eng.prefill(std::vector<int32_t>(toks.begin(), toks.begin() + ck_pos));
    eng.checkpoint();
    // Advance past SWA window with garbage tokens to overwrite SWA ring
    std::vector<int32_t> junk(N - ck_pos, 7);
    eng.prefill(junk);
    const int rb = eng.rollback(ck_pos);
    double rb_diff = 0;
    if (rb != ck_pos) {
        printf("  checkpoint/rollback        FAIL (got pos %d, want %d)\n", rb, ck_pos);
        fails++;
    } else {
        for (int q = ck_pos; q < N; ++q) {
            eng.forward(&toks[q], 1, true);
            auto lg = eng.logits_host(0);
            rb_diff = std::max(rb_diff, max_abs_diff(lg, clean_tail[q - ck_pos]));
        }
        printf("  %-26s max |rb - clean|    %.4e (pos %d -> %d)\n", "SWA ckpt + rollback", rb_diff, ck_pos, N);
        if (rb_diff > 1e-5) fails++;
    }

    printf("  result: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
