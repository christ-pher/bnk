// Sampler::distribution against the reference (sort every candidate, then min-p and top-p over the sorted list):
// the same tokens in the same order, the same probabilities, over random rows and parameters.
//   build/test_sampler
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "engine/sampler.h"

using namespace bnk;
using Dist = std::vector<std::pair<int32_t, float>>;

// the sampler before the head-only sort (2026-10-14), without penalties
static Dist reference(const std::vector<float> & l, const SamplingParams & sp) {
    const int V = (int) l.size();
    const float temp = std::max(sp.temperature, 1e-4f);
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    int k = sp.top_k > 0 ? std::min(sp.top_k, V) : V;
    if (k < V) {
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return l[a] > l[b]; });
        idx.resize(k);
    } else {
        const float mx = *std::max_element(l.begin(), l.end());
        size_t w = 0;
        for (int i = 0; i < V; ++i)
            if ((l[i] - mx) / temp > -30.f) idx[w++] = i;
        idx.resize(w);
    }
    Dist cand;
    for (int i : idx) cand.emplace_back(i, l[i]);
    std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) {
        return a.second > b.second || (a.second == b.second && a.first < b.first);
    });
    const float mx = cand[0].second;
    double z = 0;
    Dist out;
    for (const auto & c : cand) {
        const float p = std::exp((c.second - mx) / temp);
        out.emplace_back(c.first, p);
        z += p;
    }
    for (auto & c : out) c.second = (float) (c.second / z);
    if (sp.min_p > 0.f) {
        const float thr = sp.min_p * out[0].second;
        size_t w = 1;
        while (w < out.size() && out[w].second >= thr) ++w;
        out.resize(w);
    }
    if (sp.top_p < 1.f) {
        double c = 0;
        size_t w = 0;
        while (w < out.size()) {
            c += out[w].second;
            ++w;
            if (c >= sp.top_p) break;
        }
        out.resize(std::max<size_t>(w, 1));
    }
    double s = 0;
    for (auto & c : out) s += c.second;
    for (auto & c : out) c.second = (float) (c.second / s);
    return out;
}

int main() {
    std::mt19937 rng(7);
    const int V = 248320;
    std::vector<float> l(V);
    Sampler smp;
    Dist got;
    const std::vector<int32_t> recent;
    int cases = 0, bad = 0;
    for (int row = 0; row < 40; ++row) {
        // flat to peaked rows, some with ties (rounded logits)
        std::normal_distribution<float> nd(0.f, 0.5f + (row % 8));
        for (auto & x : l) x = nd(rng);
        if (row % 3 == 0) l[rng() % V] += 10.f + row;
        if (row % 5 == 0)
            for (auto & x : l) x = std::round(x * 4.f) / 4.f;
        for (float temp : {0.3f, 0.6f, 1.0f, 1.5f})
            for (int top_k : {0, 20, 1000})
                for (float top_p : {1.0f, 0.95f, 0.8f, 0.999f})
                    for (float min_p : {0.0f, 0.05f, 1e-4f}) {
                        if (top_p == 1.0f && min_p == 0.0f && top_k == 0 && row % 4) continue;   // full sorts: some
                        SamplingParams sp;
                        sp.temperature = temp;
                        sp.top_k = top_k;
                        sp.top_p = top_p;
                        sp.min_p = min_p;
                        Dist want = reference(l, sp);
                        smp.distribution(l.data(), V, sp, recent, got);
                        ++cases;
                        if (top_p == 1.0f && min_p == 0.0f) {   // nothing cut: the same tokens, in any order
                            std::sort(want.begin(), want.end());
                            std::sort(got.begin(), got.end());
                        }
                        bool ok = want.size() == got.size();
                        float err = 0;
                        for (size_t i = 0; ok && i < want.size(); ++i) {
                            ok = want[i].first == got[i].first;
                            err = std::max(err, std::fabs(want[i].second - got[i].second));
                        }
                        if (!ok || err > 1e-6f) {
                            if (++bad <= 10)
                                printf("MISMATCH row %d temp %.2f top_k %d top_p %.3f min_p %g: %zu vs %zu tokens, err %g\n",
                                       row, temp, top_k, top_p, min_p, want.size(), got.size(), err);
                        }
                    }
    }
    printf("%d cases, %d mismatches: %s\n", cases, bad, bad ? "FAIL" : "PASS");

    // draw_head_tail (the GPU's head with the rest of the row fetched only when a draw lands there) is distributed as
    // draw() / draw_residual() over the whole row: histograms of N draws, total variation against the exact
    // distribution, beside the same for the whole-row draw (the sampling noise)
    {
        std::mt19937 g(7);
        std::normal_distribution<float> nd(0.f, 2.f);
        const int V = 2000, K = 64, N = 400000;
        std::vector<float> l(V);
        for (auto & x : l) x = nd(g);
        SamplingParams sp;
        sp.temperature = 1.f;
        Sampler sm;
        sm.seed(11);
        Dist full;
        sm.distribution(l.data(), V, sp, {}, full);
        Dist sorted = full;
        std::sort(sorted.begin(), sorted.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
        Dist head(sorted.begin(), sorted.begin() + K);
        double hs = 0;
        for (auto & c : head) hs += c.second;
        const double tail = 1.0 - hs;
        Dist q{{head[0].first, 0.5f}, {head[3].first, 0.3f}, {head[10].first, 0.2f}};   // a draft's distribution
        const int32_t excl = head[1].first;
        int whole_calls = 0;
        auto whole = [&]() -> const Dist & { ++whole_calls; return full; };
        // the exact targets
        auto target = [&](int mode) {
            std::vector<double> p(V, 0.0);
            double tot = 0;
            for (auto & c : full) {
                double v = c.second;
                if (mode == 1 && c.first == excl) v = 0;
                if (mode == 2) {
                    double qc = 0;
                    for (auto & d : q) if (d.first == c.first) qc = d.second;
                    v = std::max(0.0, v - qc);
                }
                p[c.first] = v;
                tot += v;
            }
            for (auto & v : p) v /= tot;
            return p;
        };
        auto tv = [&](const std::vector<int> & h, const std::vector<double> & p) {
            double d = 0;
            for (int t = 0; t < V; ++t) d += std::fabs((double) h[t] / N - p[t]);
            return d / 2;
        };
        const char * names[3] = {"plain", "excluding a token", "residual vs a draft"};
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<int> ht(V, 0), hw(V, 0);
            for (int n = 0; n < N; ++n) {
                ht[sm.draw_head_tail(head, tail, mode == 1 ? excl : -1, mode == 2 ? &q : nullptr, whole)]++;
                hw[mode == 2 ? sm.draw_residual(full, q) : sm.draw(full, mode == 1 ? excl : -1)]++;
            }
            const auto p = target(mode);
            const double a = tv(ht, p), b = tv(hw, p);
            const bool ok = a < 1.5 * b + 0.002;
            bad += !ok;
            printf("head/tail draw, %s: total variation %.4f (whole-row draw %.4f); the row fetched for %.1f%% of draws "
                   "(tail mass %.3f) -> %s\n", names[mode], a, b, 100.0 * whole_calls / N, tail, ok ? "PASS" : "FAIL");
            whole_calls = 0;
        }
    }

    // Speculative rejection sampling with step-temperature-scaled stochastic drafter (T_draft = scale * T_target,
    // including scale = 0 greedy point-mass and mismatched/under-confident drafter logits): verify the emitted
    // distribution matches the exact target p across all scales and that sharpening an under-confident drafter
    // strictly increases acceptance rate without biasing the output distribution.
    {
        std::mt19937 g(123);
        const int V = 256, K = 64, N = 250000;
        std::vector<float> lp(V), lq(V);
        std::normal_distribution<float> nd(0.f, 1.0f);
        std::normal_distribution<float> noise(0.f, 0.15f);
        for (int i = 0; i < V; ++i) {
            lp[i] = nd(g);
            // Under-confident noisy drafter (models MTP self-residual logit flattening: qmax < pmax)
            lq[i] = 0.55f * lp[i] + noise(g);
        }
        lp[7] += 5.5f; lp[19] += 4.3f; lp[42] += 3.5f;
        lq[7] += 0.55f * 5.5f; lq[19] += 0.55f * 4.3f; lq[42] += 0.55f * 3.5f;

        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 20;
        sp.top_p = 0.95f;
        Sampler ver, dft;
        ver.seed(99);
        dft.seed(777);
        Dist pdist;
        ver.distribution(lp.data(), V, sp, {}, pdist);
        std::vector<double> pvec(V, 0.0);
        for (auto & c : pdist) pvec[c.first] = c.second;

        // Drafter top-K candidates
        std::vector<int32_t> ord(V);
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int a, int b) {
            return lq[a] > lq[b] || (lq[a] == lq[b] && a < b);
        });
        std::vector<int32_t> tk_ids(K);
        std::vector<float> tk_vals(K);
        for (int i = 0; i < K; ++i) { tk_ids[i] = ord[i]; tk_vals[i] = lq[ord[i]]; }

        double acc_greedy = 0.0, acc_t1 = 0.0, acc_cal = 0.0;
        for (float scale : {0.0f, 0.50f, 0.65f, 0.85f, 1.0f, 1.25f}) {
            Dist qdist;
            int32_t greedy_tok = tk_ids[0];
            if (scale > 0.f) {
                SamplingParams dsp = sp;
                dsp.temperature = sp.temperature * scale;
                const int k_use = std::min(sp.top_k, K);
                dft.distribution_topk(tk_ids.data(), tk_vals.data(), k_use, dsp, qdist);
            }
            double theo_acc = 0.0;
            if (qdist.empty()) {
                theo_acc = pvec[greedy_tok];
            } else {
                for (auto & c : qdist) theo_acc += std::min(pvec[c.first], (double) c.second);
            }
            std::vector<int> hist(V, 0);
            int acc_n = 0;
            for (int n = 0; n < N; ++n) {
                int32_t d = qdist.empty() ? greedy_tok : dft.draw(qdist);
                float pd = (float) pvec[d];
                float qd = 1.f;
                if (!qdist.empty()) {
                    qd = 0.f;
                    for (auto & c : qdist) if (c.first == d) { qd = c.second; break; }
                }
                int32_t out;
                if (ver.uniform() * qd < pd) {
                    out = d;
                    ++acc_n;
                } else {
                    out = qdist.empty() ? ver.draw(pdist, d) : ver.draw_residual(pdist, qdist);
                }
                hist[out]++;
            }
            double tv = 0.0;
            for (int t = 0; t < V; ++t) tv += std::fabs((double) hist[t] / N - pvec[t]);
            tv *= 0.5;
            const double emp_acc = (double) acc_n / N;
            const bool ok = tv < 0.004 && std::fabs(emp_acc - theo_acc) < 0.005;
            bad += !ok;
            if (scale == 0.0f) acc_greedy = emp_acc;
            if (scale == 1.0f) acc_t1 = emp_acc;
            if (scale == 0.65f) acc_cal = emp_acc;
            printf("speculative scale=%.2f: TV=%.4f, accept=%.4f (theo=%.4f) -> %s\n",
                   scale, tv, emp_acc, theo_acc, ok ? "PASS" : "FAIL");
        }
        const bool mono = acc_cal > acc_greedy + 0.05 && acc_cal > acc_t1 + 0.02;
        bad += !mono;
        printf("calibrated sharpening advantage: scale=0.65 (%.3f) > greedy (%.3f) & scale=1.0 (%.3f) -> %s\n",
               acc_cal, acc_greedy, acc_t1, mono ? "PASS" : "FAIL");
    }
    return bad ? 1 : 0;
}
