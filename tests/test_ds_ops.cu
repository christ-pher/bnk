// Checks of the DeepSeek-V4.1 kernels (src/deepseek/ds_ops.cu) against straightforward CPU references on random
// data, at the model's shapes but small contexts. Small enough to run beside a serving model.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/util.h"
#include "deepseek/ds_ops.h"
#include "engine/sampler.h"
#include "kernels/gemm.h"
#include "kernels/ops.h"

using namespace bnk;

static std::mt19937 rng(7);
static float rnd(float a = -1.f, float b = 1.f) { return std::uniform_real_distribution<float>(a, b)(rng); }
static std::vector<float> rand_vec(size_t n, float scale = 1.f) {
    std::vector<float> v(n);
    for (float & x : v) x = rnd(-scale, scale);
    return v;
}
static int fails = 0;

template <typename T> static T * up(const std::vector<T> & v) {
    T * d;
    CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <typename T> static std::vector<T> down(const T * d, size_t n) {
    std::vector<T> v(n);
    CUDA_CHECK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
static void check(const char * what, const std::vector<float> & got, const std::vector<double> & ref, double tol) {
    double max_err = 0, max_ref = 0;
    size_t worst = 0;
    bool has_nonfinite = false;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            if (!has_nonfinite) { has_nonfinite = true; worst = i; }
            continue;
        }
        const double e = std::fabs(got[i] - ref[i]);
        if (e > max_err) { max_err = e; worst = i; }
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const bool ok = !has_nonfinite && max_err <= tol * std::max(1.0, max_ref);
    printf("%-28s max err %.3e (ref max %.3e)%s", what, max_err, max_ref, ok ? "\n" : "  FAIL\n");
    if (!ok) { ++fails; printf("   at %zu: got %g ref %g\n", worst, (double) got[worst], ref[worst]); }
}
static void check(const char * what, const std::vector<float> & got, const std::vector<float> & ref, double tol) {
    std::vector<double> dref(ref.begin(), ref.end());
    check(what, got, dref, tol);
}
static double rms_ref(const double * x, int n, double eps) { double s = 0; for (int i = 0; i < n; ++i) s += x[i] * x[i]; return 1.0 / sqrt(s / n + eps); }
static void rot_ref(double * v, int n_rot, int pos, const std::vector<float> & f, bool inv) {
    for (int i = 0; i < n_rot / 2; ++i) {
        const double th = fmod((double) pos * (double) f[i], 2 * M_PI);
        const double c = cos(th), s = inv ? -sin(th) : sin(th);
        const double a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
}

int main() {
    cudaStream_t st = nullptr;
    const int T = 5, hc = 4, E = 5120, HC = hc * E, D = 512, R = 64, H = 64, ID = 128, IH = 32, W = 128;
    const float eps = 1e-20f, hc_eps = 1e-6f;
    const auto fwin = ds_rope_inv_freq(R, 1e4f, 1.f, 0, 32, 1), fcomp = ds_rope_inv_freq(R, 1.6e5f, 16.f, 65536, 32, 1);
    float * d_fwin = up(fwin), * d_fcomp = up(fcomp);
    printf("yarn inv_freq[0..3] %.4g %.4g %.4g %.4g  [last] %.4g\n", fcomp[0], fcomp[1], fcomp[2], fcomp[3], fcomp.back());

    // ---- hyper-connections
    {
        std::vector<float> res((size_t) T * HC), fn((size_t) 24 * HC), scale{0.7f, 1.3f, 0.9f}, base(24), x((size_t) T * E);
        for (auto & v : res) v = rnd();
        for (auto & v : fn) v = rnd(-0.02f, 0.02f);
        for (auto & v : base) v = rnd();
        for (auto & v : x) v = rnd();
        float * d_res = up(res), * d_fn = up(fn), * d_scale = up(scale), * d_base = up(base), * d_x = up(x);
        float * d_pre, * d_post, * d_comb;
        CUDA_CHECK(cudaMalloc(&d_pre, T * hc * 4)); CUDA_CHECK(cudaMalloc(&d_post, T * hc * 4)); CUDA_CHECK(cudaMalloc(&d_comb, T * hc * hc * 4));
        float * d_scr = nullptr;   // the small-window path's scratch: dots then counters, zero at rest (kDsMixScratch)
        CUDA_CHECK(cudaMalloc(&d_scr, kDsMixScratch * 4));
        CUDA_CHECK(cudaMemset(d_scr, 0, kDsMixScratch * 4));
        // twice: the fused finish resets its counters, so the second call must see them at zero
        for (int rep = 0; rep < 2; ++rep)
            ds_hc_mixes(d_res, d_fn, d_scale, d_base, d_pre, d_post, d_comb, T, hc, E, eps, hc_eps, 20, st, getenv("BNK_TEST_MIX_PLAIN") ? nullptr : d_scr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> rpre(T * hc), rpost(T * hc), rcomb(T * hc * hc);
        for (int t = 0; t < T; ++t) {
            std::vector<double> xr(HC);
            for (int i = 0; i < HC; ++i) xr[i] = res[(size_t) t * HC + i];
            const double r = rms_ref(xr.data(), HC, eps);
            double m[24];
            for (int j = 0; j < 24; ++j) { double a = 0; for (int i = 0; i < HC; ++i) a += fn[(size_t) j * HC + i] * xr[i]; m[j] = a * r; }
            auto sig = [](double v) { return 1.0 / (1.0 + exp(-v)); };
            for (int s = 0; s < hc; ++s) { rpre[t * hc + s] = sig(m[s] * scale[0] + base[s]) + hc_eps; rpost[t * hc + s] = 2 * sig(m[hc + s] * scale[1] + base[hc + s]); }
            double c[4][4];
            for (int j = 0; j < 4; ++j) {
                double mx = -1e30; for (int k = 0; k < 4; ++k) { c[j][k] = m[8 + j * 4 + k] * scale[2] + base[8 + j * 4 + k]; mx = std::max(mx, c[j][k]); }
                double sum = 0; for (int k = 0; k < 4; ++k) { c[j][k] = exp(c[j][k] - mx); sum += c[j][k]; }
                for (int k = 0; k < 4; ++k) c[j][k] = c[j][k] / sum + hc_eps;
            }
            for (int it = 0; it < 20; ++it) {
                if (it > 0) for (int j = 0; j < 4; ++j) { double s = 0; for (int k = 0; k < 4; ++k) s += c[j][k]; for (int k = 0; k < 4; ++k) c[j][k] /= (s + hc_eps); }
                for (int k = 0; k < 4; ++k) { double s = 0; for (int j = 0; j < 4; ++j) s += c[j][k]; for (int j = 0; j < 4; ++j) c[j][k] /= (s + hc_eps); }
            }
            for (int j = 0; j < 4; ++j) for (int k = 0; k < 4; ++k) rcomb[(t * 4 + j) * 4 + k] = c[j][k];
        }
        check("hc_mixes pre", down(d_pre, T * hc), rpre, 1e-4);
        check("hc_mixes post", down(d_post, T * hc), rpost, 1e-4);
        check("hc_mixes comb", down(d_comb, T * hc * hc), rcomb, 1e-4);
        // pre / post
        float * d_mixed; CUDA_CHECK(cudaMalloc(&d_mixed, T * E * 4));
        ds_hc_pre(d_res, d_pre, d_mixed, T, hc, E, st);
        auto pre = down(d_pre, T * hc), post = down(d_post, T * hc), comb = down(d_comb, T * hc * hc);
        std::vector<double> rmixed((size_t) T * E);
        for (int t = 0; t < T; ++t) for (int e = 0; e < E; ++e) { double a = 0; for (int s = 0; s < hc; ++s) a += pre[t * hc + s] * res[((size_t) t * hc + s) * E + e]; rmixed[(size_t) t * E + e] = a; }
        check("hc_pre", down(d_mixed, (size_t) T * E), rmixed, 1e-5);
        ds_hc_post(d_x, d_res, d_post, d_comb, T, hc, E, st);
        std::vector<double> rres((size_t) T * HC);
        for (int t = 0; t < T; ++t) for (int e = 0; e < E; ++e) for (int k = 0; k < hc; ++k) {
            double v = post[t * hc + k] * x[(size_t) t * E + e];
            for (int j = 0; j < hc; ++j) v += comb[(t * hc + j) * hc + k] * res[((size_t) t * hc + j) * E + e];
            rres[((size_t) t * hc + k) * E + e] = v;
        }
        check("hc_post", down(d_res, (size_t) T * HC), rres, 1e-5);
        // engram gate
        std::vector<float> key((size_t) T * (hc + 1) * E), w((size_t) hc * E);
        for (auto & v : key) v = rnd();
        for (auto & v : w) v = rnd(0.5f, 1.5f);
        float * d_key = up(key), * d_w = up(w);
        CUDA_CHECK(cudaMemcpy(d_res, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
        ds_engram_gate(d_res, d_key, (int64_t) (hc + 1) * E, d_key + (size_t) hc * E, (int64_t) (hc + 1) * E, d_w, T, hc, E, eps, st);
        std::vector<double> reg((size_t) T * HC);
        for (int t = 0; t < T; ++t) for (int s = 0; s < hc; ++s) {
            const float * h = &res[((size_t) t * hc + s) * E], * kk = &key[(size_t) t * (hc + 1) * E + (size_t) s * E], * vv = &key[(size_t) t * (hc + 1) * E + (size_t) hc * E];
            double sh = 0, sk = 0, dt = 0;
            for (int e = 0; e < E; ++e) { sh += (double) h[e] * h[e]; sk += (double) kk[e] * kk[e]; dt += (double) h[e] * w[(size_t) s * E + e] * kk[e]; }
            const double dot = dt / sqrt(sh / E + eps) / sqrt(sk / E + eps) / sqrt((double) E);
            const double g = 1.0 / (1.0 + exp(-copysign(sqrt(std::max(fabs(dot), 1e-6)), dot)));
            for (int e = 0; e < E; ++e) reg[((size_t) t * hc + s) * E + e] = h[e] + g * vv[e];
        }
        check("engram_gate", down(d_res, (size_t) T * HC), reg, 1e-4);
    }

    // ---- routing
    {
        const int NE = 384, k = 6;
        std::vector<float> lg((size_t) T * NE), bias(NE);
        for (auto & v : lg) v = rnd(-3, 3);
        for (auto & v : bias) v = rnd(-0.5f, 0.5f);
        float * d_lg = up(lg), * d_bias = up(bias), * d_w;
        int32_t * d_ids;
        CUDA_CHECK(cudaMalloc(&d_ids, T * k * 4)); CUDA_CHECK(cudaMalloc(&d_w, T * k * 4));
        ds_route(d_lg, d_bias, T, NE, k, 1.5f, true, d_ids, d_w, st);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto ids = down(d_ids, T * k); auto w = down(d_w, T * k);
        int bad = 0;
        double werr = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<double, int>> sc(NE);
            std::vector<double> s(NE);
            for (int e = 0; e < NE; ++e) { const double x = lg[(size_t) t * NE + e]; s[e] = sqrt(x > 20 ? x : log1p(exp(x))); sc[e] = {-(s[e] + bias[e]), e}; }
            std::sort(sc.begin(), sc.end());
            double sum = 0;
            for (int j = 0; j < k; ++j) sum += s[sc[j].second];
            for (int j = 0; j < k; ++j) {
                if (ids[t * k + j] != sc[j].second) ++bad;
                werr = std::max(werr, fabs(w[t * k + j] - s[sc[j].second] / (sum + 1e-20) * 1.5));
            }
        }
        printf("%-28s wrong picks %d, max weight err %.3e%s\n", "route", bad, werr, bad || werr > 1e-5 ? "  FAIL" : "");
        if (bad || werr > 1e-5) ++fails;
    }

    // ---- attention: q rope, kv prep into the ring, compressed rows, sinks; at T = 5 (the small-window kernel) and
    // T = 40 (the chunk kernels: tensor cores by default, BNK_DS_ATTN_TC=0 the fp32 one)
    for (const int Ta : {5, 40}) {
        const int T = Ta;
        printf("-- attention at T = %d\n", T);
        const int pos0 = 300, n_comp = 700, k_sel = 512;
        std::vector<float> q((size_t) T * H * D), kv((size_t) T * D), kvw(D), sinks(H);
        for (auto & v : q) v = rnd();
        for (auto & v : kv) v = rnd();
        for (auto & v : kvw) v = rnd(0.5f, 1.5f);
        for (auto & v : sinks) v = rnd(-2, 2);
        // the ring holds every position < pos0 (slot = pos % kDsRing); the compressed rows random
        std::vector<half> ring((size_t) kDsRing * D), comp((size_t) n_comp * D);
        std::vector<double> ringf(ring.size()), compf(comp.size());
        for (int p = pos0 - kDsRing; p < pos0; ++p) if (p >= 0) for (int d = 0; d < D; ++d) { const float v = rnd(); ring[(size_t) (p % kDsRing) * D + d] = __float2half(v); ringf[(size_t) (p % kDsRing) * D + d] = __half2float(__float2half(v)); }
        for (size_t i = 0; i < comp.size(); ++i) { const float v = rnd(); comp[i] = __float2half(v); compf[i] = __half2float(comp[i]); }
        std::vector<int32_t> idx((size_t) T * k_sel);
        for (int t = 0; t < T; ++t) for (int j = 0; j < k_sel; ++j) idx[(size_t) t * k_sel + j] = j < 400 ? (j * 7 + t) % n_comp : -1;
        const int h_pos0 = pos0;
        int * d_pos0 = up(std::vector<int>{h_pos0});
        float * d_q = up(q), * d_kv = up(kv), * d_kvw = up(kvw), * d_sinks = up(sinks), * d_out;
        half * d_ring = up(ring), * d_comp = up(comp);
        int32_t * d_idx = up(idx);
        CUDA_CHECK(cudaMalloc(&d_out, (size_t) T * H * D * 4));
        ds_rope_heads(d_q, T, H, D, R, d_pos0, d_fcomp, st);
        ds_kv_prep(d_kv, d_kvw, d_ring, T, D, R, d_pos0, d_fcomp, eps, st);
        ds_attention(d_q, d_ring, d_comp, d_idx, k_sel, d_sinks, d_out, T, H, D, W, R, d_pos0, d_fcomp, 1.f / sqrtf((float) D), st);
        CUDA_CHECK(cudaDeviceSynchronize());
        // reference
        std::vector<double> qr((size_t) T * H * D);
        for (int t = 0; t < T; ++t) for (int h = 0; h < H; ++h) {
            double * v = &qr[((size_t) t * H + h) * D];
            for (int d = 0; d < D; ++d) v[d] = q[((size_t) t * H + h) * D + d];
            rot_ref(v + D - R, R, pos0 + t, fcomp, false);
        }
        check("rope_heads", down(d_q, (size_t) T * H * D), qr, 1e-4);
        for (int t = 0; t < T; ++t) {   // the window rows the kernel wrote
            std::vector<double> v(D);
            for (int d = 0; d < D; ++d) v[d] = kv[(size_t) t * D + d];
            const double r = rms_ref(v.data(), D, eps);
            for (int d = 0; d < D; ++d) v[d] = v[d] * r * kvw[d];
            rot_ref(v.data() + D - R, R, pos0 + t, fcomp, false);
            for (int d = 0; d < D; ++d) ringf[(size_t) ((pos0 + t) % kDsRing) * D + d] = __half2float(__float2half((float) v[d]));
        }
        {
            auto got = down(d_ring, ring.size());
            std::vector<float> g2(got.size()); for (size_t i = 0; i < got.size(); ++i) g2[i] = __half2float(got[i]);
            check("kv_prep ring", g2, ringf, 2e-3);
        }
        std::vector<double> ro((size_t) T * H * D);
        for (int t = 0; t < T; ++t) {
            const int p = pos0 + t, n_win = std::min(W, p + 1);
            std::vector<const double *> keys;
            for (int i = 0; i < n_win; ++i) keys.push_back(&ringf[(size_t) ((p - n_win + 1 + i) % kDsRing) * D]);
            for (int j = 0; j < k_sel; ++j) { const int c = idx[(size_t) t * k_sel + j]; if (c >= 0) keys.push_back(&compf[(size_t) c * D]); }
            for (int h = 0; h < H; ++h) {
                const double * qh = &qr[((size_t) t * H + h) * D];
                std::vector<double> s(keys.size());
                double m = -1e30;
                for (size_t i = 0; i < keys.size(); ++i) { double a = 0; for (int d = 0; d < D; ++d) a += qh[d] * keys[i][d]; s[i] = a / sqrt((double) D); m = std::max(m, s[i]); }
                double l = exp(sinks[h] - m);
                std::vector<double> o(D, 0.0);
                for (size_t i = 0; i < keys.size(); ++i) { const double pexp = exp(s[i] - m); l += pexp; for (int d = 0; d < D; ++d) o[d] += pexp * keys[i][d]; }
                for (int d = 0; d < D; ++d) o[d] /= l;
                rot_ref(o.data() + D - R, R, p, fcomp, true);
                for (int d = 0; d < D; ++d) ro[((size_t) t * H + h) * D + d] = o[d];
            }
        }
        check("attention (win + comp)", down(d_out, (size_t) T * H * D), ro, 3e-3);
        // window only
        ds_attention(d_q, d_ring, nullptr, nullptr, 0, d_sinks, d_out, T, H, D, W, R, d_pos0, d_fcomp, 1.f / sqrtf((float) D), st);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int t = 0; t < T; ++t) {
            const int p = pos0 + t, n_win = std::min(W, p + 1);
            for (int h = 0; h < H; ++h) {
                const double * qh = &qr[((size_t) t * H + h) * D];
                std::vector<double> s(n_win);
                double m = -1e30;
                for (int i = 0; i < n_win; ++i) { const double * kk = &ringf[(size_t) ((p - n_win + 1 + i) % kDsRing) * D]; double a = 0; for (int d = 0; d < D; ++d) a += qh[d] * kk[d]; s[i] = a / sqrt((double) D); m = std::max(m, s[i]); }
                double l = exp(sinks[h] - m);
                std::vector<double> o(D, 0.0);
                for (int i = 0; i < n_win; ++i) { const double * kk = &ringf[(size_t) ((p - n_win + 1 + i) % kDsRing) * D]; const double pexp = exp(s[i] - m); l += pexp; for (int d = 0; d < D; ++d) o[d] += pexp * kk[d]; }
                for (int d = 0; d < D; ++d) o[d] /= l;
                rot_ref(o.data() + D - R, R, p, fcomp, true);
                for (int d = 0; d < D; ++d) ro[((size_t) t * H + h) * D + d] = o[d];
            }
        }
        check("attention (window only)", down(d_out, (size_t) T * H * D), ro, 3e-3);
    }

    // ---- compressor (ratio 2 with the state) and its commit
    {
        const int ratio = 2, pos0 = 41;   // odd: the first group takes the state
        std::vector<float> kv((size_t) T * D), sc((size_t) T * D), stk(D), sts(D), w(D), ikw(ID);
        std::vector<half> idxk((size_t) ID * D);
        std::vector<double> idxkf(idxk.size());
        for (auto & v : kv) v = rnd();
        for (auto & v : sc) v = rnd(-2, 2);
        for (auto & v : stk) v = rnd();
        for (auto & v : sts) v = rnd(-2, 2);
        for (auto & v : w) v = rnd(0.5f, 1.5f);
        for (auto & v : ikw) v = rnd(0.5f, 1.5f);
        for (size_t i = 0; i < idxk.size(); ++i) { const float v = rnd(-0.05f, 0.05f); idxk[i] = __float2half(v); idxkf[i] = __half2float(idxk[i]); }
        const int n_groups = 64;
        std::vector<half> ckc((size_t) n_groups * D, __float2half(0.f)), ikc((size_t) n_groups * ID, __float2half(0.f));
        int * d_pos0 = up(std::vector<int>{pos0});
        float * d_kv = up(kv), * d_sc = up(sc), * d_stk = up(stk), * d_sts = up(sts), * d_w = up(w), * d_ikw = up(ikw);
        half * d_idxk = up(idxk), * d_ckc = up(ckc), * d_ikc = up(ikc);
        ds_compress(d_kv, d_sc, d_stk, d_sts, d_w, d_idxk, d_ikw, d_ckc, d_ikc, T, ratio, D, ID, R, d_pos0, d_fcomp, eps, st);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto gck = down(d_ckc, ckc.size()); auto gik = down(d_ikc, ikc.size());
        std::vector<float> gckf(gck.size()), gikf(gik.size());
        for (size_t i = 0; i < gck.size(); ++i) gckf[i] = __half2float(gck[i]);
        for (size_t i = 0; i < gik.size(); ++i) gikf[i] = __half2float(gik[i]);
        std::vector<double> rck(ckc.size(), 0.0), rik(ikc.size(), 0.0);
        auto row_kv = [&](int p) { return p < pos0 ? stk.data() : &kv[(size_t) (p - pos0) * D]; };
        auto row_sc = [&](int p) { return p < pos0 ? sts.data() : &sc[(size_t) (p - pos0) * D]; };
        for (int p = pos0; p < pos0 + T; ++p) {
            if (p % ratio != ratio - 1) continue;
            const int j = p / ratio;
            std::vector<double> L(D);
            for (int d = 0; d < D; ++d) {
                const double s0 = row_sc(p - 1)[d], s1 = row_sc(p)[d], m = std::max(s0, s1);
                const double e0 = exp(s0 - m), e1 = exp(s1 - m);
                L[d] = (row_kv(p - 1)[d] * e0 + row_kv(p)[d] * e1) / (e0 + e1);
            }
            const double r = rms_ref(L.data(), D, eps);
            for (int d = 0; d < D; ++d) L[d] = L[d] * r * w[d];
            std::vector<double> ik(ID);
            for (int i = 0; i < ID; ++i) { double a = 0; for (int d = 0; d < D; ++d) a += idxkf[(size_t) i * D + d] * L[d]; ik[i] = a; }
            const double ri = rms_ref(ik.data(), ID, eps);
            for (int i = 0; i < ID; ++i) ik[i] = ik[i] * ri * ikw[i];
            rot_ref(L.data() + D - R, R, j * ratio, fcomp, false);
            rot_ref(ik.data() + ID - R, R, j * ratio, fcomp, false);
            for (int d = 0; d < D; ++d) rck[(size_t) j * D + d] = __half2float(__float2half((float) L[d]));
            for (int i = 0; i < ID; ++i) rik[(size_t) j * ID + i] = __half2float(__float2half((float) ik[i]));
        }
        check("compress latents", gckf, rck, 3e-3);
        check("compress index keys", gikf, rik, 3e-3);
        // commit 3 rows: pos0 + 3 = 44 even -> no open group (state untouched); commit 2 -> 43 odd: state = row 1
        ds_compress_commit(d_kv, d_sc, d_stk, d_sts, 3, ratio, D, d_pos0, st);
        CUDA_CHECK(cudaDeviceSynchronize());
        { auto s1 = down(d_stk, D); std::vector<double> r1(stk.begin(), stk.end()); check("compress_commit (even)", s1, r1, 0); }
        ds_compress_commit(d_kv, d_sc, d_stk, d_sts, 2, ratio, D, d_pos0, st);
        CUDA_CHECK(cudaDeviceSynchronize());
        { auto s1 = down(d_stk, D); std::vector<double> r1(kv.begin() + D, kv.begin() + 2 * D); check("compress_commit (odd)", s1, r1, 0); }
    }

    // ---- indexer: scores, candidate blocks, top-k
    {
        const int ratio = 1, pos0 = 3000, n_max = 3200, bs = 8, k_blocks = 80, topk = 512;
        const int64_t lds = 4096;
        std::vector<float> iq((size_t) T * IH * ID), iw((size_t) T * IH);
        std::vector<half> ikc((size_t) n_max * ID);
        std::vector<double> ikf(ikc.size());
        for (auto & v : iq) v = rnd();
        for (auto & v : iw) v = rnd(-1, 1);
        for (size_t i = 0; i < ikc.size(); ++i) { const float v = rnd(); ikc[i] = __float2half(v); ikf[i] = __half2float(ikc[i]); }
        int * d_pos0 = up(std::vector<int>{pos0});
        float * d_iq = up(iq), * d_iw = up(iw), * d_scores, * d_scratch;
        half * d_ikc = up(ikc);
        CUDA_CHECK(cudaMalloc(&d_scores, (size_t) T * lds * 4));
        const int64_t ldb = (lds + bs - 1) / bs;
        CUDA_CHECK(cudaMalloc(&d_scratch, (size_t) T * ldb * 4));
        const int64_t mask_words = ds_candidate_words(ldb);
        uint32_t * d_cand;
        CUDA_CHECK(cudaMalloc(&d_cand, (size_t) T * mask_words * sizeof(uint32_t)));
        int32_t * d_idx; CUDA_CHECK(cudaMalloc(&d_idx, (size_t) T * topk * 4));
        ds_index_scores(d_iq, d_ikc, d_iw, d_scores, T, IH, ID, ratio, n_max, lds, d_pos0, st);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto sc = down(d_scores, (size_t) T * lds);
        std::vector<double> rsc((size_t) T * n_max);
        std::vector<float> gsc((size_t) T * n_max);
        for (int t = 0; t < T; ++t) {
            const int nvis = (pos0 + t + 1) / ratio;
            for (int c = 0; c < n_max; ++c) {
                double a = -INFINITY;
                if (c < nvis) {
                    a = 0;
                    for (int h = 0; h < IH; ++h) { double d = 0; for (int i = 0; i < ID; ++i) d += iq[((size_t) t * IH + h) * ID + i] * ikf[(size_t) c * ID + i]; a += std::max(d, 0.0) * iw[t * IH + h]; }
                }
                rsc[(size_t) t * n_max + c] = a;
                gsc[(size_t) t * n_max + c] = sc[(size_t) t * lds + c];
            }
        }
        {   // compare finite entries only (the -inf tail is checked by equality)
            double maxe = 0; int infbad = 0;
            for (size_t i = 0; i < rsc.size(); ++i) {
                if (std::isinf(rsc[i])) { if (!std::isinf(gsc[i])) ++infbad; continue; }
                maxe = std::max(maxe, fabs(rsc[i] - gsc[i]));
            }
            printf("%-28s max err %.3e, bad -inf %d%s\n", "index_scores", maxe, infbad, maxe > 1e-3 || infbad ? "  FAIL" : "");
            if (maxe > 1e-3 || infbad) ++fails;
        }
        // candidate blocks from the reference scores, then top-k inside them
        ds_cand_blocks(d_scores, lds, T, ratio, bs, k_blocks, (n_max + bs - 1) / bs, d_pos0, d_scratch, d_cand, st);
        ds_topk_select(d_scores, lds, T, ratio, topk, d_pos0, d_cand, bs, d_idx, st);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto cand = down(d_cand, (size_t) T * mask_words);
        auto allowed = [&](int t, int b) { return (cand[(size_t) t * mask_words + b / 32] >> (b % 32)) & 1u; };
        auto idx = down(d_idx, (size_t) T * topk);
        int bad = 0;
        for (int t = 0; t < T; ++t) {
            const int nvis = (pos0 + t + 1) / ratio, nb = (nvis + bs - 1) / bs;
            std::vector<std::pair<double, int>> bsc(nb);
            for (int b = 0; b < nb; ++b) {
                double m = -INFINITY;
                for (int c = b * bs; c < std::min(nvis, (b + 1) * bs); ++c) m = std::max(m, (double) gsc[(size_t) t * n_max + c]);
                if (b == (nvis - 1) / bs) m = 1e38;
                bsc[b] = {-m, b};
            }
            std::sort(bsc.begin(), bsc.end());
            std::vector<char> ref_c(ldb, 0);
            for (int j = 0; j < std::min(k_blocks, nb); ++j) ref_c[bsc[j].second] = 1;
            // the mask may differ only among tied block scores: compare the set of scores
            int diff = 0;
            for (int b = 0; b < nb; ++b) if (ref_c[b] != allowed(t, b)) ++diff;
            // top-k: the chosen scores must equal the reference's k best scores among candidates
            std::vector<double> pool;
            for (int c = 0; c < nvis; ++c) if (allowed(t, c / bs)) pool.push_back(gsc[(size_t) t * n_max + c]);
            std::sort(pool.rbegin(), pool.rend());
            std::vector<double> got;
            for (int j = 0; j < topk; ++j) { const int c = idx[(size_t) t * topk + j]; if (c >= 0) got.push_back(gsc[(size_t) t * n_max + c]); }
            std::sort(got.rbegin(), got.rend());
            int kk = std::min<int>(topk, (int) pool.size());
            bool ok = (int) got.size() == kk;
            for (int j = 0; ok && j < kk; ++j) ok = got[j] == pool[j];
            // distinct indices
            std::vector<int> ids; for (int j = 0; j < topk; ++j) if (idx[(size_t) t * topk + j] >= 0) ids.push_back(idx[(size_t) t * topk + j]);
            std::sort(ids.begin(), ids.end());
            ok = ok && std::adjacent_find(ids.begin(), ids.end()) == ids.end();
            if (diff || !ok) { ++bad; printf("   t %d: cand diff %d, topk %s\n", t, diff, ok ? "ok" : "WRONG"); }
        }
        printf("%-28s %s\n", "cand_blocks + topk_select", bad ? "FAIL" : "ok");
        if (bad) ++fails;
        // Poison output so skipped writes cannot accidentally reuse the earlier dense scores.
        CUDA_CHECK(cudaMemsetAsync(d_scores, 0xff, (size_t) T * lds * sizeof(float), st));
        const int last_visible = (pos0 + T) / ratio;
        ds_index_scores(d_iq, d_ikc, d_iw, d_scores, T, IH, ID, ratio, last_visible, lds, d_pos0, st, d_cand, bs);
        ds_topk_select(d_scores, lds, T, ratio, topk, d_pos0, d_cand, bs, d_idx, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        const auto masked_scores = down(d_scores, (size_t) T * lds);
        const auto masked_idx = down(d_idx, (size_t) T * topk);
        bool masked_ok = true;
        for (int t = 0; t < T; ++t) {
            const int nvis = (pos0 + t + 1) / ratio;
            for (int c = 0; c < nvis; ++c) {
                const size_t offset = (size_t) t * lds + c;
                masked_ok &= allowed(t, c / bs)
                    ? masked_scores[offset] == sc[offset] : std::isnan(masked_scores[offset]);
            }
            const auto first = (size_t) t * topk;
            std::vector<int32_t> expected(idx.begin() + first, idx.begin() + first + topk);
            std::vector<int32_t> actual(masked_idx.begin() + first, masked_idx.begin() + first + topk);
            std::sort(expected.begin(), expected.end());
            std::sort(actual.begin(), actual.end());
            masked_ok &= expected == actual;
        }
        printf("%-28s %s\n", "masked index scores", masked_ok ? "ok" : "FAIL");
        if (!masked_ok) ++fails;
        // top-k without candidates on a short context (n_vis < k)
        ds_index_scores(d_iq, d_ikc, d_iw, d_scores, T, IH, ID, ratio, n_max, lds, d_pos0, st);
        int * d_p2 = up(std::vector<int>{10});
        ds_topk_select(d_scores, lds, T, ratio, topk, d_p2, nullptr, bs, d_idx, st);
        CUDA_CHECK(cudaDeviceSynchronize());
        idx = down(d_idx, (size_t) T * topk);
        int bad2 = 0;
        for (int t = 0; t < T; ++t) {
            const int nvis = 10 + t + 1;
            std::vector<int> ids;
            for (int j = 0; j < topk; ++j) { const int c = idx[(size_t) t * topk + j]; if (j < nvis ? c < 0 || c >= nvis : c != -1) ++bad2; if (c >= 0) ids.push_back(c); }
            std::sort(ids.begin(), ids.end());
            if ((int) ids.size() != nvis || std::adjacent_find(ids.begin(), ids.end()) != ids.end()) ++bad2;
        }
        printf("%-28s %s\n", "topk_select (short)", bad2 ? "FAIL" : "ok");
        if (bad2) ++fails;
        ds_cand_blocks(d_scores, lds, T, ratio, bs, k_blocks, (10 + T + bs - 1) / bs, d_p2, d_scratch, d_cand, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        const auto full_mask = down(d_cand, (size_t) T * mask_words);
        bool full_mask_ok = true;
        for (int t = 0; t < T; ++t) {
            const int blocks = (10 + t + 1 + bs - 1) / bs;
            full_mask_ok &= full_mask[(size_t) t * mask_words] == (1u << blocks) - 1;
        }
        printf("%-28s %s\n", "candidate mask (all visible)", full_mask_ok ? "ok" : "FAIL");
        if (!full_mask_ok) ++fails;
        // The compact path may see stale bits beyond the visible blocks and a partial final block.
        {
            std::vector<uint32_t> compact_mask((size_t) T * mask_words);
            for (int t = 0; t < T; ++t)
                compact_mask[(size_t) t * mask_words] = (1u << 31) | (t ? 2u : 0u);
            DevBuf<int> blocks, counts;
            blocks.alloc(T);
            counts.alloc(T);
            CUDA_CHECK(cudaMemcpyAsync(d_cand, compact_mask.data(), compact_mask.size() * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemsetAsync(d_scores, 0xff, (size_t) T * lds * sizeof(float), st));
            ds_index_scores_compact8(d_iq, d_ikc, d_iw, d_scores, T, IH, ratio, 10 + T, lds, d_p2, d_cand,
                                     1, blocks, counts, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            const auto actual = down(d_scores, (size_t) T * lds);
            const auto picked_counts = down(counts.p, T);
            bool compact_ok = true;
            for (int t = 0; t < T; ++t) {
                compact_ok &= picked_counts[t] == (t ? 1 : 0);
                for (int key = 0; key < 11 + t; ++key) {
                    const size_t offset = (size_t) t * lds + key;
                    compact_ok &= t && key / bs == 1 ? actual[offset] == sc[offset] : std::isnan(actual[offset]);
                }
            }
            printf("%-28s %s\n", "compact index scores", compact_ok ? "ok" : "FAIL");
            if (!compact_ok) ++fails;
        }
        // Exercise the fixed-size path and runtime fallback with short and fully masked rows.
        for (const int candidate_size : {bs, 11}) {
            const int64_t stride = ds_candidate_words((lds + candidate_size - 1) / candidate_size);
            std::vector<uint32_t> thin_mask((size_t) T * stride);
            for (int t = 1; t < T; ++t) thin_mask[(size_t) t * stride] = 1;
            CUDA_CHECK(cudaMemcpyAsync(d_cand, thin_mask.data(), thin_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, st));
            ds_index_scores(d_iq, d_ikc, d_iw, d_scores, T, IH, ID, ratio, 10 + T, lds, d_p2, st, d_cand, candidate_size);
            ds_topk_select(d_scores, lds, T, ratio, topk, d_p2, d_cand, candidate_size, d_idx, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            idx = down(d_idx, (size_t) T * topk);
            bool thin_ok = true;
            for (int t = 0; t < T; ++t) {
                const int count = t == 0 ? 0 : std::min(candidate_size, 10 + t + 1);
                const auto first = idx.begin() + (size_t) t * topk;
                std::sort(first, first + count);
                for (int j = 0; j < topk; ++j) thin_ok &= first[j] == (j < count ? j : -1);
            }
            printf("%-28s size %d: %s\n", "topk_select (thin mask)", candidate_size, thin_ok ? "ok" : "FAIL");
            if (!thin_ok) ++fails;
        }
        {
            constexpr int tc_ratio = 2, start_pos = 3001, tile = 257;
            const int visible_max = (start_pos + T) / tc_ratio;
            CUDA_CHECK(cudaMemcpyAsync(d_pos0, &start_pos, sizeof start_pos, cudaMemcpyHostToDevice, st));
            ds_index_scores(d_iq, d_ikc, d_iw, d_scores, T, IH, ID, tc_ratio, visible_max, lds, d_pos0, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            const auto reference = down(d_scores, (size_t) T * lds);
            Gemm gemm;
            gemm.init(st, 1, 1);
            DevBuf<half> half_query;
            DevBuf<float> dots;
            half_query.alloc((size_t) T * IH * ID);
            dots.alloc((size_t) tile * T * IH);
            CUDA_CHECK(cudaMemsetAsync(d_scores, 0xff, (size_t) T * lds * sizeof(float), st));
            ds_index_scores_tc(gemm, d_iq, d_ikc, d_iw, d_scores, T, IH, ID, tc_ratio, start_pos,
                               visible_max, lds, tile, half_query, dots, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            const auto actual = down(d_scores, (size_t) T * lds);
            float max_error = 0.f, max_score = 0.f;
            bool tc_ok = true;
            for (int t = 0; t < T; ++t) {
                const int visible = (start_pos + t + 1) / tc_ratio;
                for (int c = 0; c < visible_max; ++c) {
                    const size_t offset = (size_t) t * lds + c;
                    if (c < visible) {
                        tc_ok &= std::isfinite(actual[offset]);
                        max_error = std::max(max_error, std::abs(actual[offset] - reference[offset]));
                        max_score = std::max(max_score, std::abs(reference[offset]));
                    } else {
                        tc_ok &= std::isnan(actual[offset]);
                    }
                }
            }
            tc_ok &= max_error <= 0.002f * max_score;
            printf("%-28s max err %.3e / %.3e: %s\n", "tensor-core index ratio 2", max_error, max_score,
                   tc_ok ? "ok" : "FAIL");
            if (!tc_ok) ++fails;
            CUDA_CHECK(cudaMemcpyAsync(d_pos0, &pos0, sizeof pos0, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
        }
        if (env_int("BNK_DS_INDEX_STABLE", 0)) {
            CUDA_CHECK(cudaMemsetAsync(d_scores, 0, (size_t) T * lds * sizeof(float), st));
            ds_topk_select(d_scores, lds, T, ratio, 3, d_p2, nullptr, 0, d_idx, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            const auto tied = down(d_idx, (size_t) T * 3);
            bool stable_ok = true;
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < 3; ++j) stable_ok &= tied[t * 3 + j] == j;
            ds_cand_blocks(d_scores, lds, T, ratio, bs, 3, (n_max + bs - 1) / bs,
                           d_pos0, d_scratch, d_cand, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            const auto tied_blocks = down(d_cand, (size_t) T * mask_words);
            for (int t = 0; t < T; ++t) {
                const size_t row = (size_t) t * mask_words;
                const int newest = (pos0 + t) / bs;
                stable_ok &= tied_blocks[row] == 3u;
                stable_ok &= tied_blocks[row + newest / 32] == (1u << (newest % 32));
            }
            printf("%-28s %s\n", "stable index cutoff ties", stable_ok ? "ok" : "FAIL");
            if (!stable_ok) ++fails;
        }
    }
    // ---- 7. ds_spark_markov_sample: sorted top-K, top_k/top_p/min_p parity vs Sampler, greedy scale=0, and lossless MC
    {
        constexpr int K = 64;
        std::vector<int32_t> h_ids(K);
        std::vector<float> h_vals(K);
        // Deliberately unsorted with a tie on the 2nd/3rd largest values to test exact (val, -id) ordering.
        for (int i = 0; i < K; ++i) {
            h_ids[i] = 1000 + ((i * 37) % K) * 3;
            h_vals[i] = -0.15f * (float) ((i * 19 + 7) % K);
        }
        h_vals[17] = h_vals[5];   // tie to exercise lower-id-first tie-breaking

        int32_t * d_ids = up(h_ids);
        float * d_vals = up(h_vals);
        float * d_inv = up(std::vector<float>{1.f});
        float * d_u = up(std::vector<float>{0.37f});
        DsSparkSampleCfg * d_cfg = nullptr;
        CUDA_CHECK(cudaMalloc(&d_cfg, sizeof(DsSparkSampleCfg)));
        int32_t * d_tok = up(std::vector<int32_t>{-1});
        int32_t * d_next = up(std::vector<int32_t>{-1});
        int32_t * d_cnt = up(std::vector<int32_t>{-1});
        float * d_probs = up(std::vector<float>(K, 0.f));

        struct Case { const char * name; int top_k; float top_p; float min_p; float temp; float scale; };
        const Case cases[] = {
            {"dspark sample default s=1.0", 0, 1.0f, 0.0f, 1.0f, 1.0f},
            {"dspark sample sharp s=0.65",  0, 1.0f, 0.0f, 1.0f, 0.65f},
            {"dspark sample topk20 p95",   20, 0.95f, 0.0f, 1.0f, 0.85f},
            {"dspark sample minp05 p90",    0, 0.90f, 0.05f, 1.0f, 0.75f},
            {"dspark sample greedy s=0",   20, 0.95f, 0.0f, 1.0f, 0.0f},
        };
        Sampler cpu_ref;
        for (const auto & tc : cases) {
            // Re-upload unsorted ids each run because out_ids aliases d_ids in-place (matching DsSpark).
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), K * 4, cudaMemcpyHostToDevice));
            const float inv = tc.scale > 0.f ? (1.f / (tc.temp * tc.scale)) : 0.f;
            const DsSparkSampleCfg cfg{tc.top_k, tc.top_p, tc.min_p};
            CUDA_CHECK(cudaMemcpy(d_inv, &inv, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cfg, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));
            ds_spark_markov_sample(d_ids, d_vals, K, d_inv, d_u, d_cfg, d_tok, d_next, d_ids, d_probs, d_cnt, st);
            CUDA_CHECK(cudaStreamSynchronize(st));

            const auto got_ids = down(d_ids, K);
            const auto got_probs = down(d_probs, K);
            const int32_t got_tok = down(d_tok, 1)[0];
            const int32_t got_next = down(d_next, 1)[0];
            const int32_t got_cnt = down(d_cnt, 1)[0];

            // Build CPU reference sorted descending by (val, -id)
            std::vector<std::pair<int32_t, float>> ord(K);
            for (int i = 0; i < K; ++i) ord[i] = {h_ids[i], h_vals[i]};
            std::sort(ord.begin(), ord.end(), [](const auto & a, const auto & b) {
                return a.second > b.second || (a.second == b.second && a.first < b.first);
            });
            bool ok = (got_tok == got_next);
            if (tc.scale <= 0.f) {
                ok &= (got_cnt == 0 && got_tok == ord[0].first && got_ids[0] == ord[0].first);
            } else {
                const int k_use = (tc.top_k > 0 && tc.top_k < K) ? tc.top_k : K;
                std::vector<int32_t> sids(k_use);
                std::vector<float> svals(k_use);
                for (int i = 0; i < k_use; ++i) { sids[i] = ord[i].first; svals[i] = ord[i].second; }
                SamplingParams sp;
                sp.temperature = tc.temp * tc.scale;
                sp.top_k = tc.top_k;
                sp.top_p = tc.top_p;
                sp.min_p = tc.min_p;
                std::vector<std::pair<int32_t, float>> ref;
                cpu_ref.distribution_topk(sids.data(), svals.data(), k_use, sp, ref);
                ok &= (got_cnt == (int32_t) ref.size());
                double max_pe = 0.0;
                for (int i = 0; i < got_cnt && ok; ++i) {
                    ok &= (got_ids[i] == ref[i].first);
                    if (i > 0) ok &= (got_probs[i - 1] >= got_probs[i] - 1e-6f);
                    max_pe = std::max(max_pe, std::fabs((double) got_probs[i] - (double) ref[i].second));
                }
                ok &= max_pe < 1e-5;
                // Check sampled token matches u = 0.37 on ref
                double acc = 0.0;
                int32_t ref_tok = ref.back().first;
                for (const auto & c : ref) { acc += c.second; if (acc >= 0.37) { ref_tok = c.first; break; } }
                ok &= (got_tok == ref_tok);
            }
            printf("%-28s cnt=%2d tok=%d: %s\n", tc.name, got_cnt, got_tok, ok ? "ok" : "FAIL");
            if (!ok) ++fails;
        }

        // Lossless speculative rejection-sampling check using GPU spark_markov_sample_k proposals on a flatter drafter.
        std::vector<float> lp(K), lq(K);
        std::vector<int32_t> tids(K);
        for (int i = 0; i < K; ++i) {
            tids[i] = i;
            lp[i] = (i == 0) ? 2.4f : (i == 1) ? 1.8f : (i < 6) ? (1.2f - 0.15f * i) : (-1.5f - 0.08f * i);
            lq[i] = 0.65f * lp[i] + ((i % 2 == 0) ? 0.05f : -0.05f);   // flatter drafter (qmax < pmax)
        }
        SamplingParams sp_tgt;
        sp_tgt.temperature = 1.0f; sp_tgt.top_k = 0; sp_tgt.top_p = 1.0f; sp_tgt.min_p = 0.0f;
        std::vector<std::pair<int32_t, float>> pdist;
        cpu_ref.distribution_topk(tids.data(), lp.data(), K, sp_tgt, pdist);
        std::vector<double> pvec(K, 0.0);
        for (const auto & c : pdist) pvec[c.first] = c.second;

        CUDA_CHECK(cudaMemcpy(d_vals, lq.data(), K * 4, cudaMemcpyHostToDevice));
        const DsSparkSampleCfg cfg_def{0, 1.0f, 0.0f};
        CUDA_CHECK(cudaMemcpy(d_cfg, &cfg_def, sizeof(cfg_def), cudaMemcpyHostToDevice));
        double acc_greedy = 0.0, acc_t1 = 0.0, acc_sharp = 0.0;
        Sampler ver, dft;
        ver.seed(123); dft.seed(456);
        constexpr int N = 500000;
        for (float scale : {0.0f, 0.65f, 1.0f}) {
            CUDA_CHECK(cudaMemcpy(d_ids, tids.data(), K * 4, cudaMemcpyHostToDevice));
            const float inv = scale > 0.f ? (1.f / scale) : 0.f;
            CUDA_CHECK(cudaMemcpy(d_inv, &inv, 4, cudaMemcpyHostToDevice));
            ds_spark_markov_sample(d_ids, d_vals, K, d_inv, d_u, d_cfg, d_tok, d_next, d_ids, d_probs, d_cnt, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            const auto gids = down(d_ids, K);
            const auto gprobs = down(d_probs, K);
            const int32_t gcnt = down(d_cnt, 1)[0];
            std::vector<std::pair<int32_t, float>> qdist;
            for (int j = 0; j < gcnt; ++j) qdist.push_back({gids[j], gprobs[j]});
            const int32_t greedy_tok = gids[0];
            double theo_acc = qdist.empty() ? pvec[greedy_tok] : 0.0;
            for (const auto & c : qdist) theo_acc += std::min(pvec[c.first], (double) c.second);
            std::vector<int> hist(K, 0);
            int acc_n = 0;
            for (int n = 0; n < N; ++n) {
                const int32_t d = qdist.empty() ? greedy_tok : dft.draw(qdist);
                const float pd = (float) pvec[d];
                float qd = 1.f;
                if (!qdist.empty()) {
                    qd = 0.f;
                    for (const auto & c : qdist) if (c.first == d) { qd = c.second; break; }
                }
                int32_t out;
                if (ver.uniform() * qd < pd) { out = d; ++acc_n; }
                else out = qdist.empty() ? ver.draw(pdist, d) : ver.draw_residual(pdist, qdist);
                hist[out]++;
            }
            double tv = 0.0;
            for (int t = 0; t < K; ++t) tv += std::fabs((double) hist[t] / N - pvec[t]);
            tv *= 0.5;
            const double emp_acc = (double) acc_n / N;
            const bool ok = tv < 0.005 && std::fabs(emp_acc - theo_acc) < 0.004;
            if (scale == 0.0f) acc_greedy = emp_acc;
            if (scale == 0.65f) acc_sharp = emp_acc;
            if (scale == 1.0f) acc_t1 = emp_acc;
            printf("dspark lossless s=%.2f        TV=%.4f acc=%.4f (theo=%.4f): %s\n",
                   scale, tv, emp_acc, theo_acc, ok ? "ok" : "FAIL");
            if (!ok) ++fails;
        }
        const bool adv = acc_sharp > acc_greedy + 0.05 && acc_sharp > acc_t1 + 0.02;
        printf("%-28s sharp=%.3f > t1=%.3f & greedy=%.3f: %s\n",
               "dspark sharpening gain", acc_sharp, acc_t1, acc_greedy, adv ? "ok" : "FAIL");
        if (!adv) ++fails;

        cudaFree(d_ids); cudaFree(d_vals); cudaFree(d_inv); cudaFree(d_u); cudaFree(d_cfg);
        cudaFree(d_tok); cudaFree(d_next); cudaFree(d_cnt); cudaFree(d_probs);
    }
    // ---- 8. SWA p_lo window clamping (skipped-tail bounded replay: zeroed slots < p_lo must NOT dilute softmax)
    {
        constexpr int H = 32, D = 512, W = 128, R = 64;
        constexpr int T_dec = 4, T_pf = 32;
        const int pos0 = 200, p_lo = 200;   // positions < 200 are zeroed in ring; pos 200.. attend ONLY to >= 200
        const auto inv_f = ds_rope_inv_freq(R, 1e4f, 1.f, 0, 32.f, 1.f);
        auto h_sinks = rand_vec(H, 0.3f);
        auto h_q = rand_vec((size_t) T_pf * H * D, 0.35f);
        std::vector<half> h_ring((size_t) kDsRing * D, __float2half(0.f));
        auto h_k_real = rand_vec((size_t) T_pf * D, 0.4f);
        for (int t = 0; t < T_pf; ++t)
            for (int d = 0; d < D; ++d)
                h_ring[(size_t) ((pos0 + t) % kDsRing) * D + d] = __float2half(h_k_real[(size_t) t * D + d]);
        // Linear buffer starting at origin = pos0 - 32 (so 32 leading zero rows exist before p_lo!)
        const int origin = pos0 - 32;
        std::vector<half> h_kwin((size_t) (32 + T_pf) * D, __float2half(0.f));
        for (int t = 0; t < T_pf; ++t)
            for (int d = 0; d < D; ++d)
                h_kwin[(size_t) (32 + t) * D + d] = __float2half(h_k_real[(size_t) t * D + d]);

        float * d_q = up(h_q), * d_sinks = up(h_sinks), * d_invf = up(inv_f);
        half * d_ring = up(h_ring), * d_kwin = up(h_kwin);
        int * d_p0 = up(std::vector<int>{pos0});
        DevBuf<float> d_out, d_po, d_pml;
        d_out.alloc((size_t) T_pf * H * D);
        d_po.alloc((size_t) 10 * T_dec * H * D);
        d_pml.alloc((size_t) 10 * T_dec * H * 2);
        const float scale = 1.f / sqrtf((float) D);

        // CPU reference for window-only attention with p_lo clamping
        auto cpu_swa_ref = [&](int T_check) {
            std::vector<float> ref((size_t) T_check * H * D, 0.f);
            for (int t = 0; t < T_check; ++t) {
                const int pos = pos0 + t;
                const int p_first = std::max(p_lo, pos - W + 1);
                for (int h = 0; h < H; ++h) {
                    const float * qp = h_q.data() + ((size_t) t * H + h) * D;
                    std::vector<double> scores;
                    double mx = (double) h_sinks[h];
                    for (int p = p_first; p <= pos; ++p) {
                        double dot = 0.0;
                        const half * kp = h_ring.data() + (size_t) (p % kDsRing) * D;
                        for (int d = 0; d < D; ++d) dot += (double) qp[d] * (double) __half2float(kp[d]);
                        dot *= (double) scale;
                        scores.push_back(dot);
                        mx = std::max(mx, dot);
                    }
                    double l = exp((double) h_sinks[h] - mx);
                    std::vector<double> acc(D, 0.0);
                    for (size_t j = 0; j < scores.size(); ++j) {
                        const double w = exp(scores[j] - mx);
                        l += w;
                        const half * kp = h_ring.data() + (size_t) ((p_first + (int) j) % kDsRing) * D;
                        for (int d = 0; d < D; ++d) acc[d] += w * (double) __half2float(kp[d]);
                    }
                    for (int d = 0; d < D; ++d) acc[d] /= l;
                    const int r0 = D - R;
                    for (int i = 0; i < R / 2; ++i) {
                        const double th = fmod((double) pos * (double) inv_f[i], 6.283185307179586);
                        const double sn = sin(th), cs = cos(th);
                        const double a = acc[r0 + 2 * i], b = acc[r0 + 2 * i + 1];
                        acc[r0 + 2 * i] = a * cs + b * sn;
                        acc[r0 + 2 * i + 1] = -a * sn + b * cs;
                    }
                    for (int d = 0; d < D; ++d) ref[((size_t) t * H + h) * D + d] = (float) acc[d];
                }
            }
            return ref;
        };
        const auto ref_dec = cpu_swa_ref(T_dec);
        const auto ref_pf = cpu_swa_ref(T_pf);

        // 8a. Decode FP16 TC split-K path with p_lo
        ds_attention(d_q, d_ring, nullptr, nullptr, 0, d_sinks, d_out.p, T_dec, H, D, W, R, d_p0, d_invf, scale, st,
                     -1, d_po.p, d_pml.p, nullptr, 0, p_lo);
        CUDA_CHECK(cudaStreamSynchronize(st));
        auto got = down(d_out.p, (size_t) T_dec * H * D);
        check("swa p_lo (dec fp16_tc)", got, ref_dec, 3e-3f);

        // 8b. Decode attention_split_k path (part_o = nullptr) with p_lo
        ds_attention(d_q, d_ring, nullptr, nullptr, 0, d_sinks, d_out.p, T_dec, H, D, W, R, d_p0, d_invf, scale, st,
                     -1, nullptr, nullptr, nullptr, 0, p_lo);
        CUDA_CHECK(cudaStreamSynchronize(st));
        got = down(d_out.p, (size_t) T_dec * H * D);
        check("swa p_lo (dec split_k)", got, ref_dec, 2e-3f);

        // 8c. Prefill TC path (T=32, origin = pos0 - 32 < p_lo)
        ds_attention(d_q, d_kwin, nullptr, nullptr, 0, d_sinks, d_out.p, T_pf, H, D, W, R, d_p0, d_invf, scale, st,
                     origin, nullptr, nullptr, nullptr, 0, p_lo);
        CUDA_CHECK(cudaStreamSynchronize(st));
        got = down(d_out.p, (size_t) T_pf * H * D);
        check("swa p_lo (pf tc_k)", got, ref_pf, 3e-3f);

        // 8d. Verify p_lo = 0 actually suffers dilution on zeroed slots (confirms test is meaningful!)
        ds_attention(d_q, d_kwin, nullptr, nullptr, 0, d_sinks, d_out.p, T_pf, H, D, W, R, d_p0, d_invf, scale, st,
                     origin, nullptr, nullptr, nullptr, 0, 0);
        CUDA_CHECK(cudaStreamSynchronize(st));
        const auto diluted = down(d_out.p, (size_t) T_pf * H * D);
        float max_diff = 0.f;
        for (size_t i = 0; i < ref_pf.size(); ++i) max_diff = std::max(max_diff, std::fabs(diluted[i] - ref_pf[i]));
        const bool dil_seen = max_diff > 0.05f;
        printf("%-28s unclamped dilution %.3f: %s\n", "swa p_lo (control)", max_diff, dil_seen ? "ok" : "FAIL");
        if (!dil_seen) ++fails;

        cudaFree(d_q); cudaFree(d_sinks); cudaFree(d_invf); cudaFree(d_ring); cudaFree(d_kwin); cudaFree(d_p0);
    }
    // ---- 9. Compact candidate-block indexing (cand_blocks_compact -> index_scores_cand_compact -> topk_select_cand_compact)
    {
        constexpr int T = 4, IH = 32, ID = 128, ratio = 1, bs = 8, k_blocks = 2048, topk = 512;
        const int pos0 = 18000, n_max = pos0 + T, lds = n_max;
        const int n_blocks = (n_max + bs - 1) / bs;
        const int64_t lds_c = (int64_t) k_blocks * bs;
        const int64_t mask_words = ds_candidate_words(n_blocks);
        auto h_iq = rand_vec((size_t) T * IH * ID, 0.3f);
        auto h_iw = rand_vec((size_t) T * IH, 0.5f);
        auto h_ik_f = rand_vec((size_t) n_max * ID, 0.3f);
        std::vector<half> h_ik(h_ik_f.size());
        for (size_t i = 0; i < h_ik.size(); ++i) h_ik[i] = __float2half(h_ik_f[i]);
        // Layer 20 dense scores to drive candidate block selection
        auto h_l20 = rand_vec((size_t) T * lds, 1.0f);

        float * d_iq = up(h_iq), * d_iw = up(h_iw), * d_l20 = up(h_l20);
        half * d_ik = up(h_ik);
        int * d_p0 = up(std::vector<int>{pos0});
        DevBuf<float> d_scores_ref, d_scores_c, d_scratch;
        DevBuf<uint32_t> d_mask;
        DevBuf<int32_t> d_cand_ids, d_cand_cnt, d_idx_ref, d_idx_c;
        d_scores_ref.alloc((size_t) T * lds);
        d_scores_c.alloc((size_t) T * lds_c);
        d_scratch.alloc((size_t) T * n_blocks);
        d_mask.alloc((size_t) T * mask_words);
        d_cand_ids.alloc((size_t) T * k_blocks);
        d_cand_cnt.alloc(T);
        d_idx_ref.alloc((size_t) T * topk);
        d_idx_c.alloc((size_t) T * topk);

        // Bitmask reference path
        ds_cand_blocks(d_l20, lds, T, ratio, bs, k_blocks, n_blocks, d_p0, d_scratch.p, d_mask.p, st);
        ds_index_scores(d_iq, d_ik, d_iw, d_scores_ref.p, T, IH, ID, ratio, n_max, lds, d_p0, st);
        ds_topk_select(d_scores_ref.p, lds, T, ratio, topk, d_p0, d_mask.p, bs, d_idx_ref.p, st);

        // Compact candidate-block path (poison scores_c first)
        CUDA_CHECK(cudaMemsetAsync(d_scores_c.p, 0xff, d_scores_c.n * sizeof(float), st));
        ds_cand_blocks_compact(d_l20, lds, T, ratio, bs, k_blocks, n_blocks, d_p0, d_scratch.p, d_cand_ids.p, d_cand_cnt.p, st);
        ds_index_scores_cand_compact(d_iq, d_ik, d_iw, d_scores_c.p, lds_c, T, IH, ID, ratio, bs, k_blocks, d_p0,
                                     d_cand_ids.p, d_cand_cnt.p, st);
        ds_topk_select_cand_compact(d_scores_c.p, lds_c, T, ratio, bs, k_blocks, topk, d_p0,
                                    d_cand_ids.p, d_cand_cnt.p, d_idx_c.p, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        // 9a. Verify exact block set match between ds_cand_blocks and ds_cand_blocks_compact
        const auto h_mask = down(d_mask.p, d_mask.n);
        const auto h_cids = down(d_cand_ids.p, d_cand_ids.n);
        const auto h_ccnt = down(d_cand_cnt.p, T);
        bool blk_ok = true;
        for (int t = 0; t < T; ++t) {
            std::vector<int32_t> ref_b, got_b(h_cids.begin() + (size_t) t * k_blocks,
                                              h_cids.begin() + (size_t) t * k_blocks + h_ccnt[t]);
            for (int b = 0; b < n_blocks; ++b)
                if ((h_mask[(size_t) t * mask_words + b / 32] >> (b & 31)) & 1u) ref_b.push_back(b);
            std::sort(got_b.begin(), got_b.end());
            blk_ok &= (ref_b == got_b);
        }
        printf("%-28s %s\n", "cand_blocks_compact set", blk_ok ? "ok" : "FAIL");
        if (!blk_ok) ++fails;

        // 9b. Verify compact scores match dense scores on every selected block key
        const auto sc_ref = down(d_scores_ref.p, d_scores_ref.n);
        const auto sc_c = down(d_scores_c.p, d_scores_c.n);
        float max_e = 0.f, max_v = 0.f;
        for (int t = 0; t < T; ++t) {
            const int n_vis = (pos0 + t + 1) / ratio;
            for (int bi = 0; bi < h_ccnt[t]; ++bi) {
                const int b = h_cids[(size_t) t * k_blocks + bi];
                for (int o = 0; o < bs; ++o) {
                    const int kidx = b * bs + o;
                    if (kidx >= n_vis) continue;
                    const float rv = sc_ref[(size_t) t * lds + kidx];
                    const float cv = sc_c[(size_t) t * lds_c + (size_t) bi * bs + o];
                    max_e = std::max(max_e, std::fabs(cv - rv));
                    max_v = std::max(max_v, std::fabs(rv));
                }
            }
        }
        const bool sc_ok = max_e <= 3e-3f * std::max(1.f, max_v);
        printf("%-28s max err %.3e / %.3e: %s\n", "index_scores_cand_compact", max_e, max_v, sc_ok ? "ok" : "FAIL");
        if (!sc_ok) ++fails;

        // 9c. Verify top-k selected key agreement
        auto idx_ref = down(d_idx_ref.p, d_idx_ref.n);
        auto idx_c = down(d_idx_c.p, d_idx_c.n);
        int hits = 0, total = 0;
        for (int t = 0; t < T; ++t) {
            auto r0 = idx_ref.begin() + (size_t) t * topk;
            auto c0 = idx_c.begin() + (size_t) t * topk;
            std::sort(r0, r0 + topk);
            std::sort(c0, c0 + topk);
            for (int j = 0; j < topk; ++j)
                if (r0[j] >= 0) { ++total; hits += std::binary_search(c0, c0 + topk, r0[j]); }
        }
        const double agree = 100.0 * hits / std::max(1, total);
        const bool topk_ok = agree >= 99.5;
        printf("%-28s agree %.2f%% (%d/%d): %s\n", "topk_select_cand_compact", agree, hits, total, topk_ok ? "ok" : "FAIL");
        if (!topk_ok) ++fails;

        // 9d. Short context (n_blocks < k_blocks) + ±0.0f tie stability
        const int p_short = 25;
        CUDA_CHECK(cudaMemcpyAsync(d_p0, &p_short, 4, cudaMemcpyHostToDevice, st));
        ds_cand_blocks_compact(d_l20, lds, T, ratio, bs, k_blocks, (p_short + T + bs - 1) / bs, d_p0,
                               d_scratch.p, d_cand_ids.p, d_cand_cnt.p, st);
        ds_index_scores_cand_compact(d_iq, d_ik, d_iw, d_scores_c.p, lds_c, T, IH, ID, ratio, bs, k_blocks, d_p0,
                                     d_cand_ids.p, d_cand_cnt.p, st);
        ds_topk_select_cand_compact(d_scores_c.p, lds_c, T, ratio, bs, k_blocks, topk, d_p0,
                                    d_cand_ids.p, d_cand_cnt.p, d_idx_c.p, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        auto idx_sh = down(d_idx_c.p, d_idx_c.n);
        bool sh_ok = true;
        for (int t = 0; t < T; ++t) {
            const int nv = p_short + t + 1;
            auto c0 = idx_sh.begin() + (size_t) t * topk;
            std::sort(c0, c0 + nv);
            for (int j = 0; j < nv; ++j) sh_ok &= (c0[j] == j);
            for (int j = nv; j < topk; ++j) sh_ok &= (c0[j] == -1);
        }
        printf("%-28s %s\n", "cand_compact short ctx", sh_ok ? "ok" : "FAIL");
        if (!sh_ok) ++fails;

        if (env_int("BNK_DS_INDEX_STABLE", 0)) {
            std::vector<float> z_scores((size_t) T * lds, 0.f);
            for (size_t i = 0; i < z_scores.size(); i += 2) z_scores[i] = -0.0f;
            CUDA_CHECK(cudaMemcpyAsync(d_scores_ref.p, z_scores.data(), z_scores.size() * 4, cudaMemcpyHostToDevice, st));
            ds_topk_select(d_scores_ref.p, lds, T, ratio, 5, d_p0, nullptr, 0, d_idx_ref.p, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            const auto tied = down(d_idx_ref.p, (size_t) T * 5);
            bool pmz_ok = true;
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < 5; ++j) pmz_ok &= (tied[t * 5 + j] == j);
            printf("%-28s %s\n", "stable +-0.0f tie order", pmz_ok ? "ok" : "FAIL");
            if (!pmz_ok) ++fails;
        }

        cudaFree(d_iq); cudaFree(d_iw); cudaFree(d_l20); cudaFree(d_ik); cudaFree(d_p0);
    }
    // ---- 10. Fused mHC decode (ds_hc_post_pre_norm_q) + prefill (ds_hc_pre_norm_f16, ds_hc_post_pre_norm_f16, ds_hc_mixes_gemm)
    {
        constexpr int hc = 4, E = 2560, T_dec = 5, T_pf = 64, iters = 20;
        constexpr float eps = 1e-20f, hc_eps = 1e-6f;
        auto h_x = rand_vec((size_t) T_pf * E, 0.5f);
        auto h_res = rand_vec((size_t) T_pf * hc * E, 0.5f);
        auto h_post = rand_vec((size_t) T_pf * hc, 0.5f);
        auto h_comb = rand_vec((size_t) T_pf * hc * hc, 0.3f);
        auto h_npre = rand_vec((size_t) T_pf * hc, 0.4f);
        auto h_w = rand_vec(E, 0.8f);
        auto h_fn = rand_vec((size_t) 24 * hc * E, 0.05f);
        auto h_sc = rand_vec(3, 0.2f);
        auto h_base = rand_vec(24, 0.2f);

        float * d_x = up(h_x), * d_post = up(h_post), * d_comb = up(h_comb), * d_npre = up(h_npre), * d_w = up(h_w);
        float * d_fn = up(h_fn), * d_sc = up(h_sc), * d_base = up(h_base);
        float * d_res_ref = up(h_res), * d_res_f = up(h_res);
        DevBuf<float> d_mix_ref, d_mix_f, d_xn_ref, d_xn_f, d_dots, d_rss;
        DevBuf<float> d_pre_ref, d_post_ref, d_comb_ref, d_pre_g, d_post_g, d_comb_g;
        DevBuf<half> d_x16_ref, d_x16_f;
        d_mix_ref.alloc((size_t) T_pf * E); d_mix_f.alloc((size_t) T_pf * E);
        d_xn_ref.alloc((size_t) T_pf * E); d_xn_f.alloc((size_t) T_pf * E);
        d_x16_ref.alloc((size_t) T_pf * E); d_x16_f.alloc((size_t) T_pf * E);
        d_dots.alloc((size_t) T_pf * 24); d_rss.alloc(T_pf);
        d_pre_ref.alloc((size_t) T_pf * hc); d_post_ref.alloc((size_t) T_pf * hc); d_comb_ref.alloc((size_t) T_pf * hc * hc);
        d_pre_g.alloc((size_t) T_pf * hc); d_post_g.alloc((size_t) T_pf * hc); d_comb_g.alloc((size_t) T_pf * hc * hc);

        DevBuf<int8_t> q1, q2; DevBuf<float> sc1, sc2; DevBuf<int16_t> s1, s2; DevBuf<half> h1, h2;
        q1.alloc((size_t) T_dec * E); sc1.alloc((size_t) T_dec * E / 32); s1.alloc((size_t) T_dec * E / 16); h1.alloc((size_t) T_dec * E);
        q2.alloc((size_t) T_dec * E); sc2.alloc((size_t) T_dec * E / 32); s2.alloc((size_t) T_dec * E / 16); h2.alloc((size_t) T_dec * E);
        ActQ8 a_ref{q1, sc1, s1, h1, E, T_dec, E}, a_f{q2, sc2, s2, h2, E, T_dec, E};

        // 10a. Decode fused ds_hc_post_pre_norm_q vs unfused ds_hc_post + ds_hc_pre_norm_q
        ds_hc_post(d_x, d_res_ref, d_post, d_comb, T_dec, hc, E, st);
        ds_hc_pre_norm_q(d_res_ref, d_npre, d_w, d_mix_ref.p, d_xn_ref.p, T_dec, hc, E, eps, a_ref, st);
        ds_hc_post_pre_norm_q(d_x, d_res_f, d_post, d_comb, d_npre, d_w, d_mix_f.p, d_xn_f.p, T_dec, hc, E, eps, a_f, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        check("hc_post_pre_norm_q (res)", down(d_res_f, (size_t) T_dec * hc * E), down(d_res_ref, (size_t) T_dec * hc * E), 1e-5f);
        check("hc_post_pre_norm_q (xn)", down(d_xn_f.p, (size_t) T_dec * E), down(d_xn_ref.p, (size_t) T_dec * E), 1e-5f);
        const auto qr = down(q1.p, (size_t) T_dec * E), qf = down(q2.p, (size_t) T_dec * E);
        int q_diff = 0;
        for (size_t i = 0; i < qr.size(); ++i) q_diff += std::abs((int) qr[i] - (int) qf[i]) > 1;
        printf("%-28s q8 >1 diffs=%d: %s\n", "hc_post_pre_norm_q (q8)", q_diff, q_diff == 0 ? "ok" : "FAIL");
        if (q_diff) ++fails;

        // 10b. Prefill fused ds_hc_post_pre_norm_f16 + ds_hc_mixes_gemm vs unfused
        CUDA_CHECK(cudaMemcpy(d_res_ref, h_res.data(), h_res.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_res_f, h_res.data(), h_res.size() * 4, cudaMemcpyHostToDevice));
        ds_hc_post(d_x, d_res_ref, d_post, d_comb, T_pf, hc, E, st);
        ds_hc_pre(d_res_ref, d_npre, d_mix_ref.p, T_pf, hc, E, st);
        rmsnorm_rows(d_mix_ref.p, d_w, d_xn_ref.p, T_pf, E, E, E, eps, st);
        f32_to_f16(d_xn_ref.p, d_x16_ref.p, (int64_t) T_pf * E, st);
        ds_hc_mixes(d_res_ref, d_fn, d_sc, d_base, d_pre_ref.p, d_post_ref.p, d_comb_ref.p, T_pf, hc, E, eps, hc_eps, iters, st);

        Gemm gemm;
        gemm.init(st, 1, 1);
        ds_hc_post_pre_norm_f16(d_x, d_res_f, d_post, d_comb, d_npre, d_w, d_xn_f.p, d_x16_f.p, d_rss.p, T_pf, hc, E, eps, st);
        ds_hc_mixes_gemm(gemm, d_res_f, d_fn, d_sc, d_base, d_pre_g.p, d_post_g.p, d_comb_g.p, T_pf, hc, E, eps, hc_eps, iters,
                         d_dots.p, d_rss.p, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        check("hc_post_pre_norm_f16 (res)", down(d_res_f, (size_t) T_pf * hc * E), down(d_res_ref, (size_t) T_pf * hc * E), 1e-5f);
        check("hc_post_pre_norm_f16 (xn)", down(d_xn_f.p, (size_t) T_pf * E), down(d_xn_ref.p, (size_t) T_pf * E), 1e-5f);
        check("hc_mixes_gemm (pre)", down(d_pre_g.p, (size_t) T_pf * hc), down(d_pre_ref.p, (size_t) T_pf * hc), 1e-4f);
        check("hc_mixes_gemm (post)", down(d_post_g.p, (size_t) T_pf * hc), down(d_post_ref.p, (size_t) T_pf * hc), 1e-4f);
        check("hc_mixes_gemm (comb)", down(d_comb_g.p, (size_t) T_pf * hc * hc), down(d_comb_ref.p, (size_t) T_pf * hc * hc), 1e-4f);

        // 10c. Massive-activation BOS token at real prefill chunk size (T=2048, E=5120, |res| > 65504 FP16 max) must stay exact FP32!
        {
            constexpr int T_big = 2048, E_big = 5120;
            DevBuf<float> d_rb, d_fb, d_db, d_rssb, d_pre_r, d_post_r, d_comb_r, d_pre_b, d_post_b, d_comb_b;
            d_rb.alloc((size_t) T_big * hc * E_big);
            d_fb.alloc((size_t) 24 * hc * E_big);
            d_db.alloc((size_t) T_big * 24);
            d_rssb.alloc(T_big);
            d_pre_r.alloc((size_t) T_big * hc); d_post_r.alloc((size_t) T_big * hc); d_comb_r.alloc((size_t) T_big * hc * hc);
            d_pre_b.alloc((size_t) T_big * hc); d_post_b.alloc((size_t) T_big * hc); d_comb_b.alloc((size_t) T_big * hc * hc);
            CUDA_CHECK(cudaMemset(d_rb.p, 0, d_rb.n * 4));
            std::vector<float> row0((size_t) hc * E_big, 0.25f);
            for (int c = 0; c < 16; ++c) { row0[c * 2] = 350000.f; row0[c * 2 + 1] = -350000.f; }
            CUDA_CHECK(cudaMemcpy(d_rb.p, row0.data(), row0.size() * 4, cudaMemcpyHostToDevice));
            auto h_fb = rand_vec((size_t) 24 * hc * E_big, 0.05f);
            CUDA_CHECK(cudaMemcpy(d_fb.p, h_fb.data(), h_fb.size() * 4, cudaMemcpyHostToDevice));
            ds_hc_mixes(d_rb.p, d_fb.p, d_sc, d_base, d_pre_r.p, d_post_r.p, d_comb_r.p, T_big, hc, E_big, eps, hc_eps, iters, st);
            ds_hc_mixes_gemm(gemm, d_rb.p, d_fb.p, d_sc, d_base, d_pre_b.p, d_post_b.p, d_comb_b.p, T_big, hc, E_big, eps, hc_eps, iters,
                             d_db.p, nullptr, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            check("hc_mixes_gemm 2048 big pre", down(d_pre_b.p, hc), down(d_pre_r.p, hc), 1e-4f);
            check("hc_mixes_gemm 2048 big post", down(d_post_b.p, hc), down(d_post_r.p, hc), 1e-4f);
            check("hc_mixes_gemm 2048 big comb", down(d_comb_b.p, hc * hc), down(d_comb_r.p, hc * hc), 1e-4f);
        }

        cudaFree(d_x); cudaFree(d_post); cudaFree(d_comb); cudaFree(d_npre); cudaFree(d_w);
        cudaFree(d_fn); cudaFree(d_sc); cudaFree(d_base); cudaFree(d_res_ref); cudaFree(d_res_f);
    }
    // ---- 11. ds_spark_conf with temperature calibration (inv_temp)
    {
        constexpr int E = 2560, RK = 256;
        auto h_m = rand_vec(E, 0.3f), h_w1 = rand_vec(RK, 0.3f), h_cw = rand_vec(E + RK, 0.15f);
        float * d_m = up(h_m), * d_w1 = up(h_w1), * d_cw = up(h_cw);
        DevBuf<float> d_c; d_c.alloc(1);
        double dot = 0.0;
        for (int i = 0; i < E; ++i) dot += (double) h_m[i] * h_cw[i];
        for (int i = 0; i < RK; ++i) dot += (double) h_w1[i] * h_cw[E + i];
        bool ok = true;
        for (float inv_t : {1.0f, 0.5f, 2.0f}) {
            ds_spark_conf(d_m, d_w1, d_cw, E, RK, d_c.p, st, inv_t);
            CUDA_CHECK(cudaStreamSynchronize(st));
            const float got = down(d_c.p, 1)[0];
            const float ref = (float) (1.0 / (1.0 + exp(-dot * inv_t)));
            ok &= std::fabs(got - ref) < 1e-5f;
        }
        printf("%-28s %s\n", "ds_spark_conf inv_temp", ok ? "ok" : "FAIL");
        if (!ok) ++fails;
        cudaFree(d_m); cudaFree(d_w1); cudaFree(d_cw);
    }
    printf(fails ? "\n%d FAILURES\n" : "\nall ok\n", fails);
    return fails ? 1 : 0;
}
