// Flash-Next QSA decode against unquantized FP32 K/V. Usage: test_qwen4_kv [--filter substring]
//
// Gates (plan 2026-12-28): kvq f16 1e-3, q8 0.05, fp8 0.10, nvfp4 0.20; PR-DREA bnkv/bnkv3/bnko
// relL2 < 0.003 AND cos > 0.999; E8 zero-host bnkv6/bnkv5 at their format SNR floor, calibrated on
// the first passing run at ~1.3x the best observed relL2 (numbers recorded on kE8Gate* below).
// Task 3 rewind arms: rewind-<mode>-{enginepath,invalidate} replays store-prefix -> T=8 spec
// window at 2048 -> reject tail -> re-store C over 2052..2055 -> decode at 2056 in one harness,
// and compares against a no-spec control (same sequence, committed rows stored once). Both gated
// with the mode's own gate. Outcome 2026-12-28: all rewind variants (enginepath AND invalidate)
// passed BIT-EXACT at hkv3 AND hkv2 — wrong-token reads beyond the committed end are impossible
// (sel blocks < pos0/4, tail ends at pos0+1, cache hits require tag==pos), so the engine needs
// no cache invalidation on rewind. truncate-<mode> stores a spec window then decodes at the
// truncated pos0 with NOTHING re-stored; passes gate for all modes (bnko bit-exact; ultra/E8
// lose 6.6e-5..1.64e-3 from exact-ring eviction by the abandoned rows — accepted wart, see
// run_truncate_arm).
// Task 4 arms: mean-<mode>-aftercommit models the FIXED engine mu-freeze order (the freeze at
// engine.cpp fires only when the COMMITTED position, pos() minus pending/speculative rows,
// crosses kBnkvMeanWarmup, so rejected draft rows can never enter mu; re-stored committed rows
// go in BEFORE the single freeze — refreezing is not a fix, see run_mean_arm's probe record).
// The -notail arm's reference follows the kernel's raw-cell sel convention when has_tail=false
// (bnkv_sparse_cell returns sl[idx] verbatim), and that arm's selection is raw cells with
// n_sel*4 = 512 = top_blocks so both readers stay inside the sel row.
// Task 4 outcome: the GQA-12 (Hkv=2) dispatch fix (bnkv.cu run_g(GB=4,HS=3)) flipped every
// Hkv=2 sparse arm green at the mode gate at n<=8192; the n65536 bnkv arms run outside the
// mode's 16K-slot cache residency (all selected keys cold: tau=3e-4 leaves low-weight keys on
// coarse Q4, and the T=5 miss union exceeds the 4096/kv-head refine cap) — their gates are
// calibrated to that cold-set regime (arm_gates below) and anchored in-suite by the
// sparse-bnkv-n65536-T1/T5-hkv3 TC companions, not by the retracted forced-cold probes.
// Task 5 arms: pf-stage-<mode> runs a 40960-row prefill, which crosses kQsaBnkvStageToks=32768 and
// makes prefill.cpp attend through qsa_attention_prefill_staged — 32768-row key tiles (8192 blocks)
// merged through acc_ml — instead of the resident planes; the probe rows are the last 8 of the
// context. With the engine's current-chunk hook (prefill.cpp:398) every tile holds that chunk's
// EXACT FP32 rows, so all five modes land on the reader's own FP16 rounding floor: relL2
// 0.00043112, cos 0.99999991 (gate kPfStageGate = 1.3x). The crossing itself is not vacuous: the
// same arm with n_tot truncated to one tile reads 0.504 (probe record in bnkv_pf_stage_case).
// pf-stage-<mode>-planes drops the hook so the tile is re-dequantized from the compressed planes
// (what a multi-chunk prefill does with an earlier chunk): 0.0041889 bnkv, 0.0063168 bnkv3,
// 0.0210217 bnkv6, 0.0355448 bnkv5, bit-stable, in the modes' SNR order, gated at 1.3x those
// floors. planes-bnkv5 byte-audits the E8_4532 qh planes at Hkv=2/D=256: the store writer and the
// freeze_mean_and_repack writer each cover exactly the budgeted 40 B (v_qh, 5*D/32) and 56 B
// (k_qh, 7*D/32) per (pos, kv-head), and a full-context store + re-pack leaves the guard bytes past
// both plane ends untouched — the plan's undersized-v_qh corruption candidate does NOT exist in the
// current kernels at this geometry, so no engine-side sizing fix cycle is needed.
// Review addendum T5-A adds the reader's leg, planes-bnkv5-readback: the same 2048 rows written by
// store + re-pack are read back through bnkv_dequant_to_f16 (no lb.pf_* hook, so real E8 cells)
// into FP16 buffers with guards past their own ends, and compared with the norm+RoPE rows that went
// in: relL2 0.0458969 (K45 0.0355516, V32 0.0491566), cos 0.99894618, no non-finite value, qh and
// destination guards all clean (gate kPlanesReadbackGate). The reader walks the same 40/56 B cells
// the writers wrote.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/util.h"
#include "kernels/bnkv.h"
#include "kernels/kvq.cuh"
#include "kernels/ops.h"
#include "kernels/qsa.h"

using namespace bnk;

namespace {
constexpr QsaShape sh{24, 2, 256, 4, 128, 4, 512, 64, 1.e7f, 1.e-6f};
constexpr int H = sh.H, Hkv = sh.Hkv, D = sh.D;
constexpr float scale = 1.f / 16;  // 1/sqrt(D)

// E8 zero-host gates, re-calibrated 2026-12-28 at 1.3x the best Hkv=2 (production-geometry)
// observation after the GQA-12 dispatch fix: bnkv6 best 0.01805 (sparse-bnkv6-n1024-T5) -> 0.0235,
// bnkv5 best 0.03105 (sparse-bnkv5-n1024-T5) -> 0.0405. The n8192-T1-nrot256 bisection arms sit
// above those (0.02400 / 0.04109: a different RoPE width re-quantizes the cells) and carry their
// own 1.3x gate in arm_gates. Previous (Task 2) TC-path-calibrated gates: 0.029 / 0.048.
constexpr double kE8GateBnkv6 = 0.0235, kE8GateBnkv5 = 0.0405;

// pf-stage-<mode> gate (Task 5): a single-chunk staged prefill hands the tiler the chunk's own
// exact FP32 rows (prefill.cpp:398 -> bnkv.cu:3636), so every key these arms read is an exact
// FP16 row and the mode's compression is NOT in the read path. The floor is the staged
// tensor-core reader's own rounding (FP16 Q/K/V + __expf): measured 0.00043112 for all five modes
// at N=40960 (identical to 8 digits, because the keys are identical), so the gate is 1.3x that.
constexpr double kPfStageGate = 0.0014;

// planes-bnkv5-readback gate (T5-A): the E8_4532 cell round-trip through the production reader
// (bnkv_dequant_to_f16 over rows written by store + the freeze_mean_and_repack pass, so cells are
// quantized twice as the engine does before the mean freeze, then re-emitted as FP16). Measured
// bit-stably relL2 0.0458969 over both planes (K45 0.0355516 vs its 31.95 dB spec floor 0.0253,
// V32 0.0491566 vs 28.98 dB -> 0.0356: the gap is the second quantization + FP16 output), cos
// 0.99894618. Gate 1.3x the mix, rel-only like the other E8 arms.
constexpr double kPlanesReadbackGate = 0.060;

template <typename U>
void upload(DevBuf<U> & dst, const std::vector<U> & src) {
    dst.alloc(src.size());
    CUDA_CHECK(cudaMemcpy(dst.p, src.data(), src.size() * sizeof(U), cudaMemcpyHostToDevice));
}

void selection(DevBuf<int32_t> & sel, DevBuf<int32_t> & n_sel, int pos0, int T, unsigned seed,
                bool raw_cells = false) {
    std::vector<int32_t> blocks(T * sh.top_blocks), counts(T);
    for (int t = 0; t < T; ++t) {
        // raw_cells mode (the -notail arm): with has_tail=false the kernel reads n_sel*ratio
        // sel entries verbatim as cell positions (bnkv_sparse_cell sl[idx]), so list exactly
        // top_blocks raw cells and set n_sel = top_blocks/ratio to keep both readers inside
        // the sel row; nblocks counts cells, not blocks.
        const int ncells = raw_cells ? sh.top_blocks : sh.top_blocks * sh.ratio;
        const int nblocks = raw_cells ? pos0 + t + 1 : (pos0 + t + 1) / sh.ratio;
        if (nblocks <= ncells) continue;  // n_sel=0 means dense
        auto row = blocks.begin() + t * sh.top_blocks;
        const unsigned start = ((seed + t) * 2654435761u) % nblocks;
        // Avoid repeats if a future context has a multiple of 37 complete blocks.
        const int stride = nblocks % 37 ? 37 : 1;
        counts[t] = sh.top_blocks / (raw_cells ? sh.ratio : 1);
        const int listed = sh.top_blocks;  // entries actually written (and read back)
        for (int i = 0; i < listed; ++i) row[i] = (start + i * stride) % nblocks;
        std::sort(row, row + listed);
    }
    upload(sel, blocks);
    upload(n_sel, counts);
}

// One warp per query head. Only the incomplete block is appended unconditionally (has_tail).
// raw_cells mirrors bnkv_sparse_cell: with has_tail=false the kernel reads sel entries as raw
// cell positions (sl[idx], a ratio=1/DSA convention), not block indices.
__global__ void reference_k(const float * q, const float * k, const float * v, const float * qfull,
                            const int32_t * sel, const int32_t * n_sel, int pos0, float * out,
                            int H, int Hkv, int ratio, int top_blocks, bool has_tail, bool raw_cells) {
    const int w = blockIdx.x, t = w / H, hk = (w % H) / (H / Hkv);
    const int end = pos0 + t + 1, tail = end - end % ratio;
    const int selected = n_sel[t] * ratio;  // both conventions: the kernel walks n_sel*ratio cells
    const int count = selected ? selected + (has_tail ? end - tail : 0) : end;
    float m = -FLT_MAX, sum = 0, acc[8] = {};
    for (int i = 0; i < count; ++i) {
        int pos = i;
        if (selected) {
            if (raw_cells) pos = sel[t * top_blocks + i];
            else pos = i < selected ? sel[t * top_blocks + i / ratio] * ratio + i % ratio
                                    : tail + i - selected;
        }
        const int base = (pos * Hkv + hk) * D + threadIdx.x;
        float dot = 0;
        for (int j = 0; j < 8; ++j)
            dot += q[w * D + threadIdx.x + 32 * j] * k[base + 32 * j];
        for (int d = 16; d; d >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, d);
        const float score = dot * scale, next = fmaxf(m, score);
        const float corr = expf(m - next), p = expf(score - next);
        sum = sum * corr + p;
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * corr + p * v[base + 32 * j];
        m = next;
    }
    for (int j = 0; j < 8; ++j) {
        const int d = threadIdx.x + 32 * j;
        const float gate = qfull[w * 2 * D + D + d];
        out[w * D + d] = acc[j] / sum / (1.f + expf(-gate));
    }
}

// Relative L2 error of a against b — the same metric compare_case prints and gates on.
double rel_l2(const std::vector<float> & a, const std::vector<float> & b) {
    double bb = 0, err = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = double(a[i]) - double(b[i]);
        bb += double(b[i]) * double(b[i]);
        err += e * e;
    }
    return std::sqrt(err / bb);
}

// Host-vector comparison; the printed line format is identical to case_result's.
bool compare_case(const std::string & name, const char * mode, const std::vector<float> & a,
                  const std::vector<float> & b, double gate, double cos_gate) {
    double aa = 0, bb = 0, ab = 0, err = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        aa += x * x;
        bb += y * y;
        ab += x * y;
        err += (x - y) * (x - y);
    }
    const double rel = std::sqrt(err / bb), cos = ab / std::sqrt(aa * bb);
    const bool ok = rel < gate && std::isfinite(cos) && (!cos_gate || cos > cos_gate);
    if (cos_gate)
        printf("[%s] %s mode=%s relL2=%.6g cos=%.8f gate=%.4g cos_gate=%.4g\n", ok ? "OK" : "FAIL",
               name.c_str(), mode, rel, cos, gate, cos_gate);
    else
        printf("[%s] %s mode=%s relL2=%.6g cos=%.8f gate=%.4g\n", ok ? "OK" : "FAIL",
               name.c_str(), mode, rel, cos, gate);
    return ok;
}

// cos_gate = 0 keeps the rel-only gate of the kvq arms; its printed line stays unchanged.
bool case_result(const std::string & name, const char * mode, const float * out, const float * ref, size_t n,
                 double gate, double cos_gate = 0.) {
    std::vector<float> a(n), b(n);
    CUDA_CHECK(cudaMemcpy(a.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), ref, n * sizeof(float), cudaMemcpyDeviceToHost));
    return compare_case(name, mode, a, b, gate, cos_gate);
}

bool kvq_case(const std::string & name, const char * mode, int T, double gate) {
    constexpr int n_kv = 4096;
    const int pos0 = n_kv - T;
    kv_set_mode(kv_mode_parse(mode));
    DevBuf<float> qfull, q, k, v, norm, out, ref, scratch;
    DevBuf<int32_t> sel, n_sel, zero, pos;
    DevBuf<half> kc, vc;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> x(n_kv * Hkv * D);
    for (auto * buf : {&k, &v}) {
        for (size_t i = 0; i < x.size(); ++i) x[i] = normal(rng) * (i % D % 37 == 0 ? 8.f : 1.f);
        upload(*buf, x);
    }
    x.resize(T * H * 2 * D);
    for (float & f : x) f = normal(rng);
    upload(qfull, x);
    upload(norm, std::vector<float>(D, 1.f));
    zero.alloc(1);
    upload(pos, std::vector<int>{pos0});
    selection(sel, n_sel, pos0, T, 7);
    kc.alloc(n_kv * Hkv * kv_row_halves(D));
    vc.alloc(kc.n);
    q.alloc(T * H * D);
    out.alloc(q.n);
    ref.alloc(q.n);
    scratch.alloc(attention_scratch_floats(T, H, D, n_kv));

    // H=0 launches just the KV heads for the prefix, avoiding 4096 rows of unused Q and gates.
    attn_prep(nullptr, k, v, nullptr, norm, nullptr, kc, vc, pos0, 0, Hkv, D, sh.n_rot,
              sh.rope_base, zero, sh.eps, nullptr);
    const int offset = pos0 * Hkv * D;
    attn_prep(qfull, k.p + offset, v.p + offset, norm, norm, q, kc, vc, T, H, Hkv, D, sh.n_rot,
              sh.rope_base, pos, sh.eps, nullptr);
    qsa_attention(q, kc, vc, qfull, sel, n_sel, out, T, sh, pos, scale, scratch, nullptr);
    CUDA_CHECK(cudaGetLastError());

    // Apply the same norm and partial RoPE to the original keys, keeping FP32 throughout.
    attn_prep_bnkv(nullptr, k, nullptr, norm, nullptr, n_kv, 0, Hkv, D, sh.n_rot,
                   sh.rope_base, zero, sh.eps, nullptr);
    reference_k<<<T * H, 32>>>(q.p, k.p, v.p, qfull.p, sel.p, n_sel.p, pos0, ref.p, H, Hkv,
                               sh.ratio, sh.top_blocks, true, false);
    CUDA_CHECK(cudaGetLastError());
    return case_result(name, mode, out, ref, out.n, gate);
}

// One layer's BnkvLayerBuf wired exactly as Engine::alloc_seq (engine.cpp:730-792) builds it for
// kv_m, plane sizes from bnkv_mode_*_row_bytes / cache caps, ULTRA sub-slicing via
// bnkv_bind_ultra_ptrs, no host planes for the zero-host modes. qh_guard (Task 5's plane-sizing
// audit) over-allocates the two qh planes by that many bytes past their engine-sized end and
// records the sizes, so a kernel that writes past the plane shows up as a touched guard byte.
struct BnkvHarness {
    BnkvLayerBuf lb;
    BnkvScratch sc;
    DevBuf<uint8_t> k_q4, v_q4, k_qh, v_qh, scratch;
    DevBuf<half> k_sc, v_sc, cache_k, cache_v;
    DevBuf<float> mu_k, mu_v;
    DevBuf<int32_t> tag;
    DevBuf<uint32_t> stamp;
    half * host_k = nullptr;
    half * host_v = nullptr;
    size_t kqh_bytes = 0, vqh_bytes = 0, qh_guard_bytes = 0;

    BnkvHarness(int kv_m, int T, int H, int Hkv, int D, int max_ctx, size_t qh_guard = 0, int cold_sets = 0) {
        const bool zh = kv_m == 5 || kv_m == 6;
        lb.format = bnkv_mode_format(kv_m);
        // cold_sets > 0 forces a smaller cold LRU (anchors the cold-refinement regime per arm;
        // the production helper caches BNK_BNKV_ULTRA_SETS in a static, so a mid-run setenv
        // could not do this).
        lb.cache_cold_sets = cold_sets > 0 ? cold_sets : bnkv_mode_cold_sets(kv_m);
        lb.cache_cap = cold_sets > 0 ? kBnkvCacheBase + cold_sets * kBnkvCacheWays : bnkv_mode_cache_cap(kv_m);
        const size_t kq_b = (size_t) max_ctx * bnkv_mode_k_row_bytes(kv_m, Hkv, D);
        const size_t vq_b = (size_t) max_ctx * bnkv_mode_v_row_bytes(kv_m, Hkv, D);
        const size_t kqh_b = (size_t) max_ctx * bnkv_mode_kqh_row_bytes(kv_m, Hkv, D);
        const size_t vqh_b = (size_t) max_ctx * bnkv_mode_vqh_row_bytes(kv_m, Hkv, D);
        const size_t sc_b = (size_t) max_ctx * Hkv * sizeof(half);
        const size_t hb = bnkv_mode_host_bytes(kv_m, max_ctx, Hkv, D);
        // Cross-check against the engine's placement cell formula (engine.cpp:286-292): the test
        // must allocate exactly the bytes the engine budgets per context cell.
        const size_t cell = bnkv_mode_k_row_bytes(kv_m, Hkv, D) + bnkv_mode_v_row_bytes(kv_m, Hkv, D) +
                            (size_t) Hkv * 4 + bnkv_mode_kqh_row_bytes(kv_m, Hkv, D) +
                            bnkv_mode_vqh_row_bytes(kv_m, Hkv, D);
        if (kq_b + vq_b + kqh_b + vqh_b + 2 * sc_b != cell * (size_t) max_ctx) {
            fprintf(stderr, "BnkvHarness: plane bytes %zu != engine cell formula %zu\n",
                    kq_b + vq_b + kqh_b + vqh_b + 2 * sc_b, cell * (size_t) max_ctx);
            exit(2);
        }
        k_q4.alloc(kq_b);
        v_q4.alloc(vq_b);
        if (zh) {
            kqh_bytes = kqh_b;
            vqh_bytes = vqh_b;
            qh_guard_bytes = qh_guard;
            k_qh.alloc(kqh_b + qh_guard);
            v_qh.alloc(vqh_b + qh_guard);
        }
        k_sc.alloc(sc_b / sizeof(half));
        v_sc.alloc(sc_b / sizeof(half));
        mu_k.alloc((size_t) (zh ? 2 : 1) * Hkv * D);
        mu_v.alloc((size_t) (zh ? 2 : 1) * Hkv * D);
        const size_t cache_h = cold_sets == 0 ? bnkv_mode_cache_halves(kv_m, Hkv, D)
            : (kv_m == 4 || kv_m == 7)
              ? (bnkv_align256_h((size_t) kBnkvCacheBase * Hkv * D * sizeof(half))
                 + bnkv_align256_h((size_t) cold_sets * kBnkvCacheWays * Hkv * D * sizeof(int8_t))
                 + bnkv_align256_h((size_t) cold_sets * kBnkvCacheWays * Hkv * sizeof(half))
                 + sizeof(half) - 1) / sizeof(half)
              : (size_t) Hkv * lb.cache_cap * D;
        cache_k.alloc(cache_h);
        cache_v.alloc(cache_h);
        tag.alloc((size_t) Hkv * lb.cache_cap);
        stamp.alloc((size_t) Hkv * lb.cache_cap);
        if (hb > 0) {
            CUDA_CHECK(cudaHostAlloc((void **) &host_k, hb, cudaHostAllocMapped | cudaHostAllocPortable));
            CUDA_CHECK(cudaHostAlloc((void **) &host_v, hb, cudaHostAllocMapped | cudaHostAllocPortable));
        }
        lb.k_q4 = k_q4.p;
        lb.v_q4 = v_q4.p;
        lb.k_qh = zh ? k_qh.p : nullptr;
        lb.v_qh = zh ? v_qh.p : nullptr;
        lb.k_sc = k_sc.p;
        lb.v_sc = v_sc.p;
        lb.mu_k = mu_k.p;
        lb.mu_v = mu_v.p;
        lb.bw_k = zh ? mu_k.p + (size_t) Hkv * D : nullptr;
        lb.bw_v = zh ? mu_v.p + (size_t) Hkv * D : nullptr;
        lb.cache_tag = tag.p;
        lb.cache_stamp = stamp.p;
        bnkv_bind_ultra_ptrs(lb, kv_m, max_ctx, Hkv, D, cache_k.p, cache_v.p, host_k, host_v);
        lb.mu_frozen = false;
        bnkv_layer_reset(lb, Hkv, D, nullptr);
        scratch.alloc(bnkv_scratch_bytes(T, H, Hkv, D, max_ctx, zh));
        CUDA_CHECK(cudaMemset(scratch.p, 0, scratch.n));
        bnkv_scratch_bind(sc, scratch.p, T, H, Hkv, D, max_ctx, zh);
    }
    ~BnkvHarness() {
        if (host_k) cudaFreeHost(host_k);
        if (host_v) cudaFreeHost(host_v);
    }
};

// Prefill rows [0,N) (chunk-0 FP32 calibration + store, mean frozen at 512), store T decode rows
// at [N,N+T), then bnkv_sparse_decode (bnkv_attn_decode when dense) at pos0=N against the FP32
// reference on the same sel (dense: n_sel=0 rows, the reference attends the full [0,pos0+t+1)).
// cold_sets > 0 shrinks the harness cold LRU (forces the cold-refinement regime).
bool bnkv_sparse_case(const std::string & name, const char * mode, int kv_m, int N, int T,
                      int n_rot, int hkv, bool has_tail, double rel_gate, double cos_gate,
                      bool dense = false, int cold_sets = 0) {
    const int nfz = kBnkvMeanWarmup;  // exact FP32 calibration window [16,512) of the prefill chunk
    BnkvHarness h(kv_m, T, H, hkv, D, N + T, 0, cold_sets);
    DevBuf<float> k, v, qfull_pf, q_pf, qfull_d, q_d, norm, out, ref;
    DevBuf<int32_t> sel, n_sel;
    DevBuf<int> zero, pos_mid, pos_dec;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    const int rows = N + T;
    std::vector<float> x((size_t) rows * hkv * D);
    for (auto * buf : {&k, &v}) {
        for (size_t i = 0; i < x.size(); ++i) x[i] = normal(rng) * (i % D % 37 == 0 ? 8.f : 1.f);
        upload(*buf, x);
    }
    x.assign((size_t) nfz * H * 2 * D, 0.f);
    for (float & f : x) f = normal(rng);
    upload(qfull_pf, x);
    x.assign((size_t) T * H * 2 * D, 0.f);
    for (float & f : x) f = normal(rng);
    upload(qfull_d, x);
    upload(norm, std::vector<float>(D, 1.f));
    zero.alloc(1);
    upload(pos_mid, std::vector<int>{nfz});
    upload(pos_dec, std::vector<int>{N});
    q_pf.alloc((size_t) nfz * H * D);
    q_d.alloc((size_t) T * H * D);
    out.alloc(q_d.n);
    ref.alloc(q_d.n);

    // prefill.cpp:381-397 order: norm + rotated K in place, exact chunk-0 mean for the dequant
    // modes, then the prefill store; the H=0 launch rotates K rows [512,N) without Q.
    attn_prep_bnkv(qfull_pf.p, k.p, norm.p, norm.p, q_pf.p, nfz, H, hkv, D, n_rot, sh.rope_base,
                   zero.p, sh.eps, nullptr);
    if (h.lb.needs_dequant_prefill()) {
        bnkv_freeze_from_f32(q_pf.p, k.p, v.p, h.lb, H, hkv, D, kBnkvSinks, nfz, nullptr, 0, 0, 0, n_rot);
        h.lb.mu_frozen = true;
    }
    attn_prep_bnkv(nullptr, k.p + (size_t) nfz * hkv * D, nullptr, norm.p, nullptr, N - nfz, 0, hkv, D,
                   n_rot, sh.rope_base, pos_mid.p, sh.eps, nullptr);
    bnkv_store_kv(k.p, v.p, h.lb, N, hkv, D, nullptr, 0, nullptr);
    if (!h.lb.mu_frozen && N >= nfz) {
        bnkv_freeze_mean_and_repack(h.lb, hkv, D, kBnkvSinks, nfz, N, nullptr);
        h.lb.mu_frozen = true;
    }
    // engine.cpp:1765-1782 decode: attn_prep_bnkv + bnkv_store_kv + bnkv_sparse_decode.
    attn_prep_bnkv(qfull_d.p, k.p + (size_t) N * hkv * D, norm.p, norm.p, q_d.p, T, H, hkv, D, n_rot,
                   sh.rope_base, pos_dec.p, sh.eps, nullptr);
    bnkv_store_kv(k.p + (size_t) N * hkv * D, v.p + (size_t) N * hkv * D, h.lb, T, hkv, D, nullptr, N, nullptr);
    if (dense) {
        upload(n_sel, std::vector<int32_t>(T, 0));  // n_sel=0: the dense row attends all keys
        bnkv_attn_decode(q_d.p, h.lb, qfull_d.p, out.p, T, H, hkv, D, nullptr, N, scale, h.sc,
                         nullptr, nullptr, 0, BnkvBias{nullptr, 0, false, 0, true});
    } else {
        selection(sel, n_sel, N, T, 7, !has_tail);
        bnkv_sparse_decode(q_d.p, h.lb, qfull_d.p, sel.p, n_sel.p, out.p, T, H, hkv, D, sh.ratio,
                           sh.top_blocks, has_tail, nullptr, N, scale, h.sc, nullptr,
                           BnkvBias{nullptr, 0, false, 0, true});
    }
    CUDA_CHECK(cudaGetLastError());
    // The FP32 reference consumes the same normed/rotated q and k (rotated in place above) and sel.
    reference_k<<<T * H, 32>>>(q_d.p, k.p, v.p, qfull_d.p, sel.p, n_sel.p, N, ref.p, H, hkv,
                               sh.ratio, sh.top_blocks, has_tail, !has_tail);
    CUDA_CHECK(cudaGetLastError());
    return case_result(name, mode, out.p, ref.p, out.n, rel_gate, cos_gate);
}

// ---- Task 3: MTP speculate -> rewind -> re-store repro -------------------------------
// Prefix [0,2048) is stored by a staged prefill (mean frozen at 512 like the sparse arms), then a
// speculative T=8 window lands at pos 2048. The commit keeps rows 2048..2051 and re-stores fresh
// C rows over 2052..2055 (cells are overwritten either way; the differential is the LRU cache
// tags / local ring / stamps that store_kv maintains). Decode at pos0=2056 is compared against a
// no-speculation control that stored the committed rows directly in a fresh harness.
// spec=false is the control; spec=true replays the window, optionally calling
// bnkv_cache_invalidate_from(2052) (`-invalidate`, reference-intended) or skipping it
// (`-enginepath`, what the engine does today). Vacuity probe (2026-12-28, not an arm): with
// the tail C rows left entirely unstored, the pair separates by relL2 0.047 at hkv3 / 0.025
// at hkv2, so the rewound positions are genuinely read and relL2=0 below is real self-healing.
std::vector<float> run_rewind_arm(int kv_m, int hkv, bool spec, bool invalidate) {
    constexpr int N = 2048, SW = 8;  // committed 4, replaced tail SW/2 = 4
    constexpr int nfz = kBnkvMeanWarmup;
    const int dec = N + SW;  // decode row pos
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    // k_spec/v_spec hold tokens B over [N,N+SW); k_ctl/v_ctl hold committed B[0..3] + fresh C.
    std::vector<float> k_spec((size_t) (dec + 1) * hkv * D), v_spec(k_spec.size());
    for (auto * b : {&k_spec, &v_spec})
        for (size_t i = 0; i < b->size(); ++i) (*b)[i] = normal(rng) * (i % D % 37 == 0 ? 8.f : 1.f);
    std::vector<float> c_k((size_t) (SW / 2) * hkv * D), c_v(c_k.size());
    for (auto * b : {&c_k, &c_v}) for (float & f : *b) f = normal(rng);
    std::vector<float> k_ctl = k_spec, v_ctl = v_spec;
    const size_t coff = (size_t) (N + SW / 2) * hkv * D;
    std::copy(c_k.begin(), c_k.end(), k_ctl.begin() + coff);
    std::copy(c_v.begin(), c_v.end(), v_ctl.begin() + coff);
    std::vector<float> qpf((size_t) nfz * H * 2 * D), qd((size_t) H * 2 * D);
    for (float & f : qpf) f = normal(rng);
    for (float & f : qd) f = normal(rng);

    BnkvHarness h(kv_m, 1, H, hkv, D, dec + 1);
    DevBuf<float> k, v, qfull_pf, q_pf, qfull_d, q_d, norm, out;
    DevBuf<int32_t> sel, n_sel;
    DevBuf<int> zero, pos_mid, pos_window, pos_tail, pos_dec;
    upload(k, spec ? k_spec : k_ctl);
    upload(v, spec ? v_spec : v_ctl);
    upload(qfull_pf, qpf);
    upload(qfull_d, qd);
    upload(norm, std::vector<float>(D, 1.f));
    zero.alloc(1);
    upload(pos_mid, std::vector<int>{nfz});
    upload(pos_window, std::vector<int>{N});
    upload(pos_tail, std::vector<int>{N + SW / 2});
    upload(pos_dec, std::vector<int>{dec});
    q_pf.alloc((size_t) nfz * H * D);
    q_d.alloc((size_t) H * D);
    out.alloc(q_d.n);

    // Same staged prefill order as bnkv_sparse_case, but the rotation + store stop at 2048; the
    // [2048,2056) window is stored by the speculation path below.
    attn_prep_bnkv(qfull_pf.p, k.p, norm.p, norm.p, q_pf.p, nfz, H, hkv, D, sh.n_rot, sh.rope_base,
                   zero.p, sh.eps, nullptr);
    if (h.lb.needs_dequant_prefill()) {
        bnkv_freeze_from_f32(q_pf.p, k.p, v.p, h.lb, H, hkv, D, kBnkvSinks, nfz, nullptr, 0, 0, 0, sh.n_rot);
        h.lb.mu_frozen = true;
    }
    attn_prep_bnkv(nullptr, k.p + (size_t) nfz * hkv * D, nullptr, norm.p, nullptr, N - nfz, 0, hkv, D,
                   sh.n_rot, sh.rope_base, pos_mid.p, sh.eps, nullptr);
    // Rotate the [N,N+SW) window rows once; the spec arm re-rotates its tail after overwriting
    // with C, so both arms end with identical normed+rotated K content per position.
    attn_prep_bnkv(nullptr, k.p + (size_t) N * hkv * D, nullptr, norm.p, nullptr, SW, 0, hkv, D,
                   sh.n_rot, sh.rope_base, pos_window.p, sh.eps, nullptr);
    bnkv_store_kv(k.p, v.p, h.lb, N, hkv, D, nullptr, 0, nullptr);
    if (!h.lb.mu_frozen && N >= nfz) {
        bnkv_freeze_mean_and_repack(h.lb, hkv, D, kBnkvSinks, nfz, N, nullptr);
        h.lb.mu_frozen = true;
    }
    if (spec) {
        // T=8 verify window at pos N (tokens B), reject the tail, re-store C over N+4..N+7.
        bnkv_store_kv(k.p + (size_t) N * hkv * D, v.p + (size_t) N * hkv * D, h.lb, SW, hkv, D,
                      nullptr, N, nullptr);
        if (invalidate) bnkv_cache_invalidate_from(h.lb, hkv, N + SW / 2, nullptr);
        CUDA_CHECK(cudaMemcpy(k.p + coff, c_k.data(), c_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(v.p + coff, c_v.data(), c_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        attn_prep_bnkv(nullptr, k.p + coff, nullptr, norm.p, nullptr, SW / 2, 0, hkv, D, sh.n_rot,
                       sh.rope_base, pos_tail.p, sh.eps, nullptr);
        bnkv_store_kv(k.p + coff, v.p + coff, h.lb, SW / 2, hkv, D, nullptr, N + SW / 2, nullptr);
    } else {
        // Control: the committed 8 rows (B[0..3] + C) go in one store, no speculation ever seen.
        bnkv_store_kv(k.p + (size_t) N * hkv * D, v.p + (size_t) N * hkv * D, h.lb, SW, hkv, D,
                      nullptr, N, nullptr);
    }
    // Decode row at pos 2056, identical content in both arms (engine.cpp:1765-1782 sequence).
    attn_prep_bnkv(qfull_d.p, k.p + (size_t) dec * hkv * D, norm.p, norm.p, q_d.p, 1, H, hkv, D,
                   sh.n_rot, sh.rope_base, pos_dec.p, sh.eps, nullptr);
    bnkv_store_kv(k.p + (size_t) dec * hkv * D, v.p + (size_t) dec * hkv * D, h.lb, 1, hkv, D,
                  nullptr, dec, nullptr);
    selection(sel, n_sel, dec, 1, 7);
    bnkv_sparse_decode(q_d.p, h.lb, qfull_d.p, sel.p, n_sel.p, out.p, 1, H, hkv, D, sh.ratio,
                       sh.top_blocks, true, nullptr, dec, scale, h.sc, nullptr,
                       BnkvBias{nullptr, 0, false, 0, true});
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> o(out.n);
    CUDA_CHECK(cudaMemcpy(o.data(), out.p, out.n * sizeof(float), cudaMemcpyDeviceToHost));
    return o;
}

bool bnkv_rewind_case(const std::string & name, const char * mode, int kv_m, int hkv, bool invalidate,
                      double rel_gate, double cos_gate) {
    auto ctrl = run_rewind_arm(kv_m, hkv, false, false);
    auto got = run_rewind_arm(kv_m, hkv, true, invalidate);
    return compare_case(name, mode, got, ctrl, rel_gate, cos_gate);
}

// ---- Commit-truncate arms: rejected rows NEVER re-stored ------------------------------
// The engine's commit-truncate situation: prefix [0,2048) stored, a T=8 spec window lands at
// pos 2048 (rows B), the whole window is rejected, NOTHING is re-stored, and the next real
// token decodes at pos0=2048 — stale B rows/cold-LRU tags/local-ring slots for 2048..2055 sit
// beyond the committed end while decode reads keys for positions < 2049. Control: same staged
// sequence, window never stored, decode at the identical pos0=2048. Unlike the rewind arms
// (where the tail is always re-stored), this pins whether anything beyond pos0 is ever read.
// Non-vacuity of the pair: probe-run 2026-12-28 decoded the same pair at pos0=2052 instead,
// where rows 2048..2051 are in range (window stored vs never stored): relL2 0.0420/0.0420/
// 0.0420/0.0421/0.0419 for bnkv/bnkv3/bnko/bnkv6/bnkv5 — those cells ARE read the moment pos0
// claims them, so small relL2 at pos0=2048 means in-range-bounded reads, not dead state.
// Observation: ultra/E8 arms are NOT bit-exact (6.6e-5..1.64e-3, gate-pass): the abandoned
// window's local-ring stores (pos%64 slots) overwrite the exact FP16 ring entries of the
// committed rows 64 earlier (1984..1991), downgrading those reads to the lossier cold path
// (Q8ResC / E8 cells). bnko is bit-exact because its ring and cold cache are both exact FP16.
std::vector<float> run_truncate_arm(int kv_m, int hkv, bool spec, int dec_pos) {
    constexpr int N = 2048, SW = 8;
    constexpr int nfz = kBnkvMeanWarmup;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    // Host rows: [0,N) prefix, B window [N,N+SW), plus a spare raw decode row at index N+SW
    // (it is STORED at dec_pos, wherever that sits, but never at its array index).
    std::vector<float> k((size_t) (N + SW + 1) * hkv * D), v(k.size());
    for (auto * b : {&k, &v})
        for (size_t i = 0; i < b->size(); ++i) (*b)[i] = normal(rng) * (i % D % 37 == 0 ? 8.f : 1.f);
    std::vector<float> qpf((size_t) nfz * H * 2 * D), qd((size_t) H * 2 * D);
    for (float & f : qpf) f = normal(rng);
    for (float & f : qd) f = normal(rng);

    BnkvHarness h(kv_m, 1, H, hkv, D, N + SW);  // cells [0,2056)
    DevBuf<float> dk, dv, qfull_pf, q_pf, qfull_d, q_d, norm, out;
    DevBuf<int32_t> sel, n_sel;
    DevBuf<int> zero, pos_mid, pos_dec;
    upload(dk, k);
    upload(dv, v);
    upload(qfull_pf, qpf);
    upload(qfull_d, qd);
    upload(norm, std::vector<float>(D, 1.f));
    zero.alloc(1);
    upload(pos_mid, std::vector<int>{nfz});
    upload(pos_dec, std::vector<int>{dec_pos});
    q_pf.alloc((size_t) nfz * H * D);
    q_d.alloc((size_t) H * D);
    out.alloc(q_d.n);

    attn_prep_bnkv(qfull_pf.p, dk.p, norm.p, norm.p, q_pf.p, nfz, H, hkv, D, sh.n_rot, sh.rope_base,
                   zero.p, sh.eps, nullptr);
    if (h.lb.needs_dequant_prefill()) {
        bnkv_freeze_from_f32(q_pf.p, dk.p, dv.p, h.lb, H, hkv, D, kBnkvSinks, nfz, nullptr, 0, 0, 0, sh.n_rot);
        h.lb.mu_frozen = true;
    }
    attn_prep_bnkv(nullptr, dk.p + (size_t) nfz * hkv * D, nullptr, norm.p, nullptr, N + SW - nfz, 0,
                   hkv, D, sh.n_rot, sh.rope_base, pos_mid.p, sh.eps, nullptr);
    attn_prep_bnkv(qfull_d.p, dk.p + (size_t) (N + SW) * hkv * D, norm.p, norm.p, q_d.p, 1, H, hkv, D,
                   sh.n_rot, sh.rope_base, pos_dec.p, sh.eps, nullptr);
    bnkv_store_kv(dk.p, dv.p, h.lb, N, hkv, D, nullptr, 0, nullptr);
    if (!h.lb.mu_frozen && N >= nfz) {
        bnkv_freeze_mean_and_repack(h.lb, hkv, D, kBnkvSinks, nfz, N, nullptr);
        h.lb.mu_frozen = true;
    }
    if (spec) {
        // The rejected window: stored at 2048..2055, then abandoned. No invalidate, no re-store.
        bnkv_store_kv(dk.p + (size_t) N * hkv * D, dv.p + (size_t) N * hkv * D, h.lb, SW, hkv, D,
                      nullptr, N, nullptr);
    }
    // The real next token, stored AT dec_pos (overwrites cell 2048/2052), then decode there.
    bnkv_store_kv(dk.p + (size_t) (N + SW) * hkv * D, dv.p + (size_t) (N + SW) * hkv * D, h.lb, 1,
                  hkv, D, nullptr, dec_pos, nullptr);
    selection(sel, n_sel, dec_pos, 1, 7);
    bnkv_sparse_decode(q_d.p, h.lb, qfull_d.p, sel.p, n_sel.p, out.p, 1, H, hkv, D, sh.ratio,
                       sh.top_blocks, true, nullptr, dec_pos, scale, h.sc, nullptr,
                       BnkvBias{nullptr, 0, false, 0, true});
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> o(out.n);
    CUDA_CHECK(cudaMemcpy(o.data(), out.p, out.n * sizeof(float), cudaMemcpyDeviceToHost));
    return o;
}

bool bnkv_truncate_case(const std::string & name, const char * mode, int kv_m, int hkv,
                        double rel_gate, double cos_gate) {
    auto ctrl = run_truncate_arm(kv_m, hkv, false, 2048);
    auto got = run_truncate_arm(kv_m, hkv, true, 2048);
    return compare_case(name, mode, got, ctrl, rel_gate, cos_gate);
}

// Mean arms in after-commit order (Task 4): 504 prefix rows + a spec window at 504..511 that is
// NOT frozen on (its rows are rejectable: the committed position is still 504), rewind to 508
// with C re-stored over 508..511 (committed becomes 512), THEN the engine's warmup freeze fires
// exactly once. This models the fixed engine.cpp gate, which fires on the COMMITTED position
// (pos() minus pending/speculative rows) crossing kBnkvMeanWarmup and never refreezes
// (bnkv_freeze_mean_and_repack is not idempotent: a second call corrupts ultra/E8 state,
// relL2 ~0.6 — probe 2026-12-28). Control: committed rows stored once, same single freeze.
// Buggy-before-Task-4 probe record (the midwindow freeze, mean-<mode>-spec, measured with the
// GQA-12-fixed binary 2026-12-28): mu frozen at 512 while the rejectable B rows were stored;
// spec-vs-control relL2 hkv3 = bnkv6 0.03498 (gate 0.029, RED), bnkv5 0.05684 (gate 0.048,
// RED), bnkv 0.00160, bnkv3 0.00241, bnko 0.00044; hkv2 = bnkv6 0.03832 RED, bnkv5 0.05430
// RED, the others 0.00165 / 0.00253 / 0.00042.
std::vector<float> run_mean_arm(int kv_m, int hkv, bool spec) {
    constexpr int PRE = 504, SW = 8;  // 504 + 8 = 512 = kBnkvMeanWarmup exactly at the freeze
    const int dec = PRE + SW;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> k_spec((size_t) (dec + 1) * hkv * D), v_spec(k_spec.size());
    for (auto * b : {&k_spec, &v_spec})
        for (size_t i = 0; i < b->size(); ++i) (*b)[i] = normal(rng) * (i % D % 37 == 0 ? 8.f : 1.f);
    std::vector<float> c_k((size_t) (SW / 2) * hkv * D), c_v(c_k.size());
    for (auto * b : {&c_k, &c_v}) for (float & f : *b) f = normal(rng);
    std::vector<float> k_ctl = k_spec, v_ctl = v_spec;
    const size_t coff = (size_t) (PRE + SW / 2) * hkv * D;
    std::copy(c_k.begin(), c_k.end(), k_ctl.begin() + coff);
    std::copy(c_v.begin(), c_v.end(), v_ctl.begin() + coff);
    std::vector<float> qd((size_t) H * 2 * D);
    for (float & f : qd) f = normal(rng);

    BnkvHarness h(kv_m, 1, H, hkv, D, dec + 1);
    DevBuf<float> k, v, qfull_d, q_d, norm, out;
    DevBuf<int32_t> sel, n_sel;
    DevBuf<int> zero, pos_tail, pos_dec;
    upload(k, spec ? k_spec : k_ctl);
    upload(v, spec ? v_spec : v_ctl);
    upload(qfull_d, qd);
    upload(norm, std::vector<float>(D, 1.f));
    zero.alloc(1);
    upload(pos_tail, std::vector<int>{PRE + SW / 2});
    upload(pos_dec, std::vector<int>{dec});
    q_d.alloc((size_t) H * D);
    out.alloc(q_d.n);

    // No freeze_from_f32 / staged prefill: rows go in while mu is still 0, and the freeze is the
    // engine's pos==512 warmup freeze (bnkv_freeze_mean_and_repack) placed mid-sequence.
    attn_prep_bnkv(nullptr, k.p, nullptr, norm.p, nullptr, dec, 0, hkv, D, sh.n_rot, sh.rope_base,
                   zero.p, sh.eps, nullptr);
    if (spec) {
        bnkv_store_kv(k.p, v.p, h.lb, PRE, hkv, D, nullptr, 0, nullptr);
        // Speculative window B lands at 504..511. Committed pos is still 504 < 512, so the
        // committed-pos gate does NOT fire the freeze here (the pre-fix pos() gate did).
        bnkv_store_kv(k.p + (size_t) PRE * hkv * D, v.p + (size_t) PRE * hkv * D, h.lb, SW, hkv, D,
                      nullptr, PRE, nullptr);
        // The commit keeps B[0..3] and re-stores C over 508..511: committed becomes 512, and
        // the next fwd_prepare fires the one and only freeze over committed rows.
        CUDA_CHECK(cudaMemcpy(k.p + coff, c_k.data(), c_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(v.p + coff, c_v.data(), c_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        attn_prep_bnkv(nullptr, k.p + coff, nullptr, norm.p, nullptr, SW / 2, 0, hkv, D, sh.n_rot,
                       sh.rope_base, pos_tail.p, sh.eps, nullptr);
        bnkv_store_kv(k.p + coff, v.p + coff, h.lb, SW / 2, hkv, D, nullptr, PRE + SW / 2, nullptr);
        bnkv_freeze_mean_and_repack(h.lb, hkv, D, kBnkvSinks, dec, dec, nullptr);
        h.lb.mu_frozen = true;
    } else {
        bnkv_store_kv(k.p, v.p, h.lb, dec, hkv, D, nullptr, 0, nullptr);
        bnkv_freeze_mean_and_repack(h.lb, hkv, D, kBnkvSinks, dec, dec, nullptr);
        h.lb.mu_frozen = true;
    }
    attn_prep_bnkv(qfull_d.p, k.p + (size_t) dec * hkv * D, norm.p, norm.p, q_d.p, 1, H, hkv, D,
                   sh.n_rot, sh.rope_base, pos_dec.p, sh.eps, nullptr);
    bnkv_store_kv(k.p + (size_t) dec * hkv * D, v.p + (size_t) dec * hkv * D, h.lb, 1, hkv, D,
                  nullptr, dec, nullptr);
    selection(sel, n_sel, dec, 1, 7);
    bnkv_sparse_decode(q_d.p, h.lb, qfull_d.p, sel.p, n_sel.p, out.p, 1, H, hkv, D, sh.ratio,
                       sh.top_blocks, true, nullptr, dec, scale, h.sc, nullptr,
                       BnkvBias{nullptr, 0, false, 0, true});
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> o(out.n);
    CUDA_CHECK(cudaMemcpy(o.data(), out.p, out.n * sizeof(float), cudaMemcpyDeviceToHost));
    return o;
}

bool bnkv_mean_case(const std::string & name, const char * mode, int kv_m, int hkv,
                    double rel_gate, double cos_gate) {
    auto ctrl = run_mean_arm(kv_m, hkv, false);
    auto got = run_mean_arm(kv_m, hkv, true);
    return compare_case(name, mode, got, ctrl, rel_gate, cos_gate);
}

// ---- Task 5: prefill that CROSSES kQsaBnkvStageToks ---------------------------------------
// prefill.cpp:361-370 switches a bnkv prefill's attention to qsa_attention_prefill_staged once
// n_tot > kQsaBnkvStageToks = 32768. That reader is completely different from decode: keys come
// back in tiles of step = kQsaBnkvStageToks/ratio*ratio rows (qsa.cu:1560-1571) — re-dequantized
// from the VRAM planes for the zero-host AND ULTRA modes (needs_dequant_prefill), memcpy'd from
// the pinned FP16 archive for bnko — and each query row's online-softmax state (m, l) is carried
// between tiles in acc_ml while out holds the unnormalized accumulator. sel entries stay GLOBAL
// block indices, so each tile binary-searches the row's sorted list for the blocks it owns
// (qsa.cu:1370-1387) and only the last tile applies the gate and the 1/l normalization.
// The arm replays the engine order exactly (prefill.cpp:381-405): norm+rotate chunk 0 with Q,
// freeze_from_f32 on rows [16,512), norm+rotate the rest with H=0, store the whole chunk, freeze
// the mean if chunk 0 did not already, prefill_pin_salient, then the current-chunk hook at :398
// (lb.pf_k/pf_v/pf_pos0/pf_n) before the QSA rows run. It then attends over all N stored keys and
// compares the LAST Tp rows against the same FP32 reference_k the sparse arms use, on the same
// synthetic sel (128 of the 10240 complete blocks per row plus each row's tail).
// Query rows sit at absolute positions [N-Tp, N): the staged kernel indexes q / qfull / out /
// acc_ml by the ABSOLUTE row t = t0 + ti, so the harness passes pos0 = N - Tp with t0 = 0 and a
// Tp-row q buffer instead of allocating q for all 40960 rows (~1 GB, over the VRAM budget).
// lb.pf_* makes bnkv_dequant_to_f16 (qsa.cu:1565 -> bnkv.cu:3636) copy the CURRENT chunk's exact
// FP32 rows straight into the tile, so a single-chunk prefill attends to exact FP16 K/V in every
// mode: what the crossing adds is the tiling / acc_ml merge / per-tile sel window, and its error
// floor is FP16 rounding of K, V and Q plus __expf, NOT the mode's compression floor. That arm's
// gate is kPfStageGate; the -planes arms are gated in arm_gates below.
bool bnkv_pf_stage_case(const std::string & name, const char * mode, int kv_m, int N, int Tp,
                        double rel_gate, double cos_gate, bool pf_exact = true) {
    constexpr int nfz = kBnkvMeanWarmup;
    const int probe0 = N - Tp;  // absolute position of the first probe row
    BnkvHarness h(kv_m, 1, H, Hkv, D, N);
    DevBuf<float> k, v, qfull_pf, q_pf, qfull_d, q_d, norm, out, ref;
    DevBuf<int32_t> sel, n_sel;
    DevBuf<int> zero, pos_mid, pos_probe;
    DevBuf<half> stage_k, stage_v;
    DevBuf<float> acc_ml;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> x((size_t) N * Hkv * D);
    for (auto * buf : {&k, &v}) {
        for (size_t i = 0; i < x.size(); ++i) x[i] = normal(rng) * (i % D % 37 == 0 ? 8.f : 1.f);
        upload(*buf, x);
    }
    x.assign((size_t) nfz * H * 2 * D, 0.f);
    for (float & f : x) f = normal(rng);
    upload(qfull_pf, x);
    x.assign((size_t) Tp * H * 2 * D, 0.f);
    for (float & f : x) f = normal(rng);
    upload(qfull_d, x);
    upload(norm, std::vector<float>(D, 1.f));
    zero.alloc(1);
    upload(pos_mid, std::vector<int>{nfz});
    upload(pos_probe, std::vector<int>{probe0});
    q_pf.alloc((size_t) nfz * H * D);
    q_d.alloc((size_t) Tp * H * D);
    out.alloc(q_d.n);
    ref.alloc(q_d.n);
    // prefill.cpp:64-66 carves the tile pair at min(max_ctx, kQsaBnkvStageToks) rows, which is all
    // qsa_attention_prefill_staged ever fills at once. 32768 x Hkv x D halves = 32 MiB each.
    stage_k.alloc((size_t) kQsaBnkvStageToks * Hkv * D);
    stage_v.alloc((size_t) kQsaBnkvStageToks * Hkv * D);
    acc_ml.alloc((size_t) Tp * H * 2);
    selection(sel, n_sel, probe0, Tp, 7);

    attn_prep_bnkv(qfull_pf.p, k.p, norm.p, norm.p, q_pf.p, nfz, H, Hkv, D, sh.n_rot, sh.rope_base,
                   zero.p, sh.eps, nullptr);
    if (h.lb.needs_dequant_prefill()) {
        bnkv_freeze_from_f32(q_pf.p, k.p, v.p, h.lb, H, Hkv, D, kBnkvSinks, nfz, nullptr, 0, 0, 0, sh.n_rot);
        h.lb.mu_frozen = true;
    }
    attn_prep_bnkv(nullptr, k.p + (size_t) nfz * Hkv * D, nullptr, norm.p, nullptr, probe0 - nfz, 0,
                   Hkv, D, sh.n_rot, sh.rope_base, pos_mid.p, sh.eps, nullptr);
    attn_prep_bnkv(qfull_d.p, k.p + (size_t) probe0 * Hkv * D, norm.p, norm.p, q_d.p, Tp, H, Hkv, D,
                   sh.n_rot, sh.rope_base, pos_probe.p, sh.eps, nullptr);
    bnkv_store_kv(k.p, v.p, h.lb, N, Hkv, D, nullptr, 0, nullptr);
    if (!h.lb.mu_frozen && N >= nfz) {
        bnkv_freeze_mean_and_repack(h.lb, Hkv, D, kBnkvSinks, nfz, N, nullptr);
        h.lb.mu_frozen = true;
    }
    // prefill.cpp:394-397. The kernel returns before reading q when the mode has no cold sets
    // (zero-host default), when !zero_host(), or when N > 8192 — the engine hits that last case
    // for every prefill bigger than 8192 rows, so the 512-row chunk-0 q pointer is in range here
    // for exactly the reason it is in the engine's one-chunk call.
    bnkv_prefill_pin_salient(q_pf.p, k.p, v.p, h.lb, N, H, Hkv, D, 0, scale, false, h.sc.sal_scratch,
                             nullptr, 0, 0, 0);
    // prefill.cpp:398 sets the current-chunk hook so the tiler serves that chunk's exact FP32 rows.
    // The -planes variant skips it, which is what the engine does for keys of an EARLIER prefill
    // chunk (pf_* only covers the chunk being attended): those tiles then come out of the
    // compressed planes (bnkv/bnkv3: WHT-Q4 + Rotated E8-32 host residual, or a compact Q8ResC
    // cache hit for the sink / local / LRU slots; bnkv6/bnkv5: the E8-DSO cells). bnko never uses
    // the hook (its tile is the pinned exact-FP16 archive), so it gets no -planes arm.
    if (pf_exact && h.lb.needs_dequant_prefill()) {
        h.lb.pf_k = k.p;
        h.lb.pf_v = v.p;
        h.lb.pf_pos0 = 0;
        h.lb.pf_n = N;
        h.lb.pf_ldk = h.lb.pf_ldv = 0;
    }
    // host_k / host_v are the pinned archive for bnko (nullptr for the zero-host modes, where
    // use_zh takes the dequant branch instead); zh_lb is passed unconditionally, as in prefill.cpp.
    // Vacuity probe (2026-12-28, not an arm): passing n_tot = 32768 to this call (one tile, the
    // rows [32768,40960) never staged) while keeping the same query rows and sel moves
    // pf-stage-bnkv6 to relL2 0.50392 / cos 0.8915 and pf-stage-bnkv6-planes to 0.50412 — the
    // second tile's keys are genuinely read and merged, so the 4e-4 above measures the crossing.
    qsa_attention_prefill_staged(q_d.p, h.host_k, h.host_v, stage_k.p, stage_v.p, acc_ml.p, qfull_d.p,
                                 sel.p, n_sel.p, out.p, 0, Tp, sh, probe0, N, scale, nullptr, &h.lb);
    CUDA_CHECK(cudaGetLastError());
    reference_k<<<Tp * H, 32>>>(q_d.p, k.p, v.p, qfull_d.p, sel.p, n_sel.p, probe0, ref.p, H, Hkv,
                                sh.ratio, sh.top_blocks, true, false);
    CUDA_CHECK(cudaGetLastError());
    return case_result(name, mode, out, ref, out.n, rel_gate, cos_gate);
}

// ---- Task 5: bnkv5 (E8_4532) qh plane sizing ----------------------------------------------
// The plan's corruption candidate: engine.cpp:752-753 budgets the bnkv5 qh planes with
// bnkv_mode_kqh_row_bytes = 7*D/32 = 56 B per (pos, kv-head) and bnkv_mode_vqh_row_bytes = 40 B
// (the 324 pseudo-mode of bnkv_e8_mode_qh_bytes), while the plan's review focus read the
// BnkvLayerBuf comment as claiming 7*D/32 for V too — bnkv.h:65-66 today states 7*D/32 for K and
// 5*D/32 for V, so the comment and the helper agree and only a kernel can settle it. A writer
// whose per-row cell or row stride is bigger than that budget corrupts the NEXT row inside the
// plane and pushes the final row's writes past the plane end.
// Byte audit at production geometry (Hkv=2, D=256) with guard pattern bytes past each plane end:
//   * store writer  bnkv_store_kv_k (bnkv.cu:1150/1152) and
//   * repack writer bnkv_repack_e8_k (bnkv.cu:675/677, run by bnkv_freeze_mean_and_repack).
// The E8 packer always writes its whole row cell (the overflow region starts with a 0xff sentinel
// per 128-dim half, bnkv.cuh:419-420 and 704), so after a store of ONE position into a zeroed
// plane the highest non-zero byte IS that writer's footprint: it must be exactly the per-position
// budget (hkv cells), which also pins the row STRIDE the kernel uses to the budgeted one (a
// bigger stride would put the hk=1 cell at 56 while the budget says 40, and rows past the first
// would be clobbered). A footprint BELOW the budget fails the arm too: it means the sentinel
// premise broke and the audit stopped seeing the whole cell. Then every row is stored / re-packed
// and the guard bytes re-read: a stride that overshoots the budget spills the last row's writes
// past the plane end. A guard trip is a production bug: record the offsets, do NOT patch kernels
// in this test.
size_t guard_dirty(const DevBuf<uint8_t> & plane, size_t plane_bytes, uint8_t pattern) {
    std::vector<uint8_t> g(plane.n - plane_bytes);
    CUDA_CHECK(cudaMemcpy(g.data(), plane.p + plane_bytes, g.size(), cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (const uint8_t b : g) bad += (b != pattern);
    return bad;
}

// Highest non-zero byte index (exclusive) within the plane's budgeted bytes.
size_t plane_high_water(const DevBuf<uint8_t> & plane, size_t plane_bytes) {
    std::vector<uint8_t> b(plane_bytes);
    CUDA_CHECK(cudaMemcpy(b.data(), plane.p, plane_bytes, cudaMemcpyDeviceToHost));
    size_t hi = 0;
    for (size_t i = 0; i < plane_bytes; ++i)
        if (b[i]) hi = i + 1;
    return hi;
}

bool bnkv_plane_guard_case(const std::string & name, const char * mode, int kv_m, int hkv, int N) {
    constexpr uint8_t kPat = 0xa5;
    const size_t kqh_row = bnkv_mode_kqh_row_bytes(kv_m, hkv, D);
    const size_t vqh_row = bnkv_mode_vqh_row_bytes(kv_m, hkv, D);
    const size_t kqh_b = (size_t) N * kqh_row, vqh_b = (size_t) N * vqh_row;
    const size_t guard = 256;
    DevBuf<float> k, v, norm;
    DevBuf<int> zero;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> x((size_t) N * hkv * D);
    for (auto * buf : {&k, &v}) {
        for (size_t i = 0; i < x.size(); ++i) x[i] = normal(rng) * (i % D % 37 == 0 ? 8.f : 1.f);
        upload(*buf, x);
    }
    upload(norm, std::vector<float>(D, 1.f));
    zero.alloc(1);
    // Norm + rotate every K row once (the planes see engine-real content, not raw noise).
    attn_prep_bnkv(nullptr, k.p, nullptr, norm.p, nullptr, N, 0, hkv, D, sh.n_rot, sh.rope_base,
                   zero.p, sh.eps, nullptr);

    // (1) store writer: one position for the footprint, then the whole context for the guards.
    size_t kfoot = 0, vfoot = 0, kbad = 0, vbad = 0, rkfoot = 0, rvfoot = 0, rkbad = 0, rvbad = 0;
    {
        BnkvHarness h(kv_m, 1, H, hkv, D, N, guard);
        CUDA_CHECK(cudaMemset(h.k_qh.p + kqh_b, kPat, guard));
        CUDA_CHECK(cudaMemset(h.v_qh.p + vqh_b, kPat, guard));
        bnkv_store_kv(k.p, v.p, h.lb, 1, hkv, D, nullptr, 0, nullptr);
        kfoot = plane_high_water(h.k_qh, kqh_b);
        vfoot = plane_high_water(h.v_qh, vqh_b);
        bnkv_store_kv(k.p + (size_t) hkv * D, v.p + (size_t) hkv * D, h.lb, N - 1, hkv, D, nullptr, 1, nullptr);
        kbad = guard_dirty(h.k_qh, kqh_b, kPat);
        vbad = guard_dirty(h.v_qh, vqh_b, kPat);
    }
    // (2) repack writer, same single-position probe (mu stays 0: freeze_mean_e8_k averages the
    // untouched zero cells of rows [16,512), and the audit is about bytes, not accuracy).
    {
        BnkvHarness h(kv_m, 1, H, hkv, D, N, guard);
        CUDA_CHECK(cudaMemset(h.k_qh.p + kqh_b, kPat, guard));
        CUDA_CHECK(cudaMemset(h.v_qh.p + vqh_b, kPat, guard));
        bnkv_store_kv(k.p, v.p, h.lb, 1, hkv, D, nullptr, 0, nullptr);
        bnkv_freeze_mean_and_repack(h.lb, hkv, D, kBnkvSinks, kBnkvMeanWarmup, 1, nullptr);
        h.lb.mu_frozen = true;
        rkfoot = plane_high_water(h.k_qh, kqh_b);
        rvfoot = plane_high_water(h.v_qh, vqh_b);
    }
    // (3) every row through both writers: the plane end is reached only if the LAST row's cell fits
    // the budget the engine paid for, so this is where a wrong row STRIDE spills into the guard.
    {
        BnkvHarness h(kv_m, 1, H, hkv, D, N, guard);
        CUDA_CHECK(cudaMemset(h.k_qh.p + kqh_b, kPat, guard));
        CUDA_CHECK(cudaMemset(h.v_qh.p + vqh_b, kPat, guard));
        bnkv_store_kv(k.p, v.p, h.lb, N, hkv, D, nullptr, 0, nullptr);
        bnkv_freeze_mean_and_repack(h.lb, hkv, D, kBnkvSinks, kBnkvMeanWarmup, N, nullptr);
        h.lb.mu_frozen = true;
        rkbad = guard_dirty(h.k_qh, kqh_b, kPat);
        rvbad = guard_dirty(h.v_qh, vqh_b, kPat);
    }
    const bool ok = kfoot == kqh_row && vfoot == vqh_row && rkfoot == kqh_row && rvfoot == vqh_row &&
                    !kbad && !vbad && !rkbad && !rvbad;
    // cell = budgeted bytes per (pos, kv-head); *_pos = cell x hkv = the bytes one position owns;
    // foot = highest byte a ONE-position store/repack touched (must equal *_pos, which pins the
    // writer's row stride to the budget); guard = guard bytes past the plane end that a writer
    // overwrote (0 = clean).
    printf("[%s] %s mode=%s kqh_cell=%zu kqh_pos=%zu foot=%zu/%zu vqh_cell=%zu vqh_pos=%zu "
           "foot=%zu/%zu guard_dirty=store k/v %zu/%zu repack k/v %zu/%zu gate=guards-intact\n",
           ok ? "OK" : "FAIL", name.c_str(), mode, kqh_row / hkv, kqh_row, kfoot, rkfoot,
           vqh_row / hkv, vqh_row, vfoot, rvfoot, kbad, vbad, rkbad, rvbad);
    return ok;
}

// (T5-A) The reader's leg of the same sizing question: the writers fit the budget, so does
// bnkv_dequant_to_f16 (the production read path, reached by prefill staging and by nothing else in
// decode) read the SAME cells back? Fill the planes at bnkv5 geometry with the real writers (one
// 2048-row store + the freeze_mean_and_repack pass), leave lb.pf_* null so the dequant really
// decodes E8 cells instead of copying the current chunk's exact FP32 rows (bnkv.cu:3636), then
// reconstruct all 2048 rows into F16 buffers that carry 256 pattern bytes past their own end and
// compare them with the FP32 rows that went in (host-copied AFTER the norm + partial RoPE, since
// attn_prep_bnkv rewrites k in place on the device).
// Three things must hold: (1) the reconstruction lands inside bnkv5's documented cell SNR (K45(4)
// 31.95 dB -> ~0.025, V32(4) 28.98 dB -> ~0.036 relative RMS; the sink rows and the 64-row local
// ring come back exact, so the measured mix sits below that), (2) no non-finite output, and (3) no
// guard byte moves — past the qh plane ends (the reader walking off its planes) or past the
// dequant destination ends (the reader writing more per row than Hkv*D halves).
bool bnkv_plane_readback_case(const std::string & name, const char * mode, int kv_m, int hkv, int N,
                              double rel_gate) {
    constexpr uint8_t kPat = 0xa5;
    const size_t guard = 256, dst_guard = 128;  // dst_guard in halves = 256 bytes
    const size_t kqh_b = (size_t) N * bnkv_mode_kqh_row_bytes(kv_m, hkv, D);
    const size_t vqh_b = (size_t) N * bnkv_mode_vqh_row_bytes(kv_m, hkv, D);
    const size_t rowsz = (size_t) N * hkv * D;
    DevBuf<float> k, v, norm;
    DevBuf<half> dst_k, dst_v;
    DevBuf<int> zero;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> src_k((size_t) N * hkv * D), src_v(src_k.size());
    for (auto * b : {&src_k, &src_v})
        for (size_t i = 0; i < b->size(); ++i) (*b)[i] = normal(rng) * (i % D % 37 == 0 ? 8.f : 1.f);
    upload(k, src_k);
    upload(v, src_v);
    upload(norm, std::vector<float>(D, 1.f));
    zero.alloc(1);
    attn_prep_bnkv(nullptr, k.p, nullptr, norm.p, nullptr, N, 0, hkv, D, sh.n_rot, sh.rope_base,
                   zero.p, sh.eps, nullptr);
    // attn_prep_bnkv rewrote K in place on the device (norm + partial RoPE): the reference rows are
    // what the device holds now, not what was uploaded.
    CUDA_CHECK(cudaMemcpy(src_k.data(), k.p, src_k.size() * sizeof(float), cudaMemcpyDeviceToHost));
    dst_k.alloc(rowsz + dst_guard);  // dst_guard halves past each destination end
    dst_v.alloc(rowsz + dst_guard);
    CUDA_CHECK(cudaMemset(dst_k.p + rowsz, kPat, dst_guard * sizeof(half)));
    CUDA_CHECK(cudaMemset(dst_v.p + rowsz, kPat, dst_guard * sizeof(half)));

    size_t kbad = 0, vbad = 0, kdst_bad = 0, vdst_bad = 0, nonfinite = 0;
    double rel_k = 0., rel_v = 0.;
    std::vector<float> got, want;
    {
        BnkvHarness h(kv_m, 1, H, hkv, D, N, guard);
        CUDA_CHECK(cudaMemset(h.k_qh.p + kqh_b, kPat, guard));
        CUDA_CHECK(cudaMemset(h.v_qh.p + vqh_b, kPat, guard));
        bnkv_store_kv(k.p, v.p, h.lb, N, hkv, D, nullptr, 0, nullptr);
        bnkv_freeze_mean_and_repack(h.lb, hkv, D, kBnkvSinks, kBnkvMeanWarmup, N, nullptr);
        h.lb.mu_frozen = true;
        bnkv_dequant_to_f16(h.lb, hkv, D, 0, N, dst_k.p, dst_v.p, nullptr);
        CUDA_CHECK(cudaGetLastError());
        kbad = guard_dirty(h.k_qh, kqh_b, kPat);
        vbad = guard_dirty(h.v_qh, vqh_b, kPat);
        // DevBuf::alloc zeroed the destination, so its guard region starts at rowsz and was armed
        // with the pattern: anything the reader wrote past its destination (more than Hkv*D halves
        // per row) shows up as a pattern byte changed there.
        auto dst_dirty = [&](const half * dst) {
            std::vector<uint8_t> g(dst_guard * sizeof(half));
            CUDA_CHECK(cudaMemcpy(g.data(), dst + rowsz, g.size(), cudaMemcpyDeviceToHost));
            size_t bad = 0;
            for (const uint8_t b : g) bad += b != kPat;
            return bad;
        };
        kdst_bad = dst_dirty(dst_k.p);
        vdst_bad = dst_dirty(dst_v.p);
        std::vector<half> hk(rowsz), hv(rowsz);
        CUDA_CHECK(cudaMemcpy(hk.data(), dst_k.p, rowsz * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv.data(), dst_v.p, rowsz * sizeof(half), cudaMemcpyDeviceToHost));
        std::vector<float> fk(rowsz), fv(rowsz);
        for (size_t i = 0; i < rowsz; ++i) {
            fk[i] = __half2float(hk[i]);
            fv[i] = __half2float(hv[i]);
            nonfinite += !std::isfinite(fk[i]) || !std::isfinite(fv[i]);
        }
        rel_k = rel_l2(fk, src_k);
        rel_v = rel_l2(fv, src_v);
        got.reserve(2 * rowsz);
        want.reserve(2 * rowsz);
        got.insert(got.end(), fk.begin(), fk.end());
        got.insert(got.end(), fv.begin(), fv.end());
        want.insert(want.end(), src_k.begin(), src_k.end());
        want.insert(want.end(), src_v.begin(), src_v.end());
    }
    printf("probe %s mode=%s qh_guard=k/v %zu/%zu dst_guard=k/v %zu/%zu nonfinite=%zu "
           "relL2_k=%.6g relL2_v=%.6g\n", name.c_str(), mode, kbad, vbad, kdst_bad, vdst_bad,
           nonfinite, rel_k, rel_v);
    fflush(stdout);  // keep the audit line ahead of any later crash's lost buffer
    return compare_case(name, mode, got, want, rel_gate, 0.) && !kbad && !vbad && !kdst_bad &&
           !vdst_bad && !nonfinite;
}

struct SparseArm {
    int kv_m;
    const char * mode;
    int N, T, n_rot, hkv;
    bool tail;
    const char * suffix;
    bool dense = false;      // bnkv_attn_decode (the BNK_NO_QSA dense chain) instead of sparse
    int cold_sets = 0;       // harness cold-LRU sets (0 = mode default)
};
}  // namespace

int main(int argc, char ** argv) {
    if (argc != 1 && (argc != 3 || strcmp(argv[1], "--filter") != 0)) {
        fprintf(stderr, "Usage: %s [--filter substring]\n", argv[0]);
        return 2;
    }
    const char * filter = argc == 3 ? argv[2] : "";
    int ran = 0, failed = 0;
    const struct { const char * mode; double gate; } controls[] = {
        {"f16", 1.e-3}, {"q8", 0.05}, {"fp8", 0.10}, {"nvfp4", 0.20}
    };
    for (const auto & c : controls) {
        for (int T : {1, 5}) {
            const std::string name = "kvq/T=" + std::to_string(T);
            if ((name + " mode=" + c.mode).find(filter) == std::string::npos) continue;
            ++ran;
            if (!kvq_case(name, c.mode, T, c.gate)) ++failed;
        }
    }
    // bnkv-family sparse decode at Flash-Next shapes: GQA 12 (H=24/Hkv=2), n_rot=64, r=4, tail on
    // (the engine's decode call), plus one-dimension bisection arms at n8192-T1: nrot=256 (full
    // rotation), hkv=3 (GQA 8, the TC kernel path — a dispatch bisection, the G=12 production
    // route is scalar GB=4xHS=3), notail (has_tail=false: bnkv_sparse_cell then reads sel entries
    // as raw cells, sl[idx] verbatim — a ratio=1/DSA convention the reference now mirrors, and
    // the arm's selection lists top_blocks raw cells so n_sel*ratio stays inside the sel row).
    // Context sizes: n1024 has only 256 complete blocks <= top_blocks=512, so selection() leaves
    // n_sel=0 and those arms exercise the sparse kernel's ns=0 (dense full-context) path; n8192
    // selects 512 of 2048 blocks and n65536 selects 512 of 16384 — genuinely sparse, and the
    // n65536 bnkv arm also runs outside the mode's cache residency (see arm_gates).
    const struct { int kv_m; const char * mode; double rel; double cos; } bnkv_gates[] = {
        {4, "bnkv", 0.003, 0.999}, {7, "bnkv3", 0.003, 0.999}, {8, "bnko", 0.003, 0.999},
        {5, "bnkv6", kE8GateBnkv6, 0.}, {6, "bnkv5", kE8GateBnkv5, 0.}
    };
    // Per-arm gates where the shape leaves the mode's cache-resident regime or re-keys cells:
    // - sparse-bnkv-n65536-T*/-T*-hkv3: the ULTRA cache is 4096x4=16K compact slots per KV head,
    //   so with 65K stored rows ~78% of the 2049-key selected set is cold: cold keys above
    //   tau=3e-4 are fetch-refined exactly, but keys at or below tau*L stay on the coarse Q4
    //   score — and at T=5 the window-union miss list (measured miss=8002..8023) exceeds
    //   kBnkvMaxRef=4096/kv-head, so most misses are never refined at all. The in-suite
    //   sparse-bnkv-n65536-T1/T5-hkv3 companions (G=8 TC dispatch, same 64K cold regime)
    //   reproduce the floors (T1 0.0190 / T5 0.0779..0.0787, cos 0.99982 / 0.99690..0.99696),
    //   pinning this as the mode's designed cold approximation, independent of the Hkv=2
    //   geometry and of the dispatch path. Gates 1.3x each arm's own measured floor. (An earlier
    //   forced-cold probe pair quoted at 0.0201/0.0207 is RETRACTED: shrinking the LRU cannot
    //   reproduce that floor — sets 64..768 evict the refined rows back out of the cache and the
    //   same arm lands at 0.093..0.128 instead.) The sparse-bnkv-n8192-T1-coldcache pair runs
    //   the fully-refined cold-fetch route (measured miss ~1988 < kBnkvMaxRef) at n8192.
    // - *-nrot256 E8 arms: full-width RoPE changes the quantized cell content above the
    //   n_rot=64 floor; gate 1.3x their own observed values.
    const struct { const char * arm; double rel; double cos; } arm_gates[] = {
        {"sparse-bnkv-n65536-T1", 0.021, 0.999},
        {"sparse-bnkv-n65536-T5", 0.108, 0.996},
        // n65536 TC companions (measured floors -> 1.3x gates: T1 0.01898 -> 0.0247 cos 0.999;
        // T5 0.0779..0.0787 -> 0.1027, cos 0.99690..0.99696 -> 0.9965).
        {"sparse-bnkv-n65536-T1-hkv3", 0.0247, 0.999},
        {"sparse-bnkv-n65536-T5-hkv3", 0.1027, 0.9965},
        {"sparse-bnkv6-n8192-T1-nrot256", 0.0312, 0.},
        {"sparse-bnkv5-n8192-T1-nrot256", 0.0534, 0.},
        // Forced-cold n8192 pairs: sparse pair at 2048 sets (measured miss 1988 < kBnkvMaxRef,
        // fully refined): 1.3x floors G=12 0.00137 / TC G=8 0.00181, cos 0.99999906/0.99999836.
        // Dense pair at 64 sets: dense miss list 5415 > kBnkvMaxRef (truncation regime, atomic
        // miss ordering makes relL2 run-variable: G=12 0.0833..0.0864 / TC G=8 0.0806..0.0808).
        // The dense G=12 arm PINS the collector-coverage rule 2*G_BLK >= G: with the pre-fix
        // dense dispatch GB=4 x HS=3 the SAME arm measured 0.0946..0.0949 / cos 0.99549, so the
        // gate is deliberately NOT 1.3x (0.109 would be blind to the defect): 0.090 + cos 0.996
        // sits above the GB=6 band, below the GB=4 band. hkv3 (G=8 TC, untouched by the fix)
        // stays at 1.3x. dense-n1024 pair: warm cache-resident, 0.00110 / 0.00105, gate 0.003.
        {"sparse-bnkv-n8192-T1-coldcache", 0.0018, 0.999},
        {"sparse-bnkv-n8192-T1-coldcache-hkv3", 0.0024, 0.999},
        {"dense-bnkv-n8192-T1-coldcache", 0.090, 0.996},
        {"dense-bnkv-n8192-T1-coldcache-hkv3", 0.105, 0.996},
        // pf-stage-<mode>-planes: the tile comes out of the compressed planes with NO exact
        // current-chunk hook (the engine's multi-chunk case: keys of an EARLIER chunk), and the
        // staged reader has no refinement pass, so every one of the 512 selected keys is the
        // plane's own dequant. Bit-stable across runs; gates are 1.3x those floors, in the mode's
        // documented SNR order: bnkv 0.0041889 (cos 0.9999912: WHT-Q4 + Rotated E8-32 residual),
        // bnkv3 0.0063168 (0.9999800: the V3 3-bit V cells), bnkv6 0.0210217 (0.9997790, E8-64),
        // bnkv5 0.0355448 (0.9993681, E8-45/32). bnkv/bnkv3 land ABOVE their 0.003 sparse-decode
        // gate for the same reason the n65536 cold arms do: no cache hits (an 8192-slot LRU cannot
        // hold a 40960-row store) and no refinement — the designed approximation, not corruption.
        {"pf-stage-bnkv-planes", 0.0055, 0.999},
        {"pf-stage-bnkv3-planes", 0.0082, 0.999},
        {"pf-stage-bnkv6-planes", 0.0273, 0.},
        {"pf-stage-bnkv5-planes", 0.0462, 0.},
    };
    std::vector<SparseArm> arms;
    for (const auto & g : bnkv_gates) {
        for (int N : {1024, 8192})
            for (int T : {1, 5}) arms.push_back({g.kv_m, g.mode, N, T, sh.n_rot, 2, true, ""});
        if (g.kv_m == 4 || g.kv_m == 5)  // 64K context only for the two modes the plan tracks there
            for (int T : {1, 5}) arms.push_back({g.kv_m, g.mode, 65536, T, sh.n_rot, 2, true, ""});
        // n65536 TC companion (G=8): same 64K cold regime through the other dispatch path, so
        // the sparse-bnkv-n65536 regime gates are anchored by arms, not by retracted probes.
        // VRAM stays inside the test budget (both arms ran with the live server holding 31.7
        // GiB on each GPU).
        if (g.kv_m == 4)
            for (int T : {1, 5}) arms.push_back({g.kv_m, g.mode, 65536, T, sh.n_rot, 3, true, "-hkv3"});
        arms.push_back({g.kv_m, g.mode, 8192, 1, 256, 2, true, "-nrot256"});
        arms.push_back({g.kv_m, g.mode, 8192, 1, sh.n_rot, 3, true, "-hkv3"});
        arms.push_back({g.kv_m, g.mode, 8192, 1, sh.n_rot, 2, false, "-notail"});
        // Forced-cold n8192 pair (bnkv only, cold_sets=2048): the cold capacity (kBnkvCacheBase
        // 80 + 2048 * kBnkvCacheWays 4 = 8272 slots) EXCEEDS the 8193 stored rows, so retention
        // is not the limit. The measured miss (1988 of the 2049 selected keys per KV head) is
        // designed ULTRA behavior: pass 1 exact-caches only base/sink slots (the sparse-scalar
        // pass-1 gates at bnkv.cu:2111/2146 refuse cache hits with cs >= kBnkvCacheBase), so every
        // cold-slot key is re-scored from its coarse Q4 cells plus the cached Q8 residual
        // (bnkv.cu:1737), and the ones above tau get the exact refinement through the fetch path
        // (ref_ek/ref_ev + bnkv_miss_delta_final_k) — hence floors at the warm level (0.001373
        // G=12 vs 0.00181 TC). All misses fit under kBnkvMaxRef, so the pair pins the fully
        // refined cold route (the truncation regime is the dense pair below) G=12 scalar and
        // TC G=8 side by side, and guards the residual pick-up against coarse-only regressions.
        if (g.kv_m == 4) {
            arms.push_back({g.kv_m, g.mode, 8192, 1, sh.n_rot, 2, true, "-coldcache", false, 2048});
            arms.push_back({g.kv_m, g.mode, 8192, 1, sh.n_rot, 3, true, "-coldcache-hkv3", false, 2048});
            // Dense-chain G=12 (bnkv_attn_decode, GB=6 x HS=2): full-context n1024 (n_sel=0),
            // covering the BNK_NO_QSA dense path no sparse arm reaches; hkv3 companion (GB=8).
            arms.push_back({g.kv_m, g.mode, 1024, 1, sh.n_rot, 2, true, "", true});
            arms.push_back({g.kv_m, g.mode, 1024, 1, sh.n_rot, 3, true, "-hkv3", true});
            // Dense + forced-cold n8192 pair (cold_sets=64: 80 + 256 slots << 8193 rows): the
            // dense miss list (measured 5415) exceeds kBnkvMaxRef, so misses are truncated and
            // only COLLECTED ones get refined — and the dense collector bnkv_dense_collect_misses_k
            // covers only 2*G_BLK heads per KV head (has_h1 = warp + G_BLK < G, grid.y = Hkv, no
            // H_SPLIT dimension). This is the route where the dispatch factorization CHANGES THE
            // RESULT: the pre-fix GB=4 x HS=3 dense dispatch measured 0.0946..0.0949 here (heads
            // 8..11 keep coarse cells) vs 0.0833..0.0864 for the fixed GB=6 x HS=2; the warm
            // cache-resident dense arms are blind to it. (At 2048 sets every miss is still
            // refined — the pair runs at the warm floors 0.00137/0.00151 — so the truncation-
            // regime stress uses 64 sets.)
            arms.push_back({g.kv_m, g.mode, 8192, 1, sh.n_rot, 2, true, "-coldcache", true, 64});
            arms.push_back({g.kv_m, g.mode, 8192, 1, sh.n_rot, 3, true, "-coldcache-hkv3", true, 64});
        }
    }
    for (const auto & a : arms) {
        const std::string name = (a.dense ? "dense-" : "sparse-") + std::string(a.mode) + "-n" +
                                 std::to_string(a.N) + "-T" + std::to_string(a.T) + a.suffix;
        if ((name + " mode=" + a.mode).find(filter) == std::string::npos) continue;
        double rel_gate = 0.003, cos_gate = 0.999;
        for (const auto & g : bnkv_gates)
            if (g.kv_m == a.kv_m) { rel_gate = g.rel; cos_gate = g.cos; }
        for (const auto & e : arm_gates)
            if (name == e.arm) { rel_gate = e.rel; cos_gate = e.cos; }
        ++ran;
        if (!bnkv_sparse_case(name, a.mode, a.kv_m, a.N, a.T, a.n_rot, a.hkv, a.tail, rel_gate, cos_gate,
                              a.dense, a.cold_sets))
            ++failed;
    }
    // Task 3/4 rewind + mean arms: Hkv=2 is the production (GQA-12) geometry and Hkv=3 the TC
    // bisection; after the dispatch fix both pass. Rewind staleness beyond the committed end is
    // unobservable at kernel level (bit-exact); the mean arms pin the mu freeze gate
    // (mean-<mode>-aftercommit: the freeze fires once, after committed rows replace the window).
    for (const auto & g : bnkv_gates) {
        for (int hkv : {3, 2}) {
            const std::string sfx = hkv == 3 ? "" : "-hkv2";
            const std::string eng = "rewind-" + std::string(g.mode) + "-enginepath" + sfx;
            const std::string inv = "rewind-" + std::string(g.mode) + "-invalidate" + sfx;
            const std::string mean = "mean-" + std::string(g.mode) + "-aftercommit" + sfx;
            if ((eng + " mode=" + g.mode).find(filter) != std::string::npos) {
                ++ran;
                if (!bnkv_rewind_case(eng, g.mode, g.kv_m, hkv, false, g.rel, g.cos)) ++failed;
            }
            if ((inv + " mode=" + g.mode).find(filter) != std::string::npos) {
                ++ran;
                if (!bnkv_rewind_case(inv, g.mode, g.kv_m, hkv, true, g.rel, g.cos)) ++failed;
            }
            if ((mean + " mode=" + g.mode).find(filter) != std::string::npos) {
                ++ran;
                if (!bnkv_mean_case(mean, g.mode, g.kv_m, hkv, g.rel, g.cos)) ++failed;
            }
            const std::string tr = "truncate-" + std::string(g.mode) + sfx;
            if ((tr + " mode=" + g.mode).find(filter) != std::string::npos) {
                ++ran;
                if (!bnkv_truncate_case(tr, g.mode, g.kv_m, hkv, g.rel, g.cos)) ++failed;
            }
        }
    }
    // Task 5: prefill across the kQsaBnkvStageToks = 32768 boundary (40960 rows: the staged
    // reader's second tile is 8192 rows, so the acc_ml merge and the per-tile sel window both run)
    // plus the bnkv5 qh plane-sizing byte audit. Production geometry Hkv=2; the arms keep the
    // mode's own gate only where the mode's compression is actually in the read path (see the
    // pf-stage gate note above). VRAM: k/v FP32 168 MB + planes + one 32 MiB tile pair each.
    const struct { int kv_m; const char * mode; } pf_stage_modes[] = {
        {4, "bnkv"}, {7, "bnkv3"}, {5, "bnkv6"}, {6, "bnkv5"}, {8, "bnko"}
    };
    for (const auto & m : pf_stage_modes) {
        for (int variant = 0; variant < 2; ++variant) {
            if (variant && m.kv_m == 8) continue;  // bnko's tile is the exact host archive anyway
            const std::string name = std::string("pf-stage-") + m.mode + (variant ? "-planes" : "");
            if ((name + " mode=" + m.mode).find(filter) == std::string::npos) continue;
            double rel_gate = 0.003, cos_gate = 0.999;
            for (const auto & g : bnkv_gates)
                if (g.kv_m == m.kv_m) { rel_gate = g.rel; cos_gate = g.cos; }
            if (!variant) { rel_gate = kPfStageGate; cos_gate = 0.9995; }
            for (const auto & e : arm_gates)
                if (name == e.arm) { rel_gate = e.rel; cos_gate = e.cos; }
            ++ran;
            if (!bnkv_pf_stage_case(name, m.mode, m.kv_m, 40960, 8, rel_gate, cos_gate, !variant))
                ++failed;
        }
    }
    {
        const std::string name = "planes-bnkv5";
        if ((name + " mode=bnkv5").find(filter) != std::string::npos) {
            ++ran;
            if (!bnkv_plane_guard_case(name, "bnkv5", 6, 2, 2048)) ++failed;
        }
        // T5-A addendum: the same planes read back through the production reader.
        const std::string rb = "planes-bnkv5-readback";
        if ((rb + " mode=bnkv5").find(filter) != std::string::npos) {
            ++ran;
            if (!bnkv_plane_readback_case(rb, "bnkv5", 6, 2, 2048, kPlanesReadbackGate)) ++failed;
        }
    }
    if (!ran) fprintf(stderr, "No cases matched '%s'\n", filter);
    return !ran || failed ? 1 : 0;
}
