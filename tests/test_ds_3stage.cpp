// End-to-end 1-stage vs 2-stage vs 3-stage accuracy test for DsEngine (including remote KV + candidate-mask
// mirroring on stage 2, 3-stage pipelined prefill, skip_layer on a non-last stage, CUDA-graph decode, verify+commit,
// multi-slot forward_batch, multi-lane forward_pipe, checkpoint/rollback, and park/restore with NaN poison).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "deepseek/ds_engine.h"

using namespace bnk;

static double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        m = std::max(m, (double) fabsf(a[i] - b[i]));
    }
    return m;
}

static int argmax_vec(const std::vector<float> & v) {
    return (int) (std::max_element(v.begin(), v.end()) - v.begin());
}

struct RunResult {
    std::vector<float> pf_logits;
    std::vector<float> dec1_logits;
    std::vector<float> verify_commit_logits;
    std::vector<float> batch_slot0_logits;
    std::vector<float> batch_slot1_logits;
    std::vector<float> pipe_slot0_logits;
    std::vector<float> pipe_slot1_logits;
    std::vector<float> rollback_logits;
    std::vector<float> park_restore_logits;
    std::vector<float> la_abort_prefill_logits;
};

static RunResult run_config(const std::string & path, const std::vector<int> & gpus, const std::vector<int> & split,
                            int kv_mode, double per_layer_cache_gib) {
    EngineOptions opt;
    opt.gpus = gpus;
    opt.split = split;
    opt.max_ctx = 2048;
    opt.slots = 2;
    opt.prefill_chunk = 32;
    opt.prefill_chunk_max = 32;
    opt.prefill_min = 16;
    opt.cpu_threads = 4;
    opt.vram_reserve_gib = 8.0;
    if (per_layer_cache_gib <= 0.0) {
        opt.expert_cache_gib = 0.0;
    } else {
        std::vector<int> bounds{0};
        for (int b : split) bounds.push_back(b);
        bounds.push_back(8);
        for (size_t k = 0; k + 1 < bounds.size(); ++k)
            opt.stage_cache_gib.push_back(per_layer_cache_gib * (bounds[k + 1] - bounds[k]));
    }
    opt.park_gib = 1.0;
    opt.park_min = 16;
    opt.kv_mode = kv_mode;
    opt.adapt_every = 0;            // deterministic placement across 1/2/3-stage comparison
    opt.verbose = false;

    DsEngine eng;
    eng.load(path, opt);

    // 1. Long prefill (224 tokens > skip_min=32 + skip_keep=16 -> exercises pipelined 3-stage prefill + skip + remote KV mirror!)
    std::vector<int32_t> prompt(224);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) ((i * 37 + 11) % 256);

    RunResult res;
    eng.select(0);
    eng.prefill(prompt);
    res.pf_logits = eng.logits_host(0);

    // 2. Checkpoint at pos=224, then decode T=1 with CUDA graph
    eng.checkpoint();
    int32_t t1 = 42;
    eng.forward(&t1, 1, true);
    res.dec1_logits = eng.logits_host(0);

    // 3. Speculative verify window T=4 + commit(2) + next decode T=1
    int32_t win4[4] = {17, 99, 123, 200};
    eng.forward(win4, 4, false);
    eng.commit(2);
    int32_t t_after = 55;
    eng.forward(&t_after, 1, true);
    res.verify_commit_logits = eng.logits_host(0);

    // 4. Rollback to pos=224 and replay t1 -> must match dec1_logits!
    const int rb = eng.rollback(224);
    if (rb != 224) throw std::runtime_error("rollback returned " + std::to_string(rb));
    eng.forward(&t1, 1, true);
    res.rollback_logits = eng.logits_host(0);

    // 5. Park slot 0 (by switching to a different conversation), then restore slot 0 and continue!
    std::vector<int32_t> other(96);
    for (size_t i = 0; i < other.size(); ++i) other[i] = (int32_t) ((i * 53 + 7) % 256);
    eng.select_conversation(other);
    eng.reset();
    eng.prefill(other);
    // Restore original prompt + t1 (extends history of 225 tokens!)
    std::vector<int32_t> cont = prompt;
    cont.push_back(t1);
    cont.push_back(77);
    eng.select_conversation(cont);
    if (eng.pos() != 225) throw std::runtime_error("park/restore pos mismatch: " + std::to_string(eng.pos()));
    int32_t t77 = 77;
    eng.forward(&t77, 1, true);
    res.park_restore_logits = eng.logits_host(0);

    // 6. Populate slot 1, then run multi-slot forward_batch
    eng.select(1);
    eng.prefill(other);
    int32_t b0[2] = {10, 20}, b1[3] = {30, 40, 50};
    eng.forward_batch({EngineApi::BatchWin{0, b0, 2, true}, EngineApi::BatchWin{1, b1, 3, true}});
    res.batch_slot0_logits = eng.logits_host(eng.row0_of(0) + 1);
    res.batch_slot1_logits = eng.logits_host(eng.row0_of(1) + 2);

    // 7. Multi-lane forward_pipe (if stages >= 2)
    int32_t p0[2] = {61, 62}, p1[2] = {71, 72};
    if (eng.stages() >= 2) {
        eng.forward_pipe({EngineApi::BatchWin{0, p0, 2, true}}, 0, {}, 1);
        eng.forward_pipe({EngineApi::BatchWin{1, p1, 2, true}}, 1, {EngineApi::BatchWin{0, p0, 2, true}}, 0);
        res.pipe_slot0_logits = eng.logits_host(eng.row0_of(0) + 1);
        eng.forward_pipe({}, 0, {EngineApi::BatchWin{1, p1, 2, true}}, 1);
        res.pipe_slot1_logits = eng.logits_host(eng.row0_of(1) + 1);
    } else {
        eng.select(0);
        eng.forward(p0, 2, true);
        res.pipe_slot0_logits = eng.logits_host(1);
        eng.select(1);
        eng.forward(p1, 2, true);
        res.pipe_slot1_logits = eng.logits_host(1);
    }

    // 8. Lookahead confirm -> spec_abort -> prefill continuation (regression test for
    //    "prefill_group: a verify window is pending" when a request ends after spec_confirm)
    eng.select(0);
    const int pos_before_la = eng.pos();
    int32_t la_w[2] = {81, 82};
    std::vector<int32_t> cont32(32);
    for (size_t i = 0; i < cont32.size(); ++i) cont32[i] = (int32_t) ((i * 29 + 5) % 256);
    if (eng.lookahead_ok()) {
        eng.forward_lookahead(EngineApi::BatchWin{0, la_w, 2, false}, 0,
                              [](std::vector<int32_t> & out) { out = {91, 92, 93}; return 3; }, false);
        if (!eng.spec_pending()) throw std::runtime_error("lookahead did not launch speculation");
        eng.spec_confirm();
        eng.spec_abort();
        if (eng.pos() != pos_before_la + 2)
            throw std::runtime_error("spec_abort pos mismatch: " + std::to_string(eng.pos()) +
                                     " expected " + std::to_string(pos_before_la + 2));
    } else {
        eng.forward(la_w, 2, true);
    }
    eng.prefill(cont32);
    res.la_abort_prefill_logits = eng.logits_host(0);

    return res;
}

static bool check_pair(const char * label, const std::vector<float> & ref, const std::vector<float> & got, double tol) {
    const double d = max_diff(ref, got);
    double mabs = 0.0;
    for (float v : ref) mabs = std::max(mabs, (double) fabsf(v));
    const double rel = mabs > 0 ? d / mabs : d;
    const int a = argmax_vec(ref), b = argmax_vec(got);
    const bool ok = rel < tol && a == b;
    printf("  %-26s max_diff=%.3e (rel=%.3e, max=%.2f)  argmax %d vs %d  %s\n", label, d, rel, mabs, a, b, ok ? "OK" : "FAIL");
    return ok;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <deepseek41-mxfp4.gguf>\n", argv[0]);
        return 1;
    }
    const std::string path = argv[1];
    setenv("BNK_DS_SKIP", "1", 0);
    setenv("BNK_DS_SKIP_MIN", "32", 0);
    setenv("BNK_DS_SKIP_KEEP", "16", 0);
    setenv("BNK_PIPE_PROMPT", "1", 0);
    setenv("BNK_DS_PF_CHUNKS", "2", 0);
    setenv("BNK_DS_PARK_POISON", "1", 0);
    setenv("BNK_DS_STAGE_MIB", "0", 0);
    setenv("BNK_EXACT", "1", 0);
    setenv("BNK_DS_ATTN_SPLIT", "0", 0);
    setenv("BNK_DS_INDEX_STABLE", "1", 0);

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    const int d1 = dev_count > 1 ? 1 : 0;

    bool all_ok = true;
    // Part 1: Bit-exact 1-stage vs 2-stage vs 3-stage parity across all 4 KV modes (100% CPU MXFP4 so placement
    // is identical across stages, exercising mxfp4_rows, remote kv=4 + cand=4 mirroring, skip_layer on stage 1,
    // 3-stage pipelined prefill, CUDA-graph decode, verify+commit, rollback, park+restore with NaN poison,
    // forward_batch, and 3-stage forward_pipe).
    for (int kv_mode : {0, 5, 6, 4}) {   // FP16, BNKV6 (E8-64), BNKV5 (E8-45), BNKV4 (host refinement)
        const char * kname = kv_mode == 0 ? "FP16" : kv_mode == 5 ? "BNKV6" : kv_mode == 6 ? "BNKV5" : "BNKV4";
        printf("\n=== Exact Parity (100%%-CPU MXFP4) | KV mode: %s ===\n", kname);
        const RunResult r1 = run_config(path, {0}, {}, kv_mode, 0.0);
        const RunResult r2 = run_config(path, {0, d1}, {4}, kv_mode, 0.0);
        const RunResult r3 = run_config(path, {0, d1, 0}, {2, 6}, kv_mode, 0.0);

        const double tol = 1e-5;
        printf("-- 2-stage (0..3 | 4..7) vs 1-stage:\n");
        all_ok &= check_pair("prefill (skip+pipe)", r1.pf_logits, r2.pf_logits, tol);
        all_ok &= check_pair("decode T=1", r1.dec1_logits, r2.dec1_logits, tol);
        all_ok &= check_pair("verify+commit", r1.verify_commit_logits, r2.verify_commit_logits, tol);
        all_ok &= check_pair("rollback", r1.rollback_logits, r2.rollback_logits, tol);
        all_ok &= check_pair("park+restore (poison)", r1.park_restore_logits, r2.park_restore_logits, tol);
        all_ok &= check_pair("forward_batch slot 0", r1.batch_slot0_logits, r2.batch_slot0_logits, tol);
        all_ok &= check_pair("forward_batch slot 1", r1.batch_slot1_logits, r2.batch_slot1_logits, tol);
        all_ok &= check_pair("forward_pipe slot 0", r1.pipe_slot0_logits, r2.pipe_slot0_logits, tol);
        all_ok &= check_pair("forward_pipe slot 1", r1.pipe_slot1_logits, r2.pipe_slot1_logits, tol);
        all_ok &= check_pair("la spec_abort + prefill", r1.la_abort_prefill_logits, r2.la_abort_prefill_logits, tol);

        printf("-- 3-stage (0..1 | 2..5 | 6..7 remote kv=4 cand=4) vs 1-stage:\n");
        all_ok &= check_pair("prefill (skip+pipe)", r1.pf_logits, r3.pf_logits, tol);
        all_ok &= check_pair("decode T=1", r1.dec1_logits, r3.dec1_logits, tol);
        all_ok &= check_pair("verify+commit", r1.verify_commit_logits, r3.verify_commit_logits, tol);
        all_ok &= check_pair("rollback", r1.rollback_logits, r3.rollback_logits, tol);
        all_ok &= check_pair("park+restore (poison)", r1.park_restore_logits, r3.park_restore_logits, tol);
        all_ok &= check_pair("forward_batch slot 0", r1.batch_slot0_logits, r3.batch_slot0_logits, tol);
        all_ok &= check_pair("forward_batch slot 1", r1.batch_slot1_logits, r3.batch_slot1_logits, tol);
        all_ok &= check_pair("forward_pipe slot 0", r1.pipe_slot0_logits, r3.pipe_slot0_logits, tol);
        all_ok &= check_pair("forward_pipe slot 1", r1.pipe_slot1_logits, r3.pipe_slot1_logits, tol);
        all_ok &= check_pair("la spec_abort + prefill", r1.la_abort_prefill_logits, r3.la_abort_prefill_logits, tol);
    }

    // Part 2: Hybrid GPU-resident + CPU-offloaded MXFP4 3-stage smoke check (FP16 + BNKV6), verifying
    // GPU MXFP4 resident cache + CPU MXFP4 misses + remote KV mirroring agree with 1-stage.
    for (int kv_mode : {0, 5}) {
        const char * kname = kv_mode == 0 ? "FP16" : "BNKV6";
        printf("\n=== Hybrid GPU+CPU MXFP4 (3-stage) | KV mode: %s ===\n", kname);
        const RunResult r1 = run_config(path, {0}, {}, kv_mode, 0.0018);
        const RunResult r3 = run_config(path, {0, d1, 0}, {2, 6}, kv_mode, 0.0018);
        const double tol = 3e-2;
        all_ok &= check_pair("prefill (skip+pipe)", r1.pf_logits, r3.pf_logits, tol);
        all_ok &= check_pair("decode T=1", r1.dec1_logits, r3.dec1_logits, tol);
        all_ok &= check_pair("verify+commit", r1.verify_commit_logits, r3.verify_commit_logits, tol);
        all_ok &= check_pair("rollback", r1.rollback_logits, r3.rollback_logits, tol);
        all_ok &= check_pair("park+restore (poison)", r1.park_restore_logits, r3.park_restore_logits, tol);
        all_ok &= check_pair("forward_batch slot 0", r1.batch_slot0_logits, r3.batch_slot0_logits, tol);
        all_ok &= check_pair("forward_batch slot 1", r1.batch_slot1_logits, r3.batch_slot1_logits, tol);
        all_ok &= check_pair("forward_pipe slot 0", r1.pipe_slot0_logits, r3.pipe_slot0_logits, tol);
        all_ok &= check_pair("forward_pipe slot 1", r1.pipe_slot1_logits, r3.pipe_slot1_logits, tol);
        all_ok &= check_pair("la spec_abort + prefill", r1.la_abort_prefill_logits, r3.la_abort_prefill_logits, tol);
    }
    printf("\n%s\n", all_ok ? "ALL 3-STAGE CHECKS PASSED" : "FAILURES DETECTED");
    return all_ok ? 0 : 1;
}
