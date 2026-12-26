// Batched prompt processing: fp16 tensor-core GEMMs for the dense projections, grouped GEMMs per expert, and the
// non-resident experts of the next layer streaming over PCIe while the current layer runs.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "engine/engine.h"
#include "ggml.h"
#include "kernels/ops.h"

namespace bnk {

static const float * F(const QMat & m) { return (const float *) m.data; }

// Every chunk-sized device buffer of the prompt path, carved from one elastic arena for chunks of N tokens: the
// arena maps only what N needs, so a long prompt can borrow VRAM from the expert cache for bigger chunks.
void Engine::prefill_layout(int N) {
    if (N == pf_max_) return;
    const size_t total = prefill_carve(N, false);
    CUDA_CHECK(cudaMemsetAsync(pf_arena_.ptr(), 0, total, st_));
    pf_.max_items = 2 * (N * model_.cfg.n_expert_used + model_.cfg.n_expert);
    pf_max_ = N;
}

size_t Engine::prefill_arena_bytes(int N) { return prefill_carve(N, true); }

// The arena's layout for chunks of N tokens: its size (dry), or map it and point every buffer into it.
size_t Engine::prefill_carve(int N, bool dry_only) {
    const Config & c = model_.cfg;
    const int E = c.n_embd, HC = c.hc_dim(), C = c.conv_channels(), VI = c.ssm_vheads * c.ssm_state;
    const int F = c.n_ff_exp, k = c.n_expert_used;
    auto & p = pf_;
    size_t off = 0;
    bool dry = true;
    auto carve = [&](auto & buf, size_t n) {
        using T = std::remove_reference_t<decltype(*buf.p)>;
        off = (off + 255) / 256 * 256;
        if (!dry) buf.view((T *) (pf_arena_.as<uint8_t>() + off), n);
        off += n * sizeof(T);
    };
    auto all = [&]() {
        carve(p.x, (size_t) N * E); carve(p.res, (size_t) N * HC); carve(p.xn, (size_t) N * HC);
        carve(p.lo, (size_t) N * c.hc_rank); carve(p.gpre, (size_t) N * HC); carve(p.mixed, (size_t) N * E);
        carve(p.inj, (size_t) N * c.hc); carve(p.out, (size_t) N * E);
        carve(p.conv, (size_t) (N + c.ssm_conv - 1) * C); carve(p.co, (size_t) N * C); carve(p.z, (size_t) N * VI);
        carve(p.g, (size_t) N * c.ssm_vheads); carve(p.b, (size_t) N * c.ssm_vheads); carve(p.o, (size_t) N * VI);
        carve(p.n, (size_t) N * VI);
        carve(p.qfull, (size_t) N * c.n_head * c.head_dim * 2); carve(p.k, (size_t) N * c.n_head_kv * c.head_dim);
        carve(p.v, (size_t) N * c.n_head_kv * c.head_dim); carve(p.q, (size_t) N * c.n_head * c.head_dim);
        carve(p.ao, (size_t) N * c.n_head * c.head_dim);
        carve(p.rlog, (size_t) N * c.n_expert); carve(p.w, (size_t) N * k); carve(p.ids, (size_t) N * k);
        carve(p.perm, (size_t) N * k); carve(p.inv, (size_t) N * k); carve(p.tok, N);
        carve(p.sg, (size_t) N * c.n_ff_shexp); carve(p.su, (size_t) N * c.n_ff_shexp); carve(p.sh, (size_t) N * c.n_ff_shexp);
        carve(p.sgate, N); carve(p.shared, (size_t) N * E); carve(p.moe, (size_t) N * E);
        // the tensor-core expert path reads the chunk's input (fp16, [N][E]) by pair and keeps no fp16 gate/up
        // products; the grouped-GEMM / list paths gather it per pair ([N k][E]) and need their intermediates
        const bool tc = pf_tc_;
        carve(p.xg, tc ? (size_t) N * E : (size_t) N * k * E); carve(p.gu, tc ? 0 : (size_t) N * k * 2 * F);
        carve(p.hh, (size_t) N * k * F);
        carve(p.dd, (size_t) (N * k + 1) * E);   // + a zero row for pairs computed elsewhere
        carve(p.cpu, (size_t) N * E);
        if (qsa_on_) { carve(p.ik, (size_t) N * c.idx_dim); carve(p.iq, (size_t) N * c.idx_heads * c.idx_dim); }
        if (kv_bnkv()) {
            const size_t stoks = std::min<size_t>((size_t) opt_.max_ctx, (size_t) kQsaBnkvStageToks);
            carve(p.bnkv_stage_k, stoks * c.n_head_kv * c.head_dim);
            carve(p.bnkv_stage_v, stoks * c.n_head_kv * c.head_dim);
            carve(p.bnkv_acc_ml, (size_t) N * c.n_head * 2);
        }
        carve(p.xq, tc ? 0 : (size_t) N * E); carve(p.xd, tc ? 0 : (size_t) N * E / 32);
        carve(p.hq, tc ? 0 : (size_t) N * k * F); carve(p.hd, tc ? 0 : (size_t) N * k * F / 32);
        carve(p.gu32, tc ? 0 : (size_t) N * k * 2 * F);
        carve(p.items, (size_t) (2 * (N * k + c.n_expert)) * sizeof(PfItem));
        if (c.ple_layer >= 0 && owns(c.ple_layer)) {
            const int ph = c.ple_heads();
            carve(p.ple_emb, (size_t) N * ph * c.ple_dim); carve(p.ple_key, (size_t) N * HC);
            carve(p.ple_val, (size_t) N * E); carve(p.ple_gated, (size_t) N * HC);
            carve(p.ple_hist, (size_t) ((c.ple_conv - 1) * c.ple_ngram + N) * HC);
        }
    };
    all();
    const size_t total = off;
    if (dry_only) return total;
    if (total > pf_arena_.mapped()) pf_arena_.ensure(total);
    else pf_arena_.shrink_to(total);
    dry = false;
    off = 0;
    all();
    return total;
}

// Host-side and fixed parts of the prompt path, for chunks of up to N tokens.
void Engine::prefill_alloc(int N) {
    const Config & c = model_.cfg;
    const int E = c.n_embd, HC = c.hc_dim(), F = c.n_ff_exp, k = c.n_expert_used;
    auto & p = pf_;
    pf_cap_ = N;
    // block selections for every row of a chunk (the attention runs once over the chunk); scores 64 rows at a time
    if (qsa_on_) { p.scores.alloc((size_t) 64 * max_blocks_); p.sel.alloc((size_t) N * qsh_.top_blocks); p.nsel.alloc(std::max(N, 64)); }
    p.max_items = 2 * (N * k + c.n_expert);
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_items, (size_t) p.max_items * sizeof(PfItem), 0));
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_x, (size_t) N * E * 4, 0));
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_cpu, (size_t) N * E * 4, 0));
    // fp16 copies of a group of experts' gate/up/down (the grouped-GEMM path)
    p.wexp_experts = 32;
    if (!pf_tc_) p.wexp.alloc((size_t) p.wexp_experts * 3 * F * E);
    if (c.ple_layer >= 0 && owns(c.ple_layer)) {
        const size_t ple_b = (size_t) N * c.ple_heads() * model_.ple_table->row_bytes();
        CUDA_CHECK(cudaHostAlloc((void **) &p.ple_rows, ple_b, cudaHostAllocMapped));
        p.ple_rows_dev.alloc(ple_b);
    }
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_ids, (size_t) N * k * 4, 0));
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_perm, (size_t) N * k * 4, 0));
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_inv, (size_t) N * k * 4, 0));
    CUDA_CHECK(cudaHostAlloc((void **) &p.h_w, (size_t) N * k * 4, 0));
    CUDA_CHECK(cudaStreamCreateWithFlags(&p.copy, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&p.xready, cudaEventDisableTiming | cudaEventBlockingSync));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&p.copied[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&p.used[i], cudaEventDisableTiming));
    }
    // GEMM workspace: the largest dense matrix except the head (the head runs as a GEMV), and N x max K inputs
    size_t maxw = 0;
    auto upd = [&](const QMat & m) { if (m.valid()) maxw = std::max(maxw, (size_t) m.rows * m.cols); };
    for (const auto & L : model_.layers) {
        for (const QMat * m : {&L.hc_attn.down, &L.hc_attn.up, &L.wq, &L.wk, &L.wv, &L.wo, &L.wqkv, &L.wgate,
                               &L.ssm_out, &L.ple_key, &L.ple_value, &L.router, &L.sh_gate, &L.sh_up, &L.sh_gu, &L.sh_down})
            upd(*m);
    }
    gemm_.init(st_, maxw, (size_t) N * std::max(HC, c.n_head * c.head_dim * 2));
}

// Sized after the cache: the largest number of non-resident experts in any layer, twice (double buffer).
// Two stages for the next layers' non-resident experts. `full`: room for every non-resident expert of a layer
// (sized for the cache as it is now; a shrinking cache leaves more experts outside, so this may take a few rounds
// to settle), as streaming a whole layer ahead needs; otherwise the small stage kept between prompts, and the
// prompt path's cost model sends the experts that do not fit to the CPU.
void Engine::prefill_staging_ensure(bool full) {
    const size_t small = vmem_round((size_t) opt_.stage_small_mib << 20);
    for (int round = 0; round < 4; ++round) {
        size_t need = 0;
        for (int il = l0_; il < l1_; ++il)
            need = std::max(need, (size_t) cache_.unmapped(il) * store_->blob_bytes(il));
        if (!full) need = std::min(need, small);
        if (need <= pf_.stage_bytes && pf_stage_b_[0].mapped() >= need) break;
        for (int i = 0; i < 2; ++i) pf_stage_b_[i].ensure(need);
        pf_.stage_bytes = std::max(pf_.stage_bytes, need);
    }
}

bool Engine::try_layout(int N) {
    try {
        prefill_layout(N);
        return true;
    } catch (const std::runtime_error & e) {
        if (!strstr(e.what(), "VRAM")) throw;
        return false;
    }
}

void Engine::staging_fit() {
    try {
        prefill_staging_ensure(pf_full_);
    } catch (const std::runtime_error & e) {
        if (!pf_full_ || !strstr(e.what(), "VRAM")) throw;
        pf_full_ = false;   // the experts that do not fit the small stage go to the CPU
        prefill_staging_ensure(false);
        if (opt_.verbose) fprintf(stderr, "bnk: VRAM is short: the prompt read streams fewer experts\n");
    }
}

void Engine::prefill_staging_shrink() {
    const size_t small = vmem_round((size_t) opt_.stage_small_mib << 20);
    if (pf_stage_b_[0].mapped() <= small) return;
    for (int i = 0; i < 2; ++i) pf_stage_b_[i].shrink_to(small);
    pf_.stage_bytes = std::min(pf_.stage_bytes, pf_stage_b_[0].mapped());
}

void Engine::prefill_staging_alloc() {
    const Config & c = model_.cfg;
    size_t worst = 0;
    for (int il = l0_; il < l1_; ++il) worst = std::max(worst, (size_t) c.n_expert * store_->blob_bytes(il));
    for (int i = 0; i < 2; ++i) {
        pf_stage_b_[i].reserve(worst, &budget_, "expert staging", true, vmem_bulk_piece());
        pf_.stage[i] = pf_stage_b_[i].as<uint8_t>();
    }
    pf_.stage_bytes = 0;
    prefill_staging_ensure(false);
    pf_.stage_idx.assign(c.n_layer, std::vector<int>(c.n_expert, -1));
}

// Copies layer il's non-resident experts into stage[il & 1] on the copy stream: every one (prefetch), or the
// listed ones.
void Engine::pf_stage_layer(int il) {
    const Config & c = model_.cfg;
    auto & p = pf_;
    std::vector<int> & idx = p.stage_idx[il];
    std::fill(idx.begin(), idx.end(), -1);
    std::vector<int> list;
    const auto * used = p.prefetch_used.empty() ? nullptr : &p.prefetch_used[il];
    for (int e = 0; e < c.n_expert; ++e)
        if (cache_.slot_of(il, e) < 0 && (!used || used->empty() || (*used)[e])) list.push_back(e);
    // BNK_PF_CPU_SHARE: the CPU pool takes this fraction of the layer's outside experts, the coldest by routing
    // frequency (they get the fewest tokens, which the CPU computes cheaply), while the copy engine streams the rest:
    // the two work in parallel, so the layer's PCIe time shrinks by the share
    // The share is sized per pass (BNK_PF_CPU_US > 0, the default): each outside expert's expected tokens in this pass
    // (its share of the layer's routing frequency x the pass's tokens x k), coldest first, go to the CPU while their
    // expected CPU time stays under the copy time of the experts still streamed. A fixed fraction helped one-chunk
    // follow-ups (+2.5K: ~+10%) and hurt multi-chunk groups: a group copies each expert once for all its tokens while
    // the CPU's cost grows with every token. BNK_PF_CPU_SHARE caps the fraction (adaptive) or sets it (BNK_PF_CPU_US=0).
    static const double share = env_double("BNK_PF_CPU_SHARE", 0.0);
    static const double cpu_us = env_double("BNK_PF_CPU_US", 20.0);
    if (p.cpu_set.size() != (size_t) c.n_layer) p.cpu_set.assign(c.n_layer, {});
    std::vector<char> & cs = p.cpu_set[il];
    cs.assign(c.n_expert, 0);
    // only short passes (BNK_PF_CPU_MAX_CHUNKS, default 2): in a layer-major group the host runs each chunk's CPU part
    // before it queues the next chunk, so the CPU time adds to the group's instead of hiding under the copies:
    // 2-chunk follow-ups (~2.6K) gained 11-18%, 4-chunk cold reads (~8K) lost 8-23%
    static const int max_chunks = env_int("BNK_PF_CPU_MAX_CHUNKS", 2);
    if (share > 0 && !list.empty() && pf_pass_chunks_ <= max_chunks) {
        const int cap = std::min((int) list.size(), (int) (list.size() * share + 0.5));
        std::vector<int> by_heat(list);
        std::sort(by_heat.begin(), by_heat.end(), [&](int a, int b) { return cache_.heat(il, a) < cache_.heat(il, b); });
        int n_cpu = cap;
        if (cpu_us > 0 && pf_pass_tokens_ > 0) {
            double tot = 0;
            for (int e = 0; e < c.n_expert; ++e) tot += std::max(0.f, cache_.heat(il, e));
            const double routed = (double) pf_pass_tokens_ * c.n_expert_used;
            const double copy_ms = store_->blob_bytes(il) / 13.0e6;   // an expert over PCIe 3.0 (13 GB/s), ms
            double cpu_ms = 0;
            n_cpu = 0;
            while (n_cpu < cap) {
                const int e = by_heat[n_cpu];
                const double frac = tot > 0 ? std::max(0.f, cache_.heat(il, e)) / tot : 1.0 / c.n_expert;
                const double add = frac * routed * cpu_us / 1000.0;
                if (cpu_ms + add > ((double) list.size() - n_cpu - 1) * copy_ms) break;
                cpu_ms += add;
                ++n_cpu;
            }
        }
        for (int i = 0; i < n_cpu; ++i) cs[by_heat[i]] = 1;
        std::vector<int> keep;
        for (int e : list)
            if (!cs[e]) keep.push_back(e);
        list.swap(keep);
    }
    pf_stage_list(il, list);
}

void Engine::pf_stage_list(int il, const std::vector<int> & experts, int offset) {
    auto & p = pf_;
    const int b = il & 1;
    CUDA_CHECK(cudaStreamWaitEvent(p.copy, p.used[b], 0));
    const size_t blob = store_->blob_bytes(il);
    std::vector<int> & idx = p.stage_idx[il];
    int n = offset;
    const size_t bytes = (offset + experts.size()) * blob;
    if (bytes > p.stage_bytes)
        throw std::runtime_error("expert staging too small: " + std::to_string(experts.size()) + " experts of layer " +
                                 std::to_string(il) + " need " + std::to_string(bytes >> 20) + " MiB");
    for (int e : experts) {
        idx[e] = n;
        CUDA_CHECK(cudaMemcpyAsync(p.stage[b] + (size_t) n * blob, store_->blob(il, e), blob, cudaMemcpyHostToDevice, p.copy));
        ++n;
    }
    CUDA_CHECK(cudaEventRecord(p.copied[b], p.copy));
}

// pend: the previous block's output still to be combined into res (with p.inj, the inject of the previous hc_pre):
// done inside the norm's pass, before inject overwrites p.inj. The norm and hc_mix also write their outputs' fp16
// copies into the GEMM input buffer (the conversion passes they replace read the fp32 rows again); after this,
// gemm_.xbuf() holds f16(mixed) until a consumer takes it (pf_mixed_h_)
void Engine::pf_hc_pre(const HcWeights & w, int N, bool inject, const float * pend, half * mix_h) {
    const Config & c = model_.cfg;
    const int E = c.n_embd, HC = c.hc_dim();
    auto & p = pf_;
    hc_norm_h(p.res, F(w.norm), p.xn, gemm_.xbuf(), N, c.hc, E, c.rms_eps, st_, pend, pend ? p.inj.p : nullptr);
    gemm_.run_h(w.down, gemm_.xbuf(), HC, N, p.lo, c.hc_rank);
    if (inject) gemm_.run_h(w.inject, gemm_.xbuf(), HC, N, p.inj, c.hc);
    silu_scale(p.lo, (int64_t) N * c.hc_rank, 1.f / c.hc, st_);
    gemm_.run(w.up, p.lo, c.hc_rank, N, p.gpre, HC);
    hc_mix_h(p.xn, p.gpre, p.mixed, mix_h ? mix_h : gemm_.xbuf(), N, c.hc, E, st_);
    pf_mixed_h_ = true;
}

void Engine::pf_ple(int il, int N) {
    const Config & c = model_.cfg;
    const LayerWeights & L = model_.layers[il];
    const int E = c.n_embd, HC = c.hc_dim(), ph = c.ple_heads();
    auto & p = pf_;
    const TensorRef & tab = *model_.ple_table;
    const size_t rb = tab.row_bytes();
    // host: the n-gram rows of the chunk — parallelized across the spinning CPU pool with software prefetching
    // to eliminate single-threaded TLB/DRAM stall on 38 GiB BF16 PLE tables.
    const double t0 = now_ms();
    const int pos0 = pf_pos0_ >= 0 ? pf_pos0_ : pos() - N;
    auto gather_range = [&](int t_beg, int t_end) {
        for (int t = t_beg; t < t_end; ++t) {
            const int ps = pos0 + t;
            int64_t ctx[8];
            ctx[0] = vocab_id(cur_->history[ps]);
            bool cut = false;
            for (int s = 1; s < c.ple_ngram; ++s) {
                const int q = ps - s;
                const int64_t tok = (cut || q < 0) ? -1 : vocab_id(cur_->history[q]);
                cut = cut || tok < 0 || tok == c.ple_eos;
                ctx[s] = cut ? c.ple_eos : tok;
            }
            // Prefetch next token's n-gram rows while copying this token's rows
            if (t + 2 < t_end) {
                const int ps2 = pos0 + t + 2;
                int64_t ctx2[8];
                ctx2[0] = vocab_id(cur_->history[ps2]);
                bool cut2 = false;
                for (int s = 1; s < c.ple_ngram; ++s) {
                    const int q = ps2 - s;
                    const int64_t tok = (cut2 || q < 0) ? -1 : vocab_id(cur_->history[q]);
                    cut2 = cut2 || tok < 0 || tok == c.ple_eos;
                    ctx2[s] = cut2 ? c.ple_eos : tok;
                }
                for (int n = 2; n <= c.ple_ngram; ++n) {
                    uint64_t mixed = (uint64_t) ctx2[0] * c.ple_mult[0];
                    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx2[j] * c.ple_mult[j];
                    for (int g = 0; g < c.ple_heads_per_ngram; ++g) {
                        const int h = (n - 2) * c.ple_heads_per_ngram + g;
                        const uint64_t row = mixed % c.ple_vocab[h] + c.ple_offset[h];
                        __builtin_prefetch(tab.data + row * rb, 0, 0);
                    }
                }
            }
            for (int n = 2; n <= c.ple_ngram; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * c.ple_mult[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * c.ple_mult[j];
                for (int g = 0; g < c.ple_heads_per_ngram; ++g) {
                    const int h = (n - 2) * c.ple_heads_per_ngram + g;
                    const uint64_t row = mixed % c.ple_vocab[h] + c.ple_offset[h];
                    memcpy(p.ple_rows + ((size_t) t * ph + h) * rb, tab.data + row * rb, rb);
                }
            }
        }
    };
    if (N >= 64 && cpu_->threads() > 1) {
        cpu_->parallel([&](int part, int nparts) {
            const int tb = (int) ((int64_t) N * part / nparts);
            const int te = (int) ((int64_t) N * (part + 1) / nparts);
            gather_range(tb, te);
        });
    } else {
        gather_range(0, N);
    }
    {
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        head_->times.ple_ms += now_ms() - t0;
    }
    const size_t ple_bytes = (size_t) N * ph * rb;
    const uint8_t * ple_dev_src = p.ple_rows;
    if (p.ple_rows_dev.p && p.ple_rows_dev.n >= ple_bytes) {
        CUDA_CHECK(cudaMemcpyAsync(p.ple_rows_dev.p, p.ple_rows, ple_bytes, cudaMemcpyHostToDevice, st_));
        ple_dev_src = p.ple_rows_dev.p;
    }
    QMat rows{ple_dev_src, (int) tab.type, (int64_t) N * ph, tab.ne[0], rb};
    rows.scale = model_.ple_scale;
    dequant_rows(rows, 0, (int64_t) N * ph, p.ple_emb, st_);
    const int D = ph * c.ple_dim;
    gemm_.run(L.ple_key, p.ple_emb, D, N, p.ple_key, HC);
    gemm_.run(L.ple_value, p.ple_emb, D, N, p.ple_val, E);
    const int hist = (c.ple_conv - 1) * c.ple_ngram;
    CUDA_CHECK(cudaMemcpyAsync(p.ple_hist.p, cur_->ple_hist.p, (size_t) hist * HC * 4, cudaMemcpyDeviceToDevice, st_));
    ple_gate(p.ple_key, p.res, p.ple_val, F(L.ple_norm_key), F(L.ple_norm_query), F(L.ple_norm_conv), p.ple_gated,
             p.ple_hist.p + (size_t) hist * HC, N, c.hc, E, c.rms_eps, st_);
    ple_conv_add(p.res, p.ple_gated, p.ple_hist, (const half *) L.ple_conv1d.data, N, HC, c.ple_conv, c.ple_ngram, st_);
    CUDA_CHECK(cudaMemcpyAsync(cur_->ple_hist.p, p.ple_hist.p + (size_t) N * HC, (size_t) hist * HC * 4,
                               cudaMemcpyDeviceToDevice, st_));
}

void Engine::pf_gdn(int il, int N) {
    const Config & c = model_.cfg;
    const LayerWeights & L = model_.layers[il];
    const int E = c.n_embd, C = c.conv_channels(), K = c.ssm_conv, S = c.ssm_state, nv = c.ssm_vheads;
    auto & p = pf_;
    CUDA_CHECK(cudaMemcpyAsync(p.conv.p, cur_->conv_buf[si_].p, (size_t) (K - 1) * C * 4, cudaMemcpyDeviceToDevice, st_));
    if (!pf_mixed_h_) f32_to_f16(p.mixed, gemm_.xbuf(), (int64_t) N * E, st_);   // else pf_hc_pre wrote it
    pf_mixed_h_ = false;
    gemm_.run_h(L.wqkv, gemm_.xbuf(), E, N, p.conv.p + (size_t) (K - 1) * C, C);
    gemm_.run_h(L.wgate, gemm_.xbuf(), E, N, p.z, nv * S);
    gemm_.run_h(L.ssm_beta, gemm_.xbuf(), E, N, p.b, nv);
    gemm_.run_h(L.ssm_alpha, gemm_.xbuf(), E, N, p.g, nv);
    gdn_conv_prep(p.conv, F(L.ssm_conv1d), p.co, N, C, K, c.ssm_groups, nv, S, p.g, p.b, F(L.ssm_dt), F(L.ssm_a),
                  c.rms_eps, st_);
    gdn_recurrence(p.co, C, p.g, p.b, cur_->ssm_state[si_], p.o, N, c.ssm_groups, nv, S, N, st_);
    gated_rmsnorm(p.o, p.z, F(L.ssm_norm), p.n, N, nv, S, c.rms_eps, st_);
    gemm_.run(L.ssm_out, p.n, nv * S, N, p.out, E);
    CUDA_CHECK(cudaMemcpyAsync(cur_->conv_buf[si_].p, p.conv.p + (size_t) N * C, (size_t) (K - 1) * C * 4,
                               cudaMemcpyDeviceToDevice, st_));
}

void Engine::pf_attn(int il, int N) {
    const Config & c = model_.cfg;
    const LayerWeights & L = model_.layers[il];
    const int E = c.n_embd, H = c.n_head, Hkv = c.n_head_kv, D = c.head_dim;
    auto & p = pf_;
    const int pos0 = pf_pos0_ >= 0 ? pf_pos0_ : pos() - N;
    const int n_tot = pos0 + N;
    const bool use_mirror = kv_bnkv() && pf_mirror_cap_ >= n_tot && si_ < (int) pf_mirror_k_.size() &&
                            pf_mirror_k_[si_].mapped() >= (size_t) n_tot * Hkv * D * sizeof(half);
    const bool bnkv_single_stage = !use_mirror && kv_bnkv() && n_tot <= kQsaBnkvStageToks;
    const bool bnkv_tiled_stage = !use_mirror && kv_bnkv() && n_tot > kQsaBnkvStageToks;
    const half * kc_pf = use_mirror ? pf_mirror_k_[si_].as<half>()
                         : bnkv_single_stage ? p.bnkv_stage_k.p
                         : (kv_bnkv() ? cur_->bnkv[si_].host_k : cur_->kc[si_].p);
    const half * vc_pf = use_mirror ? pf_mirror_v_[si_].as<half>()
                         : bnkv_single_stage ? p.bnkv_stage_v.p
                         : (kv_bnkv() ? cur_->bnkv[si_].host_v : cur_->vc[si_].p);
    auto attention_prefill_rows = [&](int t0, int t1) {
        CUDA_CHECK(cudaMemsetAsync(p.nsel.p, 0, 64 * 4, st_));
        if (bnkv_tiled_stage)
            qsa_attention_prefill_staged(p.q, cur_->bnkv_host_k[si_], cur_->bnkv_host_v[si_], p.bnkv_stage_k.p,
                                         p.bnkv_stage_v.p, p.bnkv_acc_ml.p, p.qfull, p.sel, p.nsel, p.ao, t0, t1, qsh_,
                                         pos0, n_tot, 1.f / sqrtf((float) D), st_, &cur_->bnkv[si_]);
        else
            qsa_attention_prefill(p.q, kc_pf, vc_pf, p.qfull, p.sel, p.nsel, p.ao, t0, t1, qsh_, pos0,
                                  1.f / sqrtf((float) D), st_);
    };
    if (!pf_mixed_h_) f32_to_f16(p.mixed, gemm_.xbuf(), (int64_t) N * E, st_);   // else pf_hc_pre wrote it
    pf_mixed_h_ = false;
    gemm_.run_h(L.wq, gemm_.xbuf(), E, N, p.qfull, H * D * 2);
    gemm_.run_h(L.wk, gemm_.xbuf(), E, N, p.k, Hkv * D);
    gemm_.run_h(L.wv, gemm_.xbuf(), E, N, p.v, Hkv * D);
    const MRope mr = mrope_of(cur_);
    if (kv_bnkv()) {
        BnkvLayerBuf & lb = cur_->bnkv[si_];
        attn_prep_bnkv(p.qfull, p.k, F(L.q_norm), F(L.k_norm), p.q, N, H, Hkv, D, c.n_rot, c.rope_base, &d_par_->pos0,
                       c.rms_eps, st_, mr);
        if (lb.needs_dequant_prefill() && !lb.mu_frozen && pos0 == 0 && N >= kBnkvMeanWarmup) {
            bnkv_freeze_from_f32(p.q, p.k, p.v, lb, H, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, st_, 0, 0, 0, c.n_rot);
            lb.mu_frozen = true;
        }
        bnkv_store_kv(p.k, p.v, lb, N, Hkv, D, nullptr, pos0, st_);
        if (!lb.mu_frozen && pos0 + N >= kBnkvMeanWarmup) {
            bnkv_freeze_mean_and_repack(lb, Hkv, D, kBnkvSinks, kBnkvMeanWarmup, pos0 + N, st_);
            lb.mu_frozen = true;
        }
        if (lb.zero_host() && lb.mu_frozen && N >= 64) {
            bnkv_prefill_pin_salient(p.q, p.k, p.v, lb, N, H, Hkv, D, pos0, 1.f / sqrtf((float) D), false,
                                     bnkv_sc_.sal_scratch, st_);
        }
        if (lb.needs_dequant_prefill()) { lb.pf_k = p.k; lb.pf_v = p.v; lb.pf_pos0 = pos0; lb.pf_n = N; lb.pf_ldk = 0; lb.pf_ldv = 0; }
        if (use_mirror) {
            const size_t off = (size_t) pos0 * Hkv * D;
            bnkv_copy_f32_to_f16(p.k, p.v, pf_mirror_k_[si_].as<half>() + off, pf_mirror_v_[si_].as<half>() + off,
                                 N, Hkv, D, st_);
        } else if (bnkv_single_stage) {
            if (lb.needs_dequant_prefill()) {
                bnkv_dequant_to_f16(lb, Hkv, D, 0, n_tot, p.bnkv_stage_k.p, p.bnkv_stage_v.p, st_);
            } else {
                const size_t bytes = (size_t) n_tot * Hkv * D * sizeof(half);
                CUDA_CHECK(cudaMemcpyAsync(p.bnkv_stage_k.p, cur_->bnkv_host_k[si_], bytes, cudaMemcpyHostToDevice, st_));
                CUDA_CHECK(cudaMemcpyAsync(p.bnkv_stage_v.p, cur_->bnkv_host_v[si_], bytes, cudaMemcpyHostToDevice, st_));
            }
        }
    } else {
        attn_prep(p.qfull, p.k, p.v, F(L.q_norm), F(L.k_norm), p.q, cur_->kc[si_], cur_->vc[si_], N, H, Hkv, D, c.n_rot,
                  c.rope_base, &d_par_->pos0, c.rms_eps, st_, mr);
    }
    if (cur_->kraw[si_].p) {
        gemm_.run_h(L.idx_k, gemm_.xbuf(), E, N, p.ik, c.idx_dim);
        gemm_.run_h(L.idx_q, gemm_.xbuf(), E, N, p.iq, c.idx_heads * c.idx_dim);
        qsa_store_keys(p.ik, cur_->kraw[si_], N, c.idx_dim, &d_par_->pos0, st_);
        qsa_queries(p.iq, F(L.idx_q_norm), N, qsh_, &d_par_->pos0, st_, mr);
        qsa_pool(cur_->kraw[si_], F(L.idx_k_norm), cur_->pooled[si_], N, qsh_, &d_par_->pos0, st_, mr);
        // Rows up to the dense limit attend to everything; the others select blocks (64 rows at a time bound the
        // score scratch) and then attend in one launch, each block a row (BNK_QSA_PER64: per 64 rows, as before).
        static const bool old = getenv("BNK_QSA_PER64") != nullptr;
        const int ts = std::clamp(qsh_.dense_cells() - pos0, 0, N);   // the first sparse row
        for (int t0 = 0; t0 < ts; t0 += 64) attention_prefill_rows(t0, std::min(ts, t0 + 64));
        // The scores scratch holds 64 rows of the whole context's blocks; a row of this pass needs at most
        // (pos0 + N) / r + 1 of them, so with that as the row stride one launch scores many more rows (64 rows
        // left the GPU at ~2 CTAs an SM at 32K). Same scores, fewer and fuller launches. BNK_QSA_SCORE_ROWS: the
        // most rows a launch (64: as before 2026-12-04)
        static const int max_rows = std::max(64, env_int("BNK_QSA_SCORE_ROWS", 1024)) / 64 * 64;
        const int stride = old ? max_blocks_ : std::min(max_blocks_, (pos0 + N) / qsh_.ratio + 1);
        const int rows = old ? 64 : (int) std::clamp<int64_t>((int64_t) 64 * max_blocks_ / stride / 64 * 64, 64, max_rows);
        for (int t0 = ts; t0 < N; t0 += rows) {
            const int t1 = std::min(N, t0 + rows);
            int32_t * sel = old ? p.sel.p : p.sel.p + (size_t) (t0 - ts) * qsh_.top_blocks;
            int32_t * nsel = old ? p.nsel.p : p.nsel.p + (t0 - ts);
            qsa_select(p.iq.p + (size_t) t0 * c.idx_heads * c.idx_dim, cur_->pooled[si_], p.scores, stride, sel,
                       nsel, t1 - t0, qsh_, &d_par_->pos0, t0, st_);
            if (old) {
                if (bnkv_tiled_stage)
                    qsa_attention_prefill_staged(p.q, cur_->bnkv_host_k[si_], cur_->bnkv_host_v[si_], p.bnkv_stage_k.p,
                                                 p.bnkv_stage_v.p, p.bnkv_acc_ml.p, p.qfull, sel, nsel, p.ao, t0, t1,
                                                 qsh_, pos0, n_tot, 1.f / sqrtf((float) D), st_, &cur_->bnkv[si_]);
                else
                    qsa_attention_prefill(p.q, kc_pf, vc_pf, p.qfull, sel, nsel, p.ao, t0, t1, qsh_, pos0,
                                          1.f / sqrtf((float) D), st_);
            }
            static const char * dsel = getenv("BNK_DUMP_SEL");
            if (dsel && il == env_int("BNK_DUMP_SEL_LAYER", 3)) {
                std::vector<int32_t> h((size_t) (t1 - t0) * qsh_.top_blocks), hn(t1 - t0);
                CUDA_CHECK(cudaStreamSynchronize(st_));
                CUDA_CHECK(cudaMemcpy(h.data(), sel, h.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hn.data(), nsel, hn.size() * 4, cudaMemcpyDeviceToHost));
                FILE * f = fopen(dsel, "ab");
                for (int t = 0; t < t1 - t0; ++t) {
                    const int32_t row = pos0 + t0 + t;
                    fwrite(&row, 4, 1, f);
                    fwrite(&hn[t], 4, 1, f);
                    fwrite(h.data() + (size_t) t * qsh_.top_blocks, 4, qsh_.top_blocks, f);
                }
                fclose(f);
            }
        }
        // query rows a block of the sparse prompt attention: 2 when 2 rows' heads fill a 16-row tensor-core tile
        // (8 heads a KV head, Qwen4-35B-A3B: 16K / 64K reads +5%, bench/qwen4/PLAN.md E5); BNK_QSA_ROWS=1|2|4
        static const int qsa_rows = env_int("BNK_QSA_ROWS", qsh_.H / qsh_.Hkv <= 8 ? 2 : 1);
        if (!old && ts < N) {
            if (bnkv_tiled_stage) {
                qsa_attention_prefill_staged(p.q, cur_->bnkv_host_k[si_], cur_->bnkv_host_v[si_], p.bnkv_stage_k.p,
                                             p.bnkv_stage_v.p, p.bnkv_acc_ml.p, p.qfull, p.sel, p.nsel, p.ao, ts, N,
                                             qsh_, pos0, n_tot, 1.f / sqrtf((float) D), st_, &cur_->bnkv[si_]);
            } else if (!qsa_attention_prefill_multi(qsa_rows, p.q, kc_pf, vc_pf, p.qfull, p.sel, p.nsel, p.ao, ts, N,
                                                    qsh_, pos0, 1.f / sqrtf((float) D), st_)) {
                qsa_attention_prefill(p.q, kc_pf, vc_pf, p.qfull, p.sel, p.nsel, p.ao, ts, N, qsh_, pos0,
                                      1.f / sqrtf((float) D), st_);
            }
        }
    } else {
        if (bnkv_tiled_stage) {
            QsaShape dsh{};
            dsh.H = H; dsh.Hkv = Hkv; dsh.D = D; dsh.ratio = 1; dsh.top_blocks = 0;
            qsa_attention_prefill_staged(p.q, cur_->bnkv_host_k[si_], cur_->bnkv_host_v[si_], p.bnkv_stage_k.p,
                                         p.bnkv_stage_v.p, p.bnkv_acc_ml.p, p.qfull, nullptr, nullptr, p.ao, 0, N, dsh,
                                         pos0, n_tot, 1.f / sqrtf((float) D), st_, &cur_->bnkv[si_]);
        } else {
            attention_prefill(p.q, kc_pf, vc_pf, p.qfull, p.ao, N, H, Hkv, D, pos0, 1.f / sqrtf((float) D), st_);
        }
    }
    if (kv_bnkv()) { cur_->bnkv[si_].pf_k = nullptr; cur_->bnkv[si_].pf_v = nullptr; cur_->bnkv[si_].pf_n = 0; }
    gemm_.run(L.wo, p.ao, H * D, N, p.out, E);
}

void Engine::pf_moe(int il, int N) {
    const Config & c = model_.cfg;
    const LayerWeights & L = model_.layers[il];
    const int E = c.n_embd, k = c.n_expert_used, F = c.n_ff_exp, FF = c.n_ff_shexp;
    auto & p = pf_;
    // routing: when pf_tc_, pf_hc_pre wrote f16(p.mixed) directly into p.xg (saves f32_to_f16 on every layer)
    const half * xh = pf_tc_ ? p.xg.p : gemm_.xbuf();
    if (!pf_mixed_h_) f32_to_f16(p.mixed, (half *) xh, (int64_t) N * E, st_);
    pf_mixed_h_ = false;
    gemm_.run_h(L.router, xh, E, N, p.rlog, c.n_expert);
    route_topk(p.rlog, N, c.n_expert, k, p.ids, p.w, c.expert_weights_scale, st_);
    // the shared expert meanwhile (use stacked sh_gu when available -> 1 cuBLAS GEMM instead of 2)
    if (L.sh_gu.valid() && p.sg.p + (size_t) pf_max_ * FF == p.su.p) {
        gemm_.run_h(L.sh_gu, xh, E, N, p.sg, 2 * FF);
        gemm_.run_h(L.shexp_gate_inp, xh, E, N, p.sgate, 1);
        silu_mul_interleaved(p.sg, p.sh, N, FF, st_);
    } else {
        gemm_.run_h(L.sh_gate, xh, E, N, p.sg, FF);
        gemm_.run_h(L.sh_up, xh, E, N, p.su, FF);
        gemm_.run_h(L.shexp_gate_inp, xh, E, N, p.sgate, 1);
        silu_mul(p.sg, p.su, p.sh, (int64_t) N * FF, st_);
    }
    gemm_.run(L.sh_down, p.sh, FF, N, p.shared, E);
    sigmoid_inplace(p.sgate, N, st_);
    const int P = N * k;
    static const bool trace_experts = env_double("BNK_PREFILL_EXPERT_TRACE", 0) != 0;
    static const bool host_plan = getenv("BNK_PF_HOST_PLAN") != nullptr;
    // Fast device-side TC planner for 100%-resident layers: eliminates the per-layer D2H sync, CPU sort, and H2D upload
    if (pf_tc_ && !host_plan && !trace_experts && cache_.unmapped(il) == 0 && cache_.n_cold_groups(il) == 0 &&
        c.n_expert <= 512) {
        const MoeLayerDesc d = cache_.desc(il);
        const int ne = c.n_expert, max_blocks = P / kTcTile + ne;
        const size_t bytes = (size_t) ne * sizeof(TcItem) + (size_t) max_blocks * sizeof(TcBlock);
        if (bytes <= (size_t) p.max_items * sizeof(PfItem)) {
            TcItem * d_it = (TcItem *) p.items.p;
            TcBlock * d_bl = (TcBlock *) (d_it + ne);
            moe_tc_plan(p.ids, P, k, ne, d, p.perm, p.inv, d_it, d_bl, max_blocks, st_);
            moe_tc_gu(d_it, d_bl, max_blocks, d, p.xg, E, p.perm, p.hh, E, F, st_);
            moe_tc_down(d_it, d_bl, max_blocks, d, p.hh, p.dd, E, F, st_);
            moe_gather_sum(p.dd, p.inv, p.w, N, k, E, p.shared, p.sgate, nullptr, p.moe, st_);
            {
                std::lock_guard<std::mutex> lk(head_->stats_mu_);
                head_->times.routed += P;
                head_->layer_routed[il] += P;
            }
            return;
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(p.h_ids, p.ids.p, (size_t) N * k * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));

    // group the (token, slot) pairs by expert
    std::vector<int> cnt(c.n_expert, 0), off(c.n_expert + 1, 0);
    for (int i = 0; i < P; ++i) cnt[p.h_ids[i]]++;
    for (int e = 0; e < c.n_expert; ++e) off[e + 1] = off[e] + cnt[e];
    {
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        for (int e = 0; e < c.n_expert; ++e) head_->times.routed += cnt[e];
        for (int e = 0; e < c.n_expert; ++e) head_->layer_routed[il] += cnt[e];
    }

    // where each used expert runs: VRAM cache, PCIe stage, or the CPU pool
    const size_t blob = store_->blob_bytes(il);
    std::vector<char> on_cpu(c.n_expert, 0);
    std::vector<int> staged;
    int staging_offset = 0;
    if (!p.prefetch) {
        std::fill(p.stage_idx[il].begin(), p.stage_idx[il].end(), -1);
        std::vector<int> nr;
        for (int e = 0; e < c.n_expert; ++e)
            if (cnt[e] && cache_.slot_of(il, e) < 0) nr.push_back(e);
        std::sort(nr.begin(), nr.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
        // the most-used go over PCIe while that is cheaper than leaving them to the CPU
        // (BNK_PCIE_US_PER_MB / BNK_CPU_US_PER_EXPERT_TOKEN override the constants; measured 2026-10-16 on FP4-Local:
        // a lower CPU cost sends more of a short turn to the CPU and makes it slower, 914 -> 1,035 ms at 10 us)
        static const double pcie_us = env_double("BNK_PCIE_US_PER_MB", opt_.pcie_us_per_mb);
        static const double cpu_us = env_double("BNK_CPU_US_PER_EXPERT_TOKEN", opt_.cpu_us_per_expert_token);
        const double t_pcie = pcie_us * blob / 1e6;
        const double t_tok = cpu_us * blob / (2.2e6);
        double cpu_total = 0;
        for (int e : nr) cpu_total += cnt[e] * t_tok;
        size_t n_pcie = 0;
        double pcie_total = 0;
        while (n_pcie < nr.size() && (n_pcie + 1) * blob <= p.stage_bytes) {   // the whole expert must fit
            const double cpu_after = cpu_total - cnt[nr[n_pcie]] * t_tok;
            if (std::max(pcie_total + t_pcie, cpu_after) >= std::max(pcie_total, cpu_total)) break;
            pcie_total += t_pcie;
            cpu_total = cpu_after;
            ++n_pcie;
        }
        staged.assign(nr.begin(), nr.begin() + n_pcie);
        for (size_t i = n_pcie; i < nr.size(); ++i) on_cpu[nr[i]] = 1;
    } else if (!p.prefetch_used.empty()) {
        auto & used = p.prefetch_used[il];
        used.resize(c.n_expert);
        for (int e = 0; e < c.n_expert; ++e) {
            used[e] = cnt[e] != 0;
            const int idx = p.stage_idx[il][e];
            staging_offset = std::max(staging_offset, idx + 1);
            const bool cpu = !p.cpu_set.empty() && !p.cpu_set[il].empty() && p.cpu_set[il][e];
            if (idx < 0 && used[e] && cache_.slot_of(il, e) < 0 && !cpu) staged.push_back(e);
        }
    }
    // the prefetch's CPU share: used experts left out of the stage go to the pool
    if (p.prefetch && !p.cpu_set.empty() && !p.cpu_set[il].empty())
        for (int e = 0; e < c.n_expert; ++e)
            if (cnt[e] && p.cpu_set[il][e] && cache_.slot_of(il, e) < 0 && p.stage_idx[il][e] < 0) on_cpu[e] = 1;
    std::vector<int> fill(off.begin(), off.end() - 1);
    std::vector<ExpertTask> cpu_tasks;
    for (int i = 0; i < P; ++i) {
        const int e = p.h_ids[i];
        const int pos = fill[e]++;
        p.h_perm[pos] = i / k;
        p.h_inv[i] = on_cpu[e] ? P : pos;       // CPU pairs read the zero row
        if (on_cpu[e]) cpu_tasks.push_back({i / k, i % k, e, 0.f});
    }
    // Make CPU inputs available before expert staging so the pool can work during the copies.
    if (!cpu_tasks.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(p.h_x, p.mixed.p, (size_t) N * E * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(p.h_w, p.w.p, (size_t) P * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaEventRecord(p.xready, st_));
    }
    CUDA_CHECK(cudaMemcpyAsync(p.perm.p, p.h_perm, (size_t) P * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(p.inv.p, p.h_inv, (size_t) P * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemsetAsync(p.dd.p + (size_t) P * E, 0, (size_t) E * 2, st_));
    if (!pf_tc_) gather_rows_f16(p.mixed, E, p.perm, P, p.xg, st_);   // pf_tc_ already wrote p.xg in pf_hc_pre
    if (!p.prefetch || !staged.empty()) pf_stage_list(il, staged, staging_offset);

    if (trace_experts) {
        // Each position is an expert ID. A staged expert was used (+) or copied without any routed pairs (-).
        std::string transfers(c.n_expert, '.');
        for (int e = 0; e < c.n_expert; ++e)
            if (p.stage_idx[il][e] >= 0) transfers[e] = cnt[e] && !on_cpu[e] ? '+' : '-';
        fprintf(stderr, "prefill experts gpu=%d layer=%d pos=%d tokens=%d bytes_per_expert=%zu cpu_pairs=%zu staged=%s\n",
                dev_, il, pf_pos0_ >= 0 ? pf_pos0_ : pos() - N, N, blob, cpu_tasks.size(), transfers.c_str());
    }

    // the experts on the GPU. Resident experts are R-layout cache slots; staged ones match the host store
    // (already R-layout when store_->is_rlay(il) is true, enabling coalesced loads + L1 prefetch in moe_tc_k).
    const MoeLayerDesc d = cache_.desc(il);
    MoeLayerDesc ds = d;   // the stage's view
    if (!store_->is_rlay(il)) {
        const LayerWeights & Lw = model_.layers[il];
        ds.rlay = 0;
        ds.blob = blob;
        ds.gate_bytes = Lw.gate_bytes;
        ds.up_bytes = Lw.up_bytes;
        ds.grow = ggml_row_size((ggml_type) Lw.gate_type, E);
        ds.drow = ggml_row_size((ggml_type) Lw.down_type, F);
    }
    // cold bands (docs/EXPERT-MIX.md): their experts sit in regions of their own, in their own formats
    const int ng = cache_.n_cold_groups(il);
    std::vector<MoeLayerDesc> dcold;
    for (int g = 0; g < ng; ++g) dcold.push_back(cache_.desc_cold(il, g));
    auto cold_of = [&](int e) -> int {   // the cold band holding e, else -1
        const int sl = cache_.slot_of(il, e);
        if (sl < c.n_expert) return -1;
        return (sl - c.n_expert) / c.n_expert;
    };
    auto src_of = [&](int e) {
        const int sl = cache_.slot_of(il, e);
        if (sl >= c.n_expert) {
            const MoeLayerDesc & dc = dcold[(sl - c.n_expert) / c.n_expert];
            return dc.base + (size_t) (sl - dc.slot_lo) * dc.blob;
        }
        return sl >= 0 ? d.base + (size_t) sl * d.blob : p.stage[il & 1] + (size_t) p.stage_idx[il][e] * blob;
    };
    auto desc_of = [&](int e) -> const MoeLayerDesc & {
        const int g = cold_of(e);
        return g >= 0 ? dcold[g] : cache_.slot_of(il, e) >= 0 ? d : ds;
    };
    if (pf_tc_) {
        // Tensor cores: every expert's run of pairs in 64-token tiles, one launch each for gate/up and down;
        // resident (R layout) and staged (ggml) experts in separate launches. Items and blocks go through the
        // pinned item buffer: items of both kinds first, then their blocks.
        const int ne = c.n_expert, max_blocks = P / kTcTile + ne + 1, nk = 2 + ng;
        std::vector<TcItem *> h_it(nk);
        std::vector<TcBlock *> h_bl(nk);
        for (int kind = 0; kind < nk; ++kind) {
            h_it[kind] = (TcItem *) p.h_items + (size_t) kind * ne;
            h_bl[kind] = (TcBlock *) ((TcItem *) p.h_items + (size_t) nk * ne) + (size_t) kind * max_blocks;
        }
        const size_t bytes = (size_t) nk * ne * sizeof(TcItem) + (size_t) nk * max_blocks * sizeof(TcBlock);
        if (bytes > (size_t) p.max_items * sizeof(PfItem)) throw std::runtime_error("prefill: item buffer too small");
        std::vector<int> n_it(nk, 0), n_bl(nk, 0);
        for (int e = 0; e < ne; ++e) {
            if (!cnt[e] || on_cpu[e]) continue;
            const int g = cold_of(e);
            const int kind = g >= 0 ? 2 + g : cache_.slot_of(il, e) >= 0 ? 0 : 1;
            h_it[kind][n_it[kind]] = TcItem{src_of(e), off[e], cnt[e], e};
            for (int t0 = 0; t0 < cnt[e]; t0 += kTcTile) h_bl[kind][n_bl[kind]++] = TcBlock{n_it[kind], t0};
            ++n_it[kind];
        }
        CUDA_CHECK(cudaMemcpyAsync(p.items.p, p.h_items, bytes, cudaMemcpyHostToDevice, st_));
        std::vector<const TcItem *> d_it(nk);
        std::vector<const TcBlock *> d_bl(nk);
        for (int kind = 0; kind < nk; ++kind) {
            d_it[kind] = (const TcItem *) p.items.p + (size_t) kind * ne;
            d_bl[kind] = (const TcBlock *) ((const TcItem *) p.items.p + (size_t) nk * ne) + (size_t) kind * max_blocks;
        }
        auto kind_desc = [&](int kind) -> const MoeLayerDesc & { return kind == 0 ? d : kind == 1 ? ds : dcold[kind - 2]; };
        // Run all VRAM-resident kinds (hot + cold bands) completely before waiting on PCIe staging (kind == 1)
        for (int kind = 0; kind < nk; ++kind) {
            if (kind == 1 || !n_bl[kind]) continue;
            moe_tc_gu(d_it[kind], d_bl[kind], n_bl[kind], kind_desc(kind), p.xg, E, p.perm, p.hh, E, F, st_);
            moe_tc_down(d_it[kind], d_bl[kind], n_bl[kind], kind_desc(kind), p.hh, p.dd, E, F, st_);
        }
        if (n_bl[1]) {
            CUDA_CHECK(cudaStreamWaitEvent(st_, p.copied[il & 1], 0));
            moe_tc_gu(d_it[1], d_bl[1], n_bl[1], kind_desc(1), p.xg, E, p.perm, p.hh, E, F, st_);
            moe_tc_down(d_it[1], d_bl[1], n_bl[1], kind_desc(1), p.hh, p.dd, E, F, st_);
        }
    } else {
    const size_t gu_elems = (size_t) 2 * F * E, dn_elems = (size_t) E * F;
    std::vector<int> group;
    auto flush = [&]() {
        if (group.empty()) return;
        std::vector<const half *> wg, xg, wd, hx;
        std::vector<half *> yg, yd;
        std::vector<int> n;
        for (size_t i = 0; i < group.size(); ++i) {
            const int e = group[i];
            half * wgu = p.wexp.p + i * (gu_elems + dn_elems);
            half * wdn = wgu + gu_elems;
            const MoeLayerDesc & dv = desc_of(e);
            const uint8_t * src = src_of(e);
            QMat mg{src, dv.gate_type, 2 * F, E, dv.grow};
            QMat md{src + dv.gate_bytes + dv.up_bytes, dv.down_type, E, F, dv.drow};
            if (dv.rlay) {
                mg.layout = md.layout = 1;
                for (int q = 0; q < 5; ++q) { mg.r_off[q] = dv.go[q]; md.r_off[q] = dv.dof[q]; }
            }
            dequant_rows_f16(mg, 0, 2 * F, wgu, st_);
            dequant_rows_f16(md, 0, E, wdn, st_);
            wg.push_back(wgu);
            wd.push_back(wdn);
            xg.push_back(p.xg.p + (size_t) off[e] * E);
            yg.push_back(p.gu.p + (size_t) off[e] * 2 * F);
            hx.push_back(p.hh.p + (size_t) off[e] * F);
            yd.push_back(p.dd.p + (size_t) off[e] * E);
            n.push_back(cnt[e]);
        }
        gemm_.grouped_h(wg, xg, yg, n, 2 * F, E);
        for (size_t i = 0; i < group.size(); ++i)
            swiglu_f16(yg[i], (half *) hx[i], n[i], F, st_);
        gemm_.grouped_h(wd, hx, yd, n, E, F);
        group.clear();
    };
    for (int pass = 0; pass < 2; ++pass) {   // 0: resident, 1: staged (after their copy)
        if (pass == 1) CUDA_CHECK(cudaStreamWaitEvent(st_, p.copied[il & 1], 0));
        for (int e = 0; e < c.n_expert; ++e) {
            if (!cnt[e] || on_cpu[e] || cnt[e] < opt_.gemm_min_tokens) continue;
            if ((cache_.slot_of(il, e) >= 0) != (pass == 0)) continue;
            group.push_back(e);
            if ((int) group.size() == p.wexp_experts) flush();
        }
        flush();
    }
    // experts with few tokens: dp4a straight on their quantized weights, in items of <= 8 tokens; resident
    // (R slots) and staged (ggml) items go in two launches
    const int nk = 2 + ng;
    std::vector<int> n_items(nk, 0);
    const int half_cap = p.max_items / nk;
    for (int e = 0; e < c.n_expert; ++e) {
        if (!cnt[e] || on_cpu[e] || cnt[e] >= opt_.gemm_min_tokens) continue;
        const int g = cold_of(e);
        const int kind = g >= 0 ? 2 + g : cache_.slot_of(il, e) >= 0 ? 0 : 1;
        if (n_items[kind] >= half_cap) throw std::runtime_error("prefill: item buffer too small");
        for (int j0 = 0; j0 < cnt[e]; j0 += kMaxWindow) {
            PfItem & it = p.h_items[kind * half_cap + n_items[kind]++];
            it.blob = src_of(e);
            it.expert = e;
            it.n = std::min(kMaxWindow, cnt[e] - j0);
            for (int j = 0; j < it.n; ++j) {
                it.pair[j] = off[e] + j0 + j;
                it.tok[j] = p.h_perm[off[e] + j0 + j];
            }
        }
    }
    bool any = false;
    for (int kind = 0; kind < nk; ++kind) any |= n_items[kind] > 0;
    if (any) {
        ActQ8 xq;
        xq.q = p.xq; xq.d = p.xd;
        quantize_act(p.mixed, E, N, E, xq, st_);
        CUDA_CHECK(cudaMemcpyAsync(p.items.p, p.h_items, (size_t) p.max_items * sizeof(PfItem), cudaMemcpyHostToDevice, st_));
        const PfItem * dev = (const PfItem *) p.items.p;
        for (int kind = 0; kind < nk; ++kind)
            if (n_items[kind])
                moe_list(dev + (size_t) kind * half_cap, n_items[kind], kind == 0 ? d : kind == 1 ? ds : dcold[kind - 2], xq, E, F,
                         p.gu32, p.hq, p.hd, p.dd, st_);
    }
    }   // !pf_tc_
    CUDA_CHECK(cudaEventRecord(p.used[il & 1], st_));
    // the CPU part runs here while the GPU works through the queue
    const float * extra = nullptr;
    if (!cpu_tasks.empty()) {
        CUDA_CHECK(cudaEventSynchronize(p.xready));   // h_x / h_w are here; the expert GEMMs keep running
        for (auto & t : cpu_tasks) t.w = p.h_w[t.t * k + t.slot];
        const double tc = now_ms();
        cpu_->run(il, N, p.h_x, cpu_tasks, p.h_cpu);
        std::lock_guard<std::mutex> lk(head_->stats_mu_);
        head_->times.cpu_experts_ms += now_ms() - tc;
        head_->times.misses += (int64_t) cpu_tasks.size();
        head_->layer_misses[il] += (int64_t) cpu_tasks.size();
        CUDA_CHECK(cudaMemcpyAsync(p.cpu.p, p.h_cpu, (size_t) N * E * 4, cudaMemcpyHostToDevice, st_));
        extra = p.cpu.p;
    }
    // per token: shared * gate + the CPU part + its GPU experts (in routing order)
    moe_gather_sum(p.dd, p.inv, p.w, N, k, E, p.shared, p.sgate, extra, p.moe, st_);
}

void Engine::prefill_chunk(const int32_t * tokens, int N, bool need_head) {
    const double t0 = now_ms();
    for (Engine * s = this; s; s = s->next_.get()) s->prefill_chunk_here(tokens, N, 0, need_head);
    pstats.ms += now_ms() - t0;
    pstats.tokens += N;
    pstats.chunks++;
}

// This stage's part of a prompt chunk: embeddings (first stage) or the previous stage's residual rows, its layers,
// then the head on the last token (last stage) or the rows out to the next stage.
void Engine::prefill_chunk_here(const int32_t * tokens, int N, int buf, bool need_head, bool sync) {
    DeviceScope ds(dev_);
    const double t0 = now_ms();
    join_commit_here();
    // the chunk's images are encoded first: the encoder's scratch comes out of the expert cache, which leaves
    // more experts outside VRAM than a staging sized before it holds
    if (first() && std::any_of(tokens, tokens + N, is_image_id)) {
        if (!head_->images_) throw std::runtime_error("the prompt has images but no vision encoder is loaded (--mmproj)");
        head_->images_->encode_all(tokens, N);
    }
    // the expert cache may have changed since the read began (other conversations decode between its chunks:
    // their cache adaptation and growing KV leave more experts outside VRAM), so the staging is checked again
    staging_fit();
    if (N < 1 || N > pf_max_) throw std::runtime_error("prefill_chunk: bad size");
    if (cur_->pending_T) throw std::runtime_error("prefill_chunk: a verify window is pending");
    if (pos() + N > opt_.max_ctx) throw std::runtime_error("context full");
    const Config & c = model_.cfg;
    const int E = c.n_embd, HC = c.hc_dim();
    auto & p = pf_;
    const int pos0 = pos();
    cur_->history.insert(cur_->history.end(), tokens, tokens + N);
    *h_par_ = WinParams{pos0, N, ++seq_, 0};
    CUDA_CHECK(cudaMemcpyAsync(d_par_, h_par_, sizeof(WinParams), cudaMemcpyHostToDevice, st_));
    if (first()) {
        const bool img = std::any_of(tokens, tokens + N, is_image_id);
        std::vector<int32_t> mapped;
        if (img) {
            mapped.assign(tokens, tokens + N);
            for (auto & t : mapped) t = vocab_id(t);
        }
        CUDA_CHECK(cudaMemcpyAsync(p.tok.p, img ? mapped.data() : tokens, (size_t) N * 4, cudaMemcpyHostToDevice, st_));
        dequant_gather(model_.tok_embd, p.tok, N, p.x, st_);
        if (img) inject_images(pos0, N);
        hc_init(p.x, p.res, N, c.hc, E, st_);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(p.res.p, pf_xfer_in_[buf], (size_t) N * HC * 4, cudaMemcpyHostToDevice, st_));
    }
    p.prefetch = pf_full_ && N >= opt_.prefetch_min;   // a whole layer ahead needs the full stage
    pf_pass_tokens_ = N;
    pf_pass_chunks_ = 1;
    if (p.prefetch) pf_stage_layer(l0_);
    const float ablit_a = cur_->ablit_alpha;
    if (ablit_a != 0.f && !ablit_info_.loaded) throw std::runtime_error("abliteration vector is not loaded");
    const float * pend = nullptr;   // the last block's output, not yet combined into res
    for (size_t k = 0; k < steps_.size(); ++k) {
        const int il = steps_[k].first;
        si_ = steps_[k].second;
        const LayerWeights & L = model_.layers[il];
        // the next step's experts (a repeated pass's layer was staged for its first pass already, or is next)
        if (p.prefetch && k + 1 < steps_.size() && steps_[k + 1].first != il) pf_stage_layer(steps_[k + 1].first);
        if (il == c.ple_layer && si_ == il) {   // the PLE reads and adds to res: the pending combine first
            if (pend) hc_combine(p.res, pend, p.inj, N, c.hc, E, st_);
            pend = nullptr;
            pf_ple(il, N);
        }
        pf_hc_pre(L.hc_attn, N, true, pend);
        if (L.attn) pf_attn(il, N); else pf_gdn(il, N);
        if (ablit_a != 0.f && ablit_has_layer(il))
            project_out_rows(p.out, ablit_vec_for(il), N, E, ablit_a, st_);
        pf_hc_pre(L.hc_ffn, N, true, p.out, pf_tc_ ? p.xg.p : nullptr);
        pf_moe(il, N);
        if (ablit_a != 0.f && ablit_has_layer(il))
            project_out_rows(p.moe, ablit_vec_for(il), N, E, ablit_a, st_);
        pend = p.moe;   // combined in the next layer's first norm
    }
    si_ = 0;
    if (pend) hc_combine(p.res, pend, p.inj, N, c.hc, E, st_);
    if (last_) {   // the head on the last token, through the decode buffers (row 0), only on the final chunk
        if (need_head) {
            CUDA_CHECK(cudaMemcpyAsync(res_.p, p.res.p + (size_t) (N - 1) * HC, (size_t) HC * 4, cudaMemcpyDeviceToDevice, st_));
            head(1);
        }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(pf_xfer_out_[buf], p.res.p, (size_t) N * HC * 4, cudaMemcpyDeviceToHost, st_));
    }
    if (sync) CUDA_CHECK(cudaStreamSynchronize(st_));
    last_T = 1;
    pf_ms_ += now_ms() - t0;
    pf_tokens_ += N;
}

// This stage's part of a group of chunks (sizes[c] tokens each, in order), layer-major: each layer's non-resident
// experts are staged once (the whole layer, one layer ahead) and every chunk of the group runs through the layer
// before the next one. Per chunk: its own residual rows (pf_group_), its parameters (d_gpar_[c]) and first
// position (pf_pos0_); the KV cache, the recurrent states and the n-gram history advance chunk by chunk within a
// layer, exactly as the chunk-major order leaves them. No images (group_wanted checks).
void Engine::prefill_group_here(const int32_t * tokens, const std::vector<int> & sizes, int buf) {
    DeviceScope ds(dev_);
    const double t0 = now_ms();
    join_commit_here();
    const Config & c = model_.cfg;
    const int E = c.n_embd, HC = c.hc_dim(), G = (int) sizes.size();
    auto & p = pf_;
    if (G < 1 || G > kMaxGroupChunks) throw std::runtime_error("prefill_group: bad group");
    if (cur_->pending_T) throw std::runtime_error("prefill_group: a verify window is pending");
    std::vector<int> off(G + 1, 0);
    for (int i = 0; i < G; ++i) {
        if (sizes[i] < 1 || sizes[i] > pf_max_) throw std::runtime_error("prefill_group: bad chunk size");
        off[i + 1] = off[i] + sizes[i];
    }
    const int total = off[G];
    if (total > pf_group_tokens_) throw std::runtime_error("prefill_group: group too large");
    if (pos() + total > opt_.max_ctx) throw std::runtime_error("context full");
    // the rows first (they may take VRAM from the expert cache), then the staging sized for the cache as it is
    pf_group_.ensure((size_t) total * HC * 4);
    staging_fit();
    pf_pass_tokens_ = total;   // every expert staged once for the group's tokens (the CPU share's sizing)
    pf_pass_chunks_ = G;
    if (!pf_full_) throw std::runtime_error("prefill_group: needs whole-layer staging");
    float * gres = pf_group_.as<float>();
    const int base = pos();
    cur_->history.insert(cur_->history.end(), tokens, tokens + total);
    for (int i = 0; i < G; ++i) h_gpar_[i] = WinParams{base + off[i], sizes[i], ++seq_, 0};
    CUDA_CHECK(cudaMemcpyAsync(d_gpar_, h_gpar_, (size_t) G * sizeof(WinParams), cudaMemcpyHostToDevice, st_));
    float * const res0 = p.res.p;
    WinParams * const par0 = d_par_;
    auto use = [&](int i) {   // chunk i current: its rows, parameters and position
        p.res.p = gres + (size_t) off[i] * HC;
        d_par_ = d_gpar_ + i;
        pf_pos0_ = base + off[i];
    };
    try {
        if (first()) {
            for (int i = 0; i < G; ++i) {
                use(i);
                CUDA_CHECK(cudaMemcpyAsync(p.tok.p, tokens + off[i], (size_t) sizes[i] * 4, cudaMemcpyHostToDevice, st_));
                dequant_gather(model_.tok_embd, p.tok, sizes[i], p.x, st_);
                hc_init(p.x, p.res, sizes[i], c.hc, E, st_);
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(gres, pf_gxfer_in_[buf], (size_t) total * HC * 4, cudaMemcpyHostToDevice, st_));
        }
        const float ablit_a = cur_->ablit_alpha;
        if (ablit_a != 0.f && !ablit_info_.loaded) throw std::runtime_error("abliteration vector is not loaded");
        p.prefetch = true;
        pf_stage_layer(l0_);
        for (size_t k = 0; k < steps_.size(); ++k) {
            const int il = steps_[k].first;
            si_ = steps_[k].second;
            const LayerWeights & L = model_.layers[il];
            if (k + 1 < steps_.size() && steps_[k + 1].first != il) pf_stage_layer(steps_[k + 1].first);
            for (int i = 0; i < G; ++i) {
                use(i);
                const int N = sizes[i];
                if (il == c.ple_layer && si_ == il) pf_ple(il, N);
                pf_hc_pre(L.hc_attn, N, true);
                if (L.attn) pf_attn(il, N); else pf_gdn(il, N);
                if (ablit_a != 0.f && ablit_has_layer(il))
                    project_out_rows(p.out, ablit_vec_for(il), N, E, ablit_a, st_);
                pf_hc_pre(L.hc_ffn, N, true, p.out, pf_tc_ ? p.xg.p : nullptr);   // (the groups share p.moe / p.inj: the MoE's combine stays)
                pf_moe(il, N);
                if (ablit_a != 0.f && ablit_has_layer(il))
                    project_out_rows(p.moe, ablit_vec_for(il), N, E, ablit_a, st_);
                hc_combine(p.res, p.moe, p.inj, N, c.hc, E, st_);
            }
        }
    } catch (...) {
        si_ = 0;
        p.res.p = res0;
        d_par_ = par0;
        pf_pos0_ = -1;
        throw;
    }
    si_ = 0;
    p.res.p = res0;
    d_par_ = par0;
    pf_pos0_ = -1;
    if (last_) {   // the head on the group's last token
        CUDA_CHECK(cudaMemcpyAsync(res_.p, gres + (size_t) (total - 1) * HC, (size_t) HC * 4, cudaMemcpyDeviceToDevice, st_));
        head(1);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(pf_gxfer_out_[buf], gres, (size_t) total * HC * 4, cudaMemcpyDeviceToHost, st_));
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    last_T = 1;
    pf_ms_ += now_ms() - t0;
    pf_tokens_ += total;
}

void Engine::inject_images(int pos0, int N) {
    ImageStore * st = head_->images_.get();
    if (!st) throw std::runtime_error("the prompt has images but no vision encoder is loaded (--mmproj)");
    st->put_rows(cur_->history, pos0, N, pf_.x.p, st_);
}

}  // namespace bnk
