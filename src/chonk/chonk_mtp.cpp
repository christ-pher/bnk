#include "chonk/chonk_mtp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#include "chonk/chonk_ops.h"
#include "chonk/chonk_cache.h"
#include "dense/dense_attn.h"
#include "ggml.h"
#include "kernels/ops.h"
#include "kernels/rfmt.h"

namespace bnk {

namespace {

constexpr int kDsaSplits = 16;

inline ActQ8 act_row_view(const ActQ8 & a, int r0, int T_sub) {
    ActQ8 v = a;
    v.q = a.q + (size_t) r0 * a.cols_pad;
    v.d = a.d + (size_t) r0 * (a.cols_pad / 32);
    if (a.s) v.s = a.s + (size_t) r0 * (a.cols_pad / 16);
    v.h = nullptr;
    v.T = T_sub;
    return v;
}

}  // namespace

ChonkMtp::~ChonkMtp() {
    if (!loaded_) return;
    DeviceScope ds(dev_);
    sync_async();
    for (auto & sp : slots_) {
        for (int n = 0; n <= kMaxWin; ++n)
            for (int m = 0; m < 3; ++m)
                for (int d = 0; d < 2; ++d)
                    if (sp->graphs[n][m][d]) cudaGraphExecDestroy(sp->graphs[n][m][d]);
        for (int s = 0; s < 2; ++s)
            for (int d = 0; d < 2; ++d)
                if (sp->step_graphs[s][d]) cudaGraphExecDestroy(sp->step_graphs[s][d]);
    }
    slots_.clear();
    for (void * p : allocs_) cudaFree(p);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (main_ev_) cudaEventDestroy(main_ev_);
    if (sb_) cudaStreamDestroy(sb_);
    if (st_ && st_ != main_st_) cudaStreamDestroy(st_);
    if (h_io_) cudaFreeHost(h_io_);
    if (h_prob_) cudaFreeHost(h_prob_);
    if (h_tk_ids_) cudaFreeHost(h_tk_ids_);
    if (h_tk_vals_) cudaFreeHost(h_tk_vals_);
}

void ChonkMtp::load(const GgufModel & gguf, const ChonkConfig & cfg, const QMat & tok_embd, const QMat & main_head,
                    int max_ctx, cudaStream_t main_st, bool verbose, const std::string & draft_vocab, bool p2p_embd,
                    VramBudget * budget, int slots, int main_dev) {
    if (!gguf.find("mtp.linear")) throw std::runtime_error("nemochonk: GGUF has no mtp.* tensors");
    cfg_ = cfg;
    main_head_ = main_head;
    main_st_ = main_st;
    max_ctx_ = max_ctx;
    CUDA_CHECK(cudaGetDevice(&dev_));
    main_dev_ = main_dev >= 0 ? main_dev : dev_;

    greedy_draft_ = getenv("BNK_MTP_GREEDY_DRAFT") && atoi(getenv("BNK_MTP_GREEDY_DRAFT")) != 0;
    use_side_stream_ = !getenv("BNK_MTP_NO_SIDE_STREAM") || atoi(getenv("BNK_MTP_NO_SIDE_STREAM")) == 0;
    use_post_norm_ = true;
    swap_eh_ = false;
    step_post_norm_ = true;

    temp_scales_.clear();
    if (const char * ts = getenv("BNK_MTP_TEMP_SCALE"); ts && *ts) {
        const char * p = ts;
        while (*p) {
            char * end = nullptr;
            float v = strtof(p, &end);
            if (end == p) break;
            temp_scales_.push_back(v);
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
    } else {
        temp_scales_ = {0.95f, 0.85f, 0.75f};
    }

    if (dev_ == main_dev_ && getenv("BNK_MTP_OWN_STREAM") && atoi(getenv("BNK_MTP_OWN_STREAM")) == 0) st_ = main_st;
    else CUDA_CHECK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&sb_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&main_ev_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));

    auto upload = [&](const std::string & name, bool repack = true) {
        const TensorRef & t = gguf.get(name);
        void * d = nullptr;
        QMat m = upload_matrix(t.data, (int) t.type, t.nrows(), t.ne[0], t.row_bytes(),
                               repack && !is_float_format((int) t.type), &d);
        allocs_.push_back(d);
        vram_ += m.row_bytes * (size_t) m.rows;
        return m;
    };
    auto upload_stack = [&](const std::vector<std::string> & names, bool repack = true) {
        std::vector<uint8_t> host;
        int64_t rows = 0, cols = -1;
        int type = -1;
        size_t rb = 0;
        for (const auto & n : names) {
            const TensorRef & t = gguf.get(n);
            if (cols >= 0 && (t.ne[0] != cols || (int) t.type != type))
                throw std::runtime_error("nemochonk mtp: cannot stack " + n);
            cols = t.ne[0];
            type = (int) t.type;
            rb = t.row_bytes();
            host.insert(host.end(), t.data, t.data + t.nbytes);
            rows += t.nrows();
        }
        void * d = nullptr;
        QMat m = upload_matrix(host.data(), type, rows, cols, rb, repack && !is_float_format(type), &d);
        allocs_.push_back(d);
        vram_ += m.row_bytes * (size_t) m.rows;
        return m;
    };
    auto upload_f32 = [&](const std::string & name, size_t expect) {
        const TensorRef & t = gguf.get(name);
        if (t.type != GGML_TYPE_F32) throw std::runtime_error("nemochonk mtp: " + name + " is not F32");
        if (expect && t.nbytes / 4 != expect)
            throw std::runtime_error("nemochonk mtp: " + name + " size mismatch");
        void * d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, t.nbytes));
        CUDA_CHECK(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice));
        allocs_.push_back(d);
        vram_ += t.nbytes;
        return (const float *) d;
    };

    const ChonkConfig & c = cfg_;
    const int E = c.E, QD = c.q_dim(), D = c.head_dim, IH = c.idx_heads, ID = c.idx_dim;

    // Embedding access: read stage 0's token_embd.weight directly over P2P (saves 1.61 GiB VRAM);
    // fall back to a local copy only when P2P is unavailable.
    if (p2p_embd && tok_embd.valid()) tok_embd_ = tok_embd;
    else tok_embd_ = upload("token_embd.weight", false);

    // Load all 27 mtp.* tensors
    norm_e_ = upload_f32("mtp.norm_e", E);
    norm_h_ = upload_f32("mtp.norm_h", E);
    linear_ = upload("mtp.linear");
    attn_norm_ = upload_f32("mtp.attn_norm", E);
    sc_norm_ = upload_f32("mtp.sc_norm", E);
    has_idx_ = gguf.find("mtp.idx_wq") != nullptr;
    if (chonk_q8() && !has_idx_) throw std::runtime_error("nemochonk Q8 requires an MTP indexer");
    if (has_idx_) {
        qkv_ik_ = upload_stack({"mtp.attn_q", "mtp.attn_k", "mtp.attn_v", "mtp.idx_wk"});
        wq_ = qmat_rows(qkv_ik_, 0, QD);
        kv_ik_ = qmat_rows(qkv_ik_, QD, 2 * D + ID);
        idx_wq_ = upload("mtp.idx_wq");
        idx_wts_ = upload("mtp.idx_wts", false);
        idx_q_norm_ = upload_f32("mtp.idx_q_norm", E);
        idx_q_norm_b_ = upload_f32("mtp.idx_q_norm_b", E);
        idx_k_norm_ = upload_f32("mtp.idx_k_norm", ID);
        idx_k_norm_b_ = upload_f32("mtp.idx_k_norm_b", ID);
    } else {
        qkv_ik_ = upload_stack({"mtp.attn_q", "mtp.attn_k", "mtp.attn_v"});
        wq_ = qmat_rows(qkv_ik_, 0, QD);
        kv_ik_ = qmat_rows(qkv_ik_, QD, 2 * D);
    }
    attn_out_ = upload("mtp.attn_out");
    ffn_norm_ = upload_f32("mtp.ffn_norm", E);
    sh_up_ = upload("mtp.shexp_up");
    sh_down_ = upload("mtp.shexp_down");
    F_sh_ = (int) sh_up_.rows;
    router_ = upload("mtp.ffn_gate_inp", false);
    exp_bias_ = upload_f32("mtp.exp_bias", c.n_exp);
    lat_down_ = upload("mtp.lat_down");
    lat_norm_ = upload_f32("mtp.lat_norm", c.L);
    lat_up_ = upload("mtp.lat_up");
    exp_up_ = upload("mtp.ffn_up_exps", true);
    exp_down_ = upload("mtp.ffn_down_exps", true);
    head_norm_ = upload_f32("mtp.norm", E);

    // Optional draft vocabulary (Q4_K R-layout) or full-vocab Q4_K draft head (halves head GEMV time, 100% lossless!)
    auto build_q4_head = [&](const TensorRef * ht, const std::vector<int32_t> * ids) -> bool {
        const char * dh = getenv("BNK_DRAFT_HEAD") ? getenv("BNK_DRAFT_HEAD") : "q4_K";
        int dt = -1;
        for (int t = 0; t < GGML_TYPE_COUNT; ++t)
            if (ggml_get_type_traits((ggml_type) t)->type_name && !strcmp(ggml_type_name((ggml_type) t), dh)) dt = t;
        if (dt < 0 || !r_supported(dt) || !ht || (int) ht->type == dt || ht->ne[0] % 256) return false;
        const auto * tr = ggml_get_type_traits((ggml_type) ht->type);
        if (!tr || !tr->to_float) return false;
        const int64_t cols = ht->ne[0], n = ids ? (int64_t) ids->size() : ht->nrows();
        const size_t rb = ggml_row_size((ggml_type) dt, cols);
        size_t vfree = 0, vtotal = 0;
        cudaMemGetInfo(&vfree, &vtotal);
        if (rb >= ht->row_bytes() || vfree < rb * (size_t) n + (1ULL << 30)) return false;
        std::vector<uint8_t> q(rb * (size_t) n);
        const int nth = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
        std::vector<std::thread> th;
        for (int w = 0; w < nth; ++w)
            th.emplace_back([&, w]() {
                std::vector<float> fl((size_t) cols * 64);
                for (int64_t r0 = (int64_t) w * 64; r0 < n; r0 += (int64_t) nth * 64) {
                    const int64_t m = std::min<int64_t>(64, n - r0);
                    for (int64_t i = 0; i < m; ++i) {
                        const int64_t src_row = ids ? (int64_t) (*ids)[r0 + i] : (r0 + i);
                        tr->to_float(ht->data + (size_t) src_row * ht->row_bytes(), fl.data() + i * cols, cols);
                    }
                    ggml_quantize_chunk((ggml_type) dt, fl.data(), q.data() + (size_t) r0 * rb, 0, m, cols, nullptr);
                }
            });
        for (auto & t : th) t.join();
        void * d = nullptr;
        dhead_ = upload_matrix(q.data(), dt, n, cols, rb, true, &d);
        dhead_.scale = main_head_.scale;
        allocs_.push_back(d);
        vram_ += dhead_.row_bytes * (size_t) n;
        return true;
    };

    const TensorRef * ht = gguf.find("output.weight");
    if (!draft_vocab.empty()) {
        FILE * f = fopen(draft_vocab.c_str(), "rb");
        if (f) {
            std::vector<int32_t> ids;
            int32_t v;
            while (fread(&v, 4, 1, f) == 1)
                if (v >= 0 && v < c.n_vocab) ids.push_back(v);
            fclose(f);
            if (!ids.empty() && build_q4_head(ht, &ids)) {
                n_dvocab_ = (int) ids.size();
                CUDA_CHECK(cudaMalloc(&dvocab_, ids.size() * 4));
                allocs_.push_back(dvocab_);
                CUDA_CHECK(cudaMemcpy(dvocab_, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
            }
        }
    }
    const bool want_q4_head = !dhead_.valid() && (!getenv("BNK_MTP_Q4_HEAD") || atoi(getenv("BNK_MTP_Q4_HEAD")) != 0);
    if (want_q4_head) build_q4_head(ht, nullptr);

    // Per-slot elastic KV + indexer key caches (virtual address reserved for max_ctx, mapped lazily as slots grow)
    const int nslots = std::max(1, slots);
    const size_t kv_max_bytes = chonk_cache_bytes(max_ctx, D);
    const size_t ik_max_bytes = chonk_cache_bytes(max_ctx, ID);
    slots_.clear();
    for (int s = 0; s < nslots; ++s) {
        auto sp = std::make_unique<Slot>();
        sp->kv_k.reserve(kv_max_bytes, budget, "ChonkMTP K");
        sp->kv_v.reserve(kv_max_bytes, budget, "ChonkMTP V");
        if (has_idx_) sp->kv_ik.reserve(ik_max_bytes, budget, "ChonkMTP IK");
        sp->R.alloc(E);
        slots_.push_back(std::move(sp));
    }
    cur_slot_ = 0;
    cur_ = slots_[0].get();

    // Shared decode / draft scratch (kMaxWin rows)
    const int W = kMaxWin;
    const int tail_w = 2 * D + (has_idx_ ? ID : 0);
    const int maxk = std::max({2 * E, QD, F_sh_, c.F_exp});
    const int V_head = n_dvocab_ ? n_dvocab_ : c.n_vocab;
    Rin_.alloc((size_t) W * E);
    emb_.alloc((size_t) W * E);
    x_.alloc((size_t) W * E);
    h_.alloc(E);
    sc_.alloc(E);
    q_.alloc(QD);
    proj_.alloc((size_t) W * tail_w);
    ao_.alloc(QD);
    u_.alloc(E);
    u2_.alloc(E);
    u_moe_.alloc(E);
    attn_scratch_.alloc(attention_decode_tc_scratch_floats(1, c.n_head, D));
    if (has_idx_) {
        iq_.alloc((size_t) IH * ID);
        iw_.alloc(IH);
        iscore_.alloc((size_t) max_ctx);
        isel_.alloc(c.idx_topk);
        dsa_topk_scratch_.alloc(chonk_dsa_topk_scratch_ints(1));
        icnt_.alloc(1);
        sp_scratch_.alloc(chonk_sparse_attn_scratch_floats(1, c.n_head, 64));
    }
    rlog_.alloc(c.n_exp);
    lat_.alloc(c.L);
    hbuf_.alloc(F_sh_);
    const int P1 = c.n_used;
    mids_.alloc(P1);
    mw_.alloc(P1);
    mplan_.alloc(chonk_moe_plan_ints(P1, c.n_exp));
    const int mk = std::max(c.L, c.F_exp);
    mq_.alloc((size_t) P1 * mk);
    mqd_.alloc((size_t) P1 * mk / 32);
    my_.alloc((size_t) P1 * c.L);
    logits_.alloc(V_head);
    prob_.alloc(2);
    tok_dev_.alloc(W);
    pos_dev_.alloc(4);
    out_dev_.alloc(2);
    tk_ids_.alloc(kDraftK);
    tk_vals_.alloc(kDraftK);

    // ActQ8 buffers: allocate `acts_` (int16 block sums) so Q4_K draft head GEMVs work seamlessly!
    actq_.alloc((size_t) W * maxk);
    actd_.alloc((size_t) W * maxk / 32);
    acts_.alloc((size_t) W * maxk / 16);
    acth_.alloc((size_t) W * maxk);
    act_.q = actq_; act_.d = actd_; act_.s = acts_; act_.h = nullptr;

    act_scq_.alloc(E);
    act_scd_.alloc(E / 32);
    act_scs_.alloc(E / 16);
    act_sch_.alloc(E);
    act_sc_.q = act_scq_; act_sc_.d = act_scd_; act_sc_.s = nullptr; act_sc_.h = nullptr;

    CUDA_CHECK(cudaHostAlloc((void **) &h_io_, kIoSize * 4, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_prob_, 64, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_tk_ids_, kDraftK * sizeof(int32_t), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_tk_vals_, kDraftK * sizeof(float), cudaHostAllocMapped));

    loaded_ = true;
    if (verbose)
        fprintf(stderr, "bnk: nemochonk MTP (GPU %d, depth %d, %d slot%s, elastic K/V): %.2f GiB weights, draft head over %s tokens%s\n",
                dev_, c.mtp_depth, nslots, nslots == 1 ? "" : "s", vram_ / 1073741824.0,
                n_dvocab_ ? std::to_string(n_dvocab_).c_str() : "all",
                dhead_.valid() ? " (Q4_K)" : "");
}

size_t ChonkMtp::kv_bytes_mapped() const {
    size_t b = 0;
    for (const auto & sp : slots_) b += sp->kv_k.mapped() + sp->kv_v.mapped() + sp->kv_ik.mapped();
    return b;
}

void ChonkMtp::select(int slot) {
    if (!loaded_) return;
    if (slot < 0 || slot >= (int) slots_.size()) throw std::runtime_error("nemochonk mtp: bad slot");
    cur_slot_ = slot;
    cur_ = slots_[slot].get();
}

void ChonkMtp::ensure_ctx(int slot, int cells) {
    if (!loaded_) return;
    DeviceScope ds(dev_);
    Slot & sl = *slots_.at(slot);
    const int n = std::min(max_ctx_, std::max(0, cells));
    sl.kv_k.ensure(chonk_cache_bytes(n, cfg_.head_dim));
    sl.kv_v.ensure(chonk_cache_bytes(n, cfg_.head_dim));
    if (has_idx_) sl.kv_ik.ensure(chonk_cache_bytes(n, cfg_.idx_dim));
}

void ChonkMtp::release_ctx(int slot, int cells) {
    if (!loaded_) return;
    DeviceScope ds(dev_);
    sync_async();
    Slot & sl = *slots_.at(slot);
    const int n = std::min(max_ctx_, std::max(0, cells));
    sl.kv_k.shrink_to(chonk_cache_bytes(n, cfg_.head_dim));
    sl.kv_v.shrink_to(chonk_cache_bytes(n, cfg_.head_dim));
    if (has_idx_) sl.kv_ik.shrink_to(chonk_cache_bytes(n, cfg_.idx_dim));
}

size_t ChonkMtp::kv_bytes_needed(int slot, int cells) const {
    if (!loaded_ || cells <= 0) return 0;
    const Slot & sl = *slots_.at(slot);
    const int n = std::min(max_ctx_, cells);
    const size_t kv = vmem_round(chonk_cache_bytes(n, cfg_.head_dim));
    const size_t ik = has_idx_ ? vmem_round(chonk_cache_bytes(n, cfg_.idx_dim)) : 0;
    size_t need = 0;
    if (kv > sl.kv_k.mapped()) need += kv - sl.kv_k.mapped();
    if (kv > sl.kv_v.mapped()) need += kv - sl.kv_v.mapped();
    if (has_idx_ && ik > sl.kv_ik.mapped()) need += ik - sl.kv_ik.mapped();
    return need;
}

void ChonkMtp::each_ctx_of(int slot, int cells, const std::function<void(void *, size_t)> & fn) const {
    if (!loaded_ || cells <= 0) return;
    const Slot & sl = *slots_.at(slot);
    const size_t kv = chonk_cache_bytes(cells, cfg_.head_dim);
    fn(sl.kv_k.ptr(), kv);
    fn(sl.kv_v.ptr(), kv);
    if (has_idx_) fn(sl.kv_ik.ptr(), chonk_cache_bytes(cells, cfg_.idx_dim));
}

void ChonkMtp::sync_async() {
    if (!async_pending_) return;
    DeviceScope ds(dev_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    async_pending_ = false;
}

void ChonkMtp::reset() {
    if (!loaded_) return;
    sync_async();
    cur_->dists.clear();
    release_ctx(cur_slot_, 0);
}

void ChonkMtp::after_main() {
    if (st_ == main_st_ || dev_ != main_dev_) return;
    CUDA_CHECK(cudaEventRecord(main_ev_, main_st_));
    CUDA_CHECK(cudaStreamWaitEvent(st_, main_ev_, 0));
}

// Batched prefill KV/IK feed on GPU 1's stream `st` using cuBLAS HGEMM + zero extra VRAM!
void ChonkMtp::feed_prefill(const float * prev_R, const float * R_rows, const int32_t * h_tok, int n, int pos0,
                            Gemm & gemm, const PrefillScratch & sc, cudaStream_t st, const float * emb_dev) {
    if (!loaded_ || n <= 0) return;
    sync_async();
    ensure_ctx(cur_slot_, pos0 + n);
    const ChonkConfig & c = cfg_;
    const int E = c.E, D = c.head_dim, ID = c.idx_dim;
    const int tail_w = 2 * D + (has_idx_ ? ID : 0);
    half * kc = cur_->kv_k.as<half>();
    half * vc = cur_->kv_v.as<half>();
    half * ikc = has_idx_ ? cur_->kv_ik.as<half>() : nullptr;

    // 1. Boundary cell pos0 - 1 (1 row: use fast T=1 GEMV so we never invoke cuBLAS/dequant for m=1)
    if (prev_R && pos0 > 0) {
        if (pos0 > max_ctx_) throw std::runtime_error("nemochonk mtp: context full");
        const float * emb0 = emb_dev;
        if (!emb0) {
            CUDA_CHECK(cudaMemcpyAsync(sc.tok, h_tok, 4, cudaMemcpyHostToDevice, st));
            dequant_gather(tok_embd_, sc.tok, 1, sc.emb, st);
            emb0 = sc.emb;
        }
        act_.h = nullptr;
        chonk_mtp_input_norm(emb0, norm_e_, prev_R, norm_h_, 1, E, c.eps, swap_eh_, &act_, nullptr, st);
        gemv(linear_, &act_, nullptr, 0, 1, sc.x, E, false, st);
        chonk_mtp_dual_rmsnorm(sc.x, attn_norm_, nullptr, &act_, nullptr, nullptr, nullptr, nullptr, 1, E, c.eps,
                               false, st);
        gemv(kv_ik_, &act_, nullptr, 0, 1, sc.proj, tail_w, false, st);
        chonk_mqa_kv_ik_store(sc.proj, tail_w, kc, vc, ikc, idx_k_norm_, idx_k_norm_b_,
                              c.idx_eps, nullptr, pos0 - 1, 1, D, ID, st);
    }

    // 2. Interior cells pos0 .. pos0 + n - 2 (R_rows[0..n-2] paired with h_tok[1..n-1])
    const int m = n - 1;
    if (m <= 0) return;
    if (pos0 + m > max_ctx_) throw std::runtime_error("nemochonk mtp: context full");
    const float * emb_m = emb_dev ? (emb_dev + E) : sc.emb;
    if (!emb_dev) {
        CUDA_CHECK(cudaMemcpyAsync(sc.tok, h_tok + 1, (size_t) m * 4, cudaMemcpyHostToDevice, st));
        dequant_gather(tok_embd_, sc.tok, m, sc.emb, st);
    }
    if (m <= kMaxWin) {
        act_.h = m >= 4 ? acth_.p : nullptr;
        chonk_mtp_input_norm(emb_m, norm_e_, R_rows, norm_h_, m, E, c.eps, swap_eh_, &act_, nullptr, st);
        gemv(linear_, &act_, nullptr, 0, m, sc.x, E, false, st);
        chonk_mtp_dual_rmsnorm(sc.x, attn_norm_, nullptr, &act_, nullptr, nullptr, nullptr, nullptr, m, E, c.eps,
                               false, st);
        gemv(kv_ik_, &act_, nullptr, 0, m, sc.proj, tail_w, false, st);
    } else {
        const int m_pad = (m + 7) & ~7;
        chonk_mtp_input_norm(emb_m, norm_e_, R_rows, norm_h_, m, E, c.eps, swap_eh_, nullptr, gemm.xbuf(), st);
        if (m_pad > m)
            CUDA_CHECK(cudaMemsetAsync(gemm.xbuf() + (size_t) m * (2 * E), 0, (size_t) (m_pad - m) * (2 * E) * sizeof(half), st));
        gemm.run_h(linear_, gemm.xbuf(), 2 * E, m_pad, sc.x, E);
        chonk_mtp_dual_rmsnorm(sc.x, attn_norm_, nullptr, nullptr, gemm.xbuf(), nullptr, nullptr, nullptr, m, E, c.eps,
                               false, st);
        if (m_pad > m)
            CUDA_CHECK(cudaMemsetAsync(gemm.xbuf() + (size_t) m * E, 0, (size_t) (m_pad - m) * E * sizeof(half), st));
        gemm.run_h(kv_ik_, gemm.xbuf(), E, m_pad, sc.proj, tail_w);
    }
    chonk_mqa_kv_ik_store(sc.proj, tail_w, kc, vc, ikc, idx_k_norm_, idx_k_norm_b_,
                          c.idx_eps, nullptr, pos0, m, D, ID, st);
}

int32_t ChonkMtp::sample_from_topk(Slot & sl, int step_idx, const int32_t * ids, const float * vals,
                                   std::vector<std::pair<int32_t, float>> & q, float * conf_out) {
    std::pair<int32_t, float> top[kDraftK];
    for (int i = 0; i < kDraftK; ++i) top[i] = {ids[i], vals[i]};
    std::sort(top, top + kDraftK, [](const auto & a, const auto & b) {
        return a.second > b.second || (a.second == b.second && a.first < b.first);
    });
    const float scale = temp_scales_.empty() ? 1.f : temp_scales_[std::min(step_idx, (int) temp_scales_.size() - 1)];
    if (sl.sp.greedy() || scale <= 0.f) {
        q.clear();
        if (conf_out) {
            double z = 0.0;
            const float mx = top[0].second;
            for (int i = 0; i < kDraftK; ++i) z += std::exp((double) (top[i].second - mx));
            *conf_out = (float) (1.0 / z);
        }
        return top[0].first;
    }
    const int k_use = (sl.sp.top_k > 0 && sl.sp.top_k < kDraftK) ? sl.sp.top_k : kDraftK;
    int32_t sids[kDraftK];
    float svals[kDraftK];
    for (int i = 0; i < k_use; ++i) {
        sids[i] = top[i].first;
        svals[i] = top[i].second;
    }
    SamplingParams dsp = sl.sp;
    dsp.temperature = sl.sp.temperature * scale;
    sl.draft_sampler.distribution_topk(sids, svals, k_use, dsp, q);
    const int32_t tok = sl.draft_sampler.draw(q);
    if (conf_out) *conf_out = q.empty() ? 0.f : q[0].second;
    return tok;
}

int ChonkMtp::run(const float * R_rows, const int32_t * next_tokens, int n, int cell0, bool draft, float * prob) {
    DeviceScope ds(dev_);
    if (n < 1 || n > kMaxWin) throw std::runtime_error("nemochonk mtp: bad row count");
    const int E = cfg_.E;
    sync_async();
    ensure_ctx(cur_slot_, cell0 + n);
    cur_->dists.clear();
    after_main();
    CUDA_CHECK(cudaMemcpyAsync(Rin_.p, R_rows, (size_t) n * E * 4, cudaMemcpyDeviceToDevice, st_));
    if (!draft && st_ != main_st_ && dev_ == main_dev_) {
        CUDA_CHECK(cudaEventRecord(main_ev_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(main_st_, main_ev_, 0));
    }
    for (int i = 0; i < n; ++i) h_io_[kIoTok + i] = next_tokens[i] < 0 ? 0 : next_tokens[i];
    return forward(n, cell0, draft, false, prob);
}

int ChonkMtp::step(int32_t tok, int cell, float * prob) {
    DeviceScope ds(dev_);
    sync_async();
    ensure_ctx(cur_slot_, cell + 1);
    h_io_[kIoTok] = tok < 0 ? 0 : tok;
    return forward(1, cell, true, true, prob);
}

void ChonkMtp::run_multi(const std::vector<RunItem> & items, int32_t * tok_out, float * prob_out) {
    const int saved = cur_slot_;
    multi_slots_.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const auto & it = items[i];
        multi_slots_[i] = it.slot;
        select(it.slot);
        tok_out[i] = run(it.R_rows, it.tokens, it.n, it.cell0, true, &prob_out[i]);
    }
    select(saved);
}

void ChonkMtp::step_multi(const std::vector<StepItem> & items, int32_t * tok_out, float * prob_out) {
    const int saved = cur_slot_;
    std::vector<int> next_slots(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const int sl = multi_slots_.at(items[i].prev);
        next_slots[i] = sl;
        select(sl);
        tok_out[i] = step(items[i].tok, items[i].cell, &prob_out[i]);
    }
    multi_slots_ = std::move(next_slots);
    select(saved);
}

int ChonkMtp::forward(int n, int cell0, bool draft, bool from_R, float * prob) {
    const double t0 = now_ms();
    if (cell0 + n > max_ctx_) throw std::runtime_error("nemochonk mtp: context full");
    const bool stoch = draft && is_stochastic(*cur_);
    const bool dsa_active = has_idx_ && (cell0 + n > cfg_.idx_topk);
    h_io_[kIoCell] = cell0;
    h_io_[kIoCell + 1] = cell0 + n - 1;

    static const bool graphs_on = env_int("BNK_CHONK_MTP_GRAPHS", 1) != 0;
    if (graphs_on) {
        cudaGraphExec_t & g = from_R ? cur_->step_graphs[stoch ? 1 : 0][dsa_active ? 1 : 0]
                                     : cur_->graphs[n][!draft ? 0 : (stoch ? 2 : 1)][dsa_active ? 1 : 0];
        if (!g) {
            cudaGraph_t gr;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            enqueue(n, draft, from_R, stoch, dsa_active);
            CUDA_CHECK(cudaStreamEndCapture(st_, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&g, gr, 0));
            cudaGraphDestroy(gr);
        }
        CUDA_CHECK(cudaGraphLaunch(g, st_));
    } else {
        enqueue(n, draft, from_R, stoch, dsa_active);
    }

    if (!draft) {
        async_pending_ = (st_ != main_st_);
        if (!async_pending_) CUDA_CHECK(cudaStreamSynchronize(st_));
        ms += now_ms() - t0;
        return -1;
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    async_pending_ = false;
    int32_t tok = -1;
    if (stoch) {
        const int step_idx = (int) cur_->dists.size();
        cur_->dists.emplace_back();
        tok = sample_from_topk(*cur_, step_idx, h_tk_ids_, h_tk_vals_, cur_->dists.back(), prob);
    } else {
        if (prob) *prob = h_prob_[0];
        tok = h_io_[0];
    }
    ++calls;
    ms += now_ms() - t0;
    return tok;
}

void ChonkMtp::enqueue(int n, bool draft, bool from_R, bool stoch, bool dsa_active) {
    const ChonkConfig & c = cfg_;
    const int E = c.E, QD = c.q_dim(), D = c.head_dim, IH = c.idx_heads, ID = c.idx_dim;
    const int tail_w = 2 * D + (has_idx_ ? ID : 0);
    float * slot_R = cur_->R.p;
    half * kc = cur_->kv_k.as<half>();
    half * vc = cur_->kv_v.as<half>();
    half * ikc = has_idx_ ? cur_->kv_ik.as<half>() : nullptr;
    const float * Rsrc = from_R ? slot_R : Rin_.p;

    CUDA_CHECK(cudaMemcpyAsync(pos_dev_.p, h_io_ + kIoCell, 8, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(tok_dev_.p, h_io_ + kIoTok, (size_t) n * 4, cudaMemcpyHostToDevice, st_));

    // 1. Input fusion: [rms(emb)*norm_e | rms(h)*norm_h] -> ActQ8(2*E) -> linear -> x_ (or directly slot_R when n == 1)
    dequant_gather(tok_embd_, tok_dev_, n, emb_, st_);
    act_.h = n >= 4 ? acth_.p : nullptr;
    chonk_mtp_input_norm(emb_, norm_e_, Rsrc, norm_h_, n, E, c.eps, swap_eh_, &act_, nullptr, st_);
    float * xbuf = (n == 1) ? slot_R : x_.p;
    gemv(linear_, &act_, nullptr, 0, n, xbuf, E, false, st_);

    // 2. Dual RMSNorm: attn_norm for all n rows (+ fp32 h_ on last row if DSA active), sc_norm on last row if draft
    act_sc_.h = nullptr;
    chonk_mtp_dual_rmsnorm(xbuf, attn_norm_, (draft && dsa_active) ? h_.p : nullptr, &act_, nullptr,
                           draft ? sc_norm_ : nullptr, draft ? sc_.p : nullptr, draft ? &act_sc_ : nullptr,
                           n, E, c.eps, true, st_);

    // Latent-Shortcut MoE has zero dependency on attention or shared expert: fork onto sb_ immediately!
    const bool overlap_moe = draft && use_side_stream_;
    if (overlap_moe) {
        CUDA_CHECK(cudaEventRecord(ev_fork_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(sb_, ev_fork_, 0));
        gemv(router_, nullptr, sc_, E, 1, rlog_, c.n_exp, false, sb_);
        gemv(lat_down_, &act_sc_, nullptr, 0, 1, lat_, c.L, false, sb_);
        ChonkMoe a;
        a.logits = rlog_;
        a.bias = exp_bias_;
        a.w_scale = c.w_scale;
        a.T = 1;
        a.k = c.n_used;
        a.n_exp = c.n_exp;
        a.L = c.L;
        a.F = c.F_exp;
        a.clamp = c.clamp;
        a.x = lat_;
        a.up = (const uint8_t *) exp_up_.data;
        a.up_rb = exp_up_.row_bytes;
        a.up_layout = exp_up_.layout;
        a.down = (const uint8_t *) exp_down_.data;
        a.down_rb = exp_down_.row_bytes;
        a.down_layout = exp_down_.layout;
        for (int i = 0; i < 5; ++i) { a.up_off[i] = exp_up_.r_off[i]; a.down_off[i] = exp_down_.r_off[i]; }
        a.lat_norm = lat_norm_;
        a.eps = c.eps;
        a.out_aq = &act_sc_;
        a.ids = mids_;
        a.w = mw_;
        a.plan = mplan_;
        a.q = mq_;
        a.qd = mqd_;
        a.y = my_;
        chonk_moe(a, sb_);
        gemv(lat_up_, &act_sc_, nullptr, 0, 1, u_moe_, E, false, sb_);
    }

    // 3. QKV + indexer key projections and KV/IK cache store
    if (draft && n == 1) {
        GemvSplit sp;
        sp.r1 = QD;
        sp.y2 = proj_.p;
        sp.ldy2 = tail_w;
        gemv(qkv_ik_, &act_, nullptr, 0, 1, q_, QD, false, st_, sp);
    } else {
        gemv(kv_ik_, &act_, nullptr, 0, n, proj_, tail_w, false, st_);
        if (draft) {
            const ActQ8 act_last = act_row_view(act_, n - 1, 1);
            gemv(wq_, &act_last, nullptr, 0, 1, q_, QD, false, st_);
        }
    }
    chonk_mqa_kv_ik_store(proj_, tail_w, kc, vc, ikc, idx_k_norm_, idx_k_norm_b_,
                          c.idx_eps, pos_dev_.p, 0, n, D, ID, st_);
    if (!draft) return;

    // 4. Rest of the block on the last row only (T = 1)
    act_.h = nullptr;
    float * RL = xbuf + (size_t) (n - 1) * E;
    const float scale = 1.f / std::sqrt((float) D);
    bool ao_quantized = false;
    if (dsa_active) {
        const float wscale = 1.f / std::sqrt((float) ID * IH);
        chonk_layernorm(h_, E, idx_q_norm_, idx_q_norm_b_, nullptr, E, 1, E, c.idx_eps, st_, &act_);
        gemv(idx_wq_, &act_, nullptr, 0, 1, iq_, IH * ID, false, st_);
        gemv(idx_wts_, nullptr, h_, E, 1, iw_, IH, false, st_);
        chonk_dsa_select(iq_, iw_, wscale, ikc, 1, IH, ID, 0, c.idx_topk, iscore_, max_ctx_,
                         isel_, icnt_, st_, pos_dev_.p + 1, max_ctx_, dsa_topk_scratch_.p);
        chonk_sparse_attn(q_, kc, vc, isel_, icnt_, c.idx_topk, 1, c.n_head, D, scale, nullptr,
                          sp_scratch_, 64, st_, QD, &act_, nullptr, chonk_q8());
        ao_quantized = true;
    } else {
        const bool ok = attention_decode_tc(q_, kc, vc, nullptr, ao_, 1, c.n_head, 1, D, pos_dev_.p + 1, scale,
                                            attn_scratch_, st_);
        if (!ok) throw std::runtime_error("nemochonk mtp: attention_decode_tc unsupported");
    }
    if (!ao_quantized) quantize_act(ao_, QD, 1, QD, act_, st_);
    gemv(attn_out_, &act_, nullptr, 0, 1, u_, E, false, st_);

    // 5. Post-attention residual add + ffn_norm -> act_
    chonk_mtp_add_rmsnorm(RL, u_, nullptr, ffn_norm_, nullptr, &act_, E, c.eps, st_);

    // 6. Shared expert on st_; join overlapped routed MoE (or run it serially when side stream is off)
    gemv(sh_up_, &act_, nullptr, 0, 1, hbuf_, F_sh_, false, st_);
    chonk_relu2c_out(hbuf_, F_sh_, 1, F_sh_, c.clamp, &act_, nullptr, st_);
    gemv(sh_down_, &act_, nullptr, 0, 1, u2_, E, false, st_);

    const float * moe_out = u_.p;
    if (overlap_moe) {
        CUDA_CHECK(cudaEventRecord(ev_join_, sb_));
        CUDA_CHECK(cudaStreamWaitEvent(st_, ev_join_, 0));
        moe_out = u_moe_.p;
    } else {
        gemv(router_, nullptr, sc_, E, 1, rlog_, c.n_exp, false, st_);
        gemv(lat_down_, &act_sc_, nullptr, 0, 1, lat_, c.L, false, st_);
        ChonkMoe a;
        a.logits = rlog_;
        a.bias = exp_bias_;
        a.w_scale = c.w_scale;
        a.T = 1;
        a.k = c.n_used;
        a.n_exp = c.n_exp;
        a.L = c.L;
        a.F = c.F_exp;
        a.clamp = c.clamp;
        a.x = lat_;
        a.up = (const uint8_t *) exp_up_.data;
        a.up_rb = exp_up_.row_bytes;
        a.up_layout = exp_up_.layout;
        a.down = (const uint8_t *) exp_down_.data;
        a.down_rb = exp_down_.row_bytes;
        a.down_layout = exp_down_.layout;
        for (int i = 0; i < 5; ++i) { a.up_off[i] = exp_up_.r_off[i]; a.down_off[i] = exp_down_.r_off[i]; }
        a.lat_norm = lat_norm_;
        a.eps = c.eps;
        a.out_aq = &act_sc_;
        a.ids = mids_;
        a.w = mw_;
        a.plan = mplan_;
        a.q = mq_;
        a.qd = mqd_;
        a.y = my_;
        chonk_moe(a, st_);
        gemv(lat_up_, &act_sc_, nullptr, 0, 1, u_, E, false, st_);
    }

    // 7. Post-FFN residual add + mtp.norm -> act_ (and write post-mtp.norm to slot_R for next step())
    chonk_mtp_add_rmsnorm(RL, moe_out, u2_, head_norm_, step_post_norm_ ? slot_R : nullptr, &act_, E, c.eps, st_);
    if (!step_post_norm_ && n > 1) copy_f32(slot_R, RL, E, st_);

    // 8. Draft head + greedy argmax or lossless stochastic top-k
    const QMat & head = dhead_.valid() ? dhead_ : main_head_;
    gemv(head, &act_, nullptr, 0, 1, logits_, (int) head.rows, false, st_);
    if (stoch) {
        topk_rows(logits_, 1, (int) head.rows, kDraftK, tk_ids_, tk_vals_, st_);
        if (n_dvocab_) map_ids(tk_ids_, dvocab_, kDraftK, st_);
        CUDA_CHECK(cudaMemcpyAsync(h_tk_ids_, tk_ids_.p, kDraftK * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(h_tk_vals_, tk_vals_.p, kDraftK * sizeof(float), cudaMemcpyDeviceToHost, st_));
    } else {
        argmax_prob(logits_, (int) head.rows, out_dev_, prob_, st_);
        if (n_dvocab_) map_id(out_dev_, dvocab_, st_);
        CUDA_CHECK(cudaMemcpyAsync(h_io_, out_dev_.p, 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(h_prob_, prob_.p, 4, cudaMemcpyDeviceToHost, st_));
    }
}

}  // namespace bnk
