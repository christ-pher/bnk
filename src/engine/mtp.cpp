#include "engine/mtp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "ggml.h"
#include "kernels/ops.h"
#include "kernels/qsa.h"
#include "kernels/rfmt.h"

namespace bnk {

MtpLayer::~MtpLayer() {
    sync_async();
    for (auto & sl : slots_) {
        for (auto & g : sl.graphs) for (auto & x : g) if (x) cudaGraphExecDestroy(x);
        for (auto & x : sl.step_graphs) if (x) cudaGraphExecDestroy(x);
    }
    for (void * p : allocs_) cudaFree(p);
    for (auto & kv : mgraphs_) if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (main_ev_) cudaEventDestroy(main_ev_);
    if (sb_) cudaStreamDestroy(sb_);
    if (st_ && st_ != main_st_) cudaStreamDestroy(st_);
    if (h_multi_) cudaFreeHost(h_multi_);
    if (h_mprob_) cudaFreeHost(h_mprob_);
    if (h_mtk_ids_) cudaFreeHost(h_mtk_ids_);
    if (h_mtk_vals_) cudaFreeHost(h_mtk_vals_);
    if (msg_) cudaFreeHost(msg_);
    if (h_io_) cudaFreeHost(h_io_);
    if (h_prob_) cudaFreeHost(h_prob_);
    if (h_tk_ids_) cudaFreeHost(h_tk_ids_);
    if (h_tk_vals_) cudaFreeHost(h_tk_vals_);
}

namespace {

// The GGUF stores Gemma-style norms (scale = 1 + w): fold the 1 in.
std::vector<float> plus_one(const TensorRef & t) {
    std::vector<float> v(t.ne[0] * t.nrows());
    memcpy(v.data(), t.data, v.size() * 4);
    for (auto & x : v) x += 1.f;
    return v;
}

inline void mtp_gemv_q(const QMat & W, const ActQ8 & xq, const float * x, int64_t ldx, int T, float * y, int64_t ldy,
                       cudaStream_t s, GemvSplit sp = {}) {
    if (is_float_format(W.type)) gemv(W, nullptr, x, ldx, T, y, ldy, false, s, sp);
    else gemv(W, &xq, nullptr, 0, T, y, ldy, false, s, sp);
}

inline bool mtp_f16_act_path(const QMat & W, int T) {
    static const int mn = getenv("BNK_F16ACT_MIN") ? atoi(getenv("BNK_F16ACT_MIN")) : 3;
    return W.type == 1 /* F16 */ && mn > 0 && T >= mn && T <= 16 && W.rows >= 256 && W.cols % 32 == 0 &&
           !use_ref_gemv();
}

inline void mtp_gemv_mq(const QMat & W, const ActQ8 & xq, const float * x, int64_t ldx, int T, float * y, int64_t ldy,
                        cudaStream_t s, GemvSplit sp = {}) {
    if (xq.h && xq.cols_pad == ldx && mtp_f16_act_path(W, T)) return gemv_f16_act(W, xq, T, y, ldy, false, s, sp);
    mtp_gemv_q(W, xq, x, ldx, T, y, ldy, s, sp);
}

inline ActQ8 act_row_view(const ActQ8 & a, int r0, int T_sub) {
    ActQ8 v = a;
    v.q = a.q + (size_t) r0 * a.cols_pad;
    v.d = a.d + (size_t) r0 * (a.cols_pad / 32);
    if (a.s) v.s = a.s + (size_t) r0 * (a.cols_pad / 16);
    if (a.h) v.h = a.h + (size_t) r0 * a.cols_pad;
    v.T = T_sub;
    return v;
}

}  // namespace

void MtpLayer::ensure_ctx(int cells) {
    cur_->kv_k.ensure((size_t) cells * kv_cell_bytes_);
    cur_->kv_v.ensure((size_t) cells * kv_cell_bytes_);
    if (sparse_) {
        cur_->kv_raw.ensure((size_t) cells * qsh_.id * sizeof(half));
        cur_->kv_pool.ensure((size_t) (cells / qsh_.ratio + 1) * qsh_.id * sizeof(float));
    }
}

size_t MtpLayer::ctx_bytes_needed(int cells) const {
    auto more = [](const ElasticBuf & e, size_t bytes) {
        const size_t b = vmem_round(bytes);
        return e.reserved() && b > e.mapped() ? b - e.mapped() : 0;
    };
    size_t n = more(cur_->kv_k, (size_t) cells * kv_cell_bytes_) + more(cur_->kv_v, (size_t) cells * kv_cell_bytes_);
    if (sparse_)
        n += more(cur_->kv_raw, (size_t) cells * qsh_.id * sizeof(half)) +
             more(cur_->kv_pool, (size_t) (cells / qsh_.ratio + 1) * qsh_.id * sizeof(float));
    return n;
}

void MtpLayer::release_ctx(int cells) {
    sync_async();
    cur_->kv_k.shrink_to((size_t) cells * kv_cell_bytes_);
    cur_->kv_v.shrink_to((size_t) cells * kv_cell_bytes_);
    if (sparse_) {
        cur_->kv_raw.shrink_to((size_t) cells * qsh_.id * sizeof(half));
        cur_->kv_pool.shrink_to((size_t) (cells / qsh_.ratio + 1) * qsh_.id * sizeof(float));
    }
}

void MtpLayer::load(const std::string & path, const Model & main, int max_ctx, cudaStream_t st, bool verbose,
                    const std::string & draft_vocab, VramBudget * budget, int slots) {
    main_ = &main;
    main_st_ = st;
    greedy_draft_ = getenv("BNK_MTP_GREEDY_DRAFT") && atoi(getenv("BNK_MTP_GREEDY_DRAFT")) != 0;
    use_side_stream_ = !getenv("BNK_MTP_NO_SIDE_STREAM") || atoi(getenv("BNK_MTP_NO_SIDE_STREAM")) == 0;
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
        // Calibrated per-step draft temperature scaling (matches MTP qmax to target pmax across self-residual steps;
        // 100% lossless under speculative rejection sampling because verifier uses the exact q that generated the draft).
        temp_scales_ = {0.85f, 0.65f, 0.50f};
    }
    if (getenv("BNK_MTP_OWN_STREAM") && atoi(getenv("BNK_MTP_OWN_STREAM")) == 0) st_ = st;   // bisection: the stage's stream, as before
    else CUDA_CHECK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&sb_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&main_ev_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));
    max_ctx_ = max_ctx;
    CUDA_CHECK(cudaGetDevice(&dev_));   // the last pipeline stage's GPU (callers may have another one current)
    GgufModel g;
    g.open(path);
    g.prefetch();
    const Config & c = main.cfg;
    const int E = c.n_embd, HC = c.hc_dim(), W = kMaxWindow;

    auto dev_f32 = [&](const std::vector<float> & v) {
        float * d;
        CUDA_CHECK(cudaMalloc(&d, v.size() * 4));
        CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        allocs_.push_back(d);
        vram_ += v.size() * 4;
        return d;
    };
    // BF16 matrices become Q8_0 (R layout) unless keep_float
    auto mat = [&](const std::string & name, bool keep_float = false) {
        const TensorRef & t = g.get(name);
        void * d = nullptr;
        QMat m;
        if (t.type == GGML_TYPE_BF16 && !keep_float && t.ne[0] % 32 == 0) {
            const int64_t rows = t.nrows(), cols = t.ne[0];
            std::vector<float> f((size_t) rows * cols);
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) t.data, f.data(), rows * cols);
            const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, cols);
            std::vector<uint8_t> q(rb * rows);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), q.data(), 0, rows, cols, nullptr);
            m = upload_matrix(q.data(), GGML_TYPE_Q8_0, rows, cols, rb, true, &d);
        } else {
            m = upload_matrix(t.data, (int) t.type, t.nrows(), t.ne[0], t.row_bytes(), true, &d);
        }
        allocs_.push_back(d);
        vram_ += m.row_bytes * m.rows;
        return m;
    };
    auto norm = [&](const std::string & name) {
        QMat m;
        m.data = dev_f32(plus_one(g.get(name)));
        m.type = 0;
        return m;
    };
    const std::string L = "mtp.layers.0.";
    fc_emb_ = mat("mtp.fc_embedding.weight");
    fc_hid_ = mat("mtp.fc_hidden.weight");
    w_emb_ = dev_f32(plus_one(g.get("mtp.pre_fc_norm_embedding.weight")));
    w_hid_ = dev_f32(plus_one(g.get("mtp.pre_fc_norm_hidden.weight")));
    auto hcw = [&](const std::string & p, bool inject) {
        HcWeights h;
        h.norm = norm(p + "hc_norm.weight");
        h.down = mat(p + "input_mix_weight_down.weight");
        h.up = mat(p + "input_mix_weight_up.weight");
        if (inject) h.inject = mat(p + "block_inject_weight.weight", true);
        return h;
    };
    hc_attn_ = hcw(L + "attn_hyper_connection.", true);
    hc_mlp_ = hcw(L + "mlp_hyper_connection.", true);
    hc_mix_ = hcw("mtp.hyper_connection_mixer.", false);
    // Two matrices stacked row-wise into one Q8_0 (R layout) allocation when compatible, returning views a and b.
    auto mat_pair = [&](const std::string & na, const std::string & nb, QMat & a, QMat & b, QMat & ab) {
        const TensorRef & ta = g.get(na), & tb = g.get(nb);
        if (ta.type == GGML_TYPE_BF16 && tb.type == GGML_TYPE_BF16 && ta.ne[0] == tb.ne[0] && ta.ne[0] % 32 == 0) {
            const int64_t ra = ta.nrows(), rb_n = tb.nrows(), cols = ta.ne[0];
            std::vector<float> f((size_t) (ra + rb_n) * cols);
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) ta.data, f.data(), ra * cols);
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) tb.data, f.data() + (size_t) ra * cols, rb_n * cols);
            const size_t qrb = ggml_row_size(GGML_TYPE_Q8_0, cols);
            std::vector<uint8_t> q(qrb * (ra + rb_n));
            ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), q.data(), 0, ra + rb_n, cols, nullptr);
            void * d = nullptr;
            ab = upload_matrix(q.data(), GGML_TYPE_Q8_0, ra + rb_n, cols, qrb, true, &d);
            allocs_.push_back(d);
            vram_ += ab.row_bytes * ab.rows;
            a = qmat_rows(ab, 0, ra);
            b = qmat_rows(ab, ra, rb_n);
            return;
        }
        a = mat(na);
        b = mat(nb);
    };
    wq_ = mat(L + "self_attn.q_proj.weight");
    mat_pair(L + "self_attn.k_proj.weight", L + "self_attn.v_proj.weight", wk_, wv_, wkv_);
    wo_ = mat(L + "self_attn.o_proj.weight");
    q_norm_ = dev_f32(plus_one(g.get(L + "self_attn.q_norm.weight")));
    k_norm_ = dev_f32(plus_one(g.get(L + "self_attn.k_norm.weight")));
    // the layer's sparse-attention indexer: one projection whose first ih * id rows are the queries, the rest
    // the key (as llama.cpp's converter splits it); zero-centred norms
    if (g.find(L + "self_attn.indexer.index_qk_proj.weight") && c.idx_heads > 0 && !getenv("BNK_MTP_DENSE")) {
        const int nq = c.idx_heads * c.idx_dim;
        idx_qk_ = mat(L + "self_attn.indexer.index_qk_proj.weight");
        idx_q_ = qmat_rows(idx_qk_, 0, nq);
        idx_k_ = qmat_rows(idx_qk_, nq, c.idx_dim);
        idx_q_norm_ = dev_f32(plus_one(g.get(L + "self_attn.indexer.q_layernorm.weight")));
        idx_k_norm_ = dev_f32(plus_one(g.get(L + "self_attn.indexer.k_layernorm.weight")));
        int r = 0;
        for (int il = 0; il < c.n_layer; ++il) r = std::max(r, c.compress_ratio[il]);
        qsh_ = QsaShape{c.n_head, c.n_head_kv, c.head_dim, c.idx_heads, c.idx_dim, r, r ? c.idx_top_k / r : 0, c.n_rot,
                        c.rope_base, c.rms_eps};
        sparse_ = r > 0;
    }
    router_ = mat(L + "mlp.gate.weight", true);
    mat_pair(L + "mlp.shared_expert.gate_proj.weight", L + "mlp.shared_expert.up_proj.weight", sh_gate_, sh_up_, sh_gu_);
    sh_down_ = mat(L + "mlp.shared_expert.down_proj.weight");
    sh_gate_inp_ = mat(L + "mlp.shared_expert_gate.weight", true);

    // all routed experts resident: blob = [gate rows | up rows | down rows], repacked to R-layout when supported
    const TensorRef & gu = g.get(L + "mlp.experts.gate_up_proj");
    const TensorRef & dn = g.get(L + "mlp.experts.down_proj");
    const int n_exp = (int) gu.ne[2], F2 = (int) gu.ne[1];
    if (F2 != 2 * c.n_ff_exp || gu.ne[0] != E || dn.ne[1] != E || n_exp != c.n_expert)
        throw std::runtime_error("mtp: unexpected expert shapes");
    const size_t gub_src = gu.nbytes / n_exp, dnb_src = dn.nbytes / n_exp;
    const size_t grow_src = ggml_row_size(gu.type, E), drow_src = ggml_row_size(dn.type, c.n_ff_exp);
    const bool use_r = r_supported(gu.type) && r_supported(dn.type) && !getenv("BNK_MTP_NO_RLAY");
    const RLayout gl = use_r ? r_layout(gu.type, E) : RLayout{};
    const RLayout dl = use_r ? r_layout(dn.type, c.n_ff_exp) : RLayout{};
    const size_t gub = use_r ? (size_t) F2 * gl.row_bytes : gub_src;
    const size_t dnb = use_r ? (size_t) E * dl.row_bytes : dnb_src;
    const size_t blob = (gub + dnb + 63) / 64 * 64;
    uint8_t * ex;
    CUDA_CHECK(cudaMalloc(&ex, blob * n_exp));
    allocs_.push_back(ex);
    vram_ += blob * n_exp;
    {
        std::vector<uint8_t> h(blob * n_exp, 0);
        if (use_r) {
            const int nt = std::min(16, n_exp);
            std::vector<std::thread> th;
            for (int ti = 0; ti < nt; ++ti)
                th.emplace_back([&, ti]() {
                    for (int e = ti; e < n_exp; e += nt) {
                        r_repack(gl, gu.data + (size_t) e * gub_src, grow_src, F2, h.data() + (size_t) e * blob);
                        r_repack(dl, dn.data + (size_t) e * dnb_src, drow_src, E, h.data() + (size_t) e * blob + gub);
                    }
                });
            for (auto & t : th) t.join();
        } else {
            for (int e = 0; e < n_exp; ++e) {
                memcpy(h.data() + (size_t) e * blob, gu.data + (size_t) e * gub_src, gub_src);
                memcpy(h.data() + (size_t) e * blob + gub, dn.data + (size_t) e * dnb_src, dnb_src);
            }
        }
        CUDA_CHECK(cudaMemcpy(ex, h.data(), h.size(), cudaMemcpyHostToDevice));
    }
    std::vector<int32_t> ident(n_exp);
    for (int e = 0; e < n_exp; ++e) ident[e] = e;
    CUDA_CHECK(cudaMalloc(&slot_id_, n_exp * 4));
    allocs_.push_back(slot_id_);
    CUDA_CHECK(cudaMemcpy(slot_id_, ident.data(), n_exp * 4, cudaMemcpyHostToDevice));
    moe_.slot_of = slot_id_;
    moe_.base = ex;
    moe_.blob = blob;
    moe_.gate_bytes = gub / 2;
    moe_.up_bytes = gub / 2;
    moe_.gate_type = gu.type;
    moe_.down_type = dn.type;
    moe_.grow = use_r ? gl.row_bytes : grow_src;
    moe_.drow = use_r ? dl.row_bytes : drow_src;
    moe_.rlay = use_r ? 1 : 0;
    moe_.slot_lo = 0;
    moe_.slot_hi = n_exp;
    if (use_r) {
        const uint32_t g5[5] = {gl.off_a, gl.off_b, gl.off_c, gl.off_d, gl.off_e};
        const uint32_t d5[5] = {dl.off_a, dl.off_b, dl.off_c, dl.off_d, dl.off_e};
        for (int i = 0; i < 5; ++i) { moe_.go[i] = g5[i]; moe_.dof[i] = d5[i]; }
    }

    // buffers
    const int F = c.n_ff_exp;
    Rin_.alloc(W * HC); emb_.alloc(W * E); en_.alloc(W * E); e2_.alloc(W * E); hn_.alloc(W * HC); h2_.alloc(W * HC);
    R_.alloc(W * HC); xn_.alloc(W * HC); lo_.alloc(W * c.hc_rank); gpre_.alloc(W * HC); mixed_.alloc(W * E);
    inj_.alloc(W * c.hc); inj2_.alloc(W * c.hc);
    qfull_.alloc(W * c.n_head * c.head_dim * 2); k_.alloc(W * c.n_head_kv * c.head_dim);
    v_.alloc(W * c.n_head_kv * c.head_dim); q_.alloc(W * c.n_head * c.head_dim); attn_o_.alloc(c.n_head * c.head_dim);
    attn_scratch_.alloc(attention_scratch_floats(1, c.n_head, c.head_dim, max_ctx));
    bo_.alloc(E); rlog_.alloc(c.n_expert); rw_.alloc(c.n_expert_used); ids_.alloc(c.n_expert_used);
    sg_.alloc(c.n_ff_shexp); su_.alloc(c.n_ff_shexp); sh_.alloc(c.n_ff_shexp); sgate_.alloc(1); shared_.alloc(E);
    y_.alloc(E); sample_.alloc(E); logits_.alloc(c.n_vocab); prob_.alloc(2);
    tk_ids_.alloc(kDraftK); tk_vals_.alloc(kDraftK);
    tok_dev_.alloc(W); pos_dev_.alloc(4); out_dev_.alloc(2);
    actq_.alloc(W * 4 * HC); actd_.alloc(W * 4 * HC / 32);
    acts_.alloc(W * 4 * HC / 16); acth_.alloc(W * 4 * HC);
    act_.q = actq_; act_.d = actd_; act_.s = acts_; act_.h = acth_;
    actq_b_.alloc(W * 4 * HC); actd_b_.alloc(W * 4 * HC / 32);
    acts_b_.alloc(W * 4 * HC / 16); acth_b_.alloc(W * 4 * HC);
    act_b_.q = actq_b_; act_b_.d = actd_b_; act_b_.s = acts_b_; act_b_.h = acth_b_;
    mixq_.alloc(W * E); mixd_.alloc(W * E / 32); mixs_.alloc(W * E / 16); mixh_.alloc(W * E);
    mixact_.q = mixq_; mixact_.d = mixd_; mixact_.s = mixs_; mixact_.h = mixh_;
    // K/V cells per conversation slot: address space for the whole context, mapped as it grows (ensure_ctx)
    const size_t kv = (size_t) max_ctx * c.n_head_kv * kv_row_halves(c.head_dim);
    slots_ = std::vector<Slot>(std::max(1, slots));
    if (sparse_) max_blocks_ = max_ctx / qsh_.ratio + 1;
    for (Slot & sl : slots_) {
        sl.kv_k.reserve(kv * sizeof(half), budget, "MTP KV");
        sl.kv_v.reserve(kv * sizeof(half), budget, "MTP KV");
        sl.kc.view(sl.kv_k.as<half>(), kv);
        sl.vc.view(sl.kv_v.as<half>(), kv);
        if (sparse_) {
            sl.kv_raw.reserve((size_t) max_ctx * c.idx_dim * sizeof(half), budget, "MTP indexer keys");
            sl.kv_pool.reserve((size_t) max_blocks_ * c.idx_dim * sizeof(float), budget, "MTP indexer keys");
            sl.kraw.view(sl.kv_raw.as<half>(), (size_t) max_ctx * c.idx_dim);
            sl.pooled.view(sl.kv_pool.as<float>(), (size_t) max_blocks_ * c.idx_dim);
        }
    }
    cur_ = &slots_[0];
    if (sparse_) {
        ik_.alloc((size_t) W * c.idx_dim);
        iq_.alloc((size_t) W * c.idx_heads * c.idx_dim);
        scores_.alloc((size_t) max_blocks_);
        sel_.alloc((size_t) qsh_.top_blocks);
        nsel_.alloc(1);
    }
    hits_buf_.alloc(sizeof(HitList));
    gu_buf_.alloc((size_t) kMaxRouted * W * 2 * F);
    hq_buf_.alloc((size_t) kMaxRouted * W * F);
    hd_buf_.alloc((size_t) kMaxRouted * W * F / 32);
    part_buf_.alloc((size_t) kMaxRouted * W * E);
    moes_.hits = (HitList *) hits_buf_.p;
    moes_.gu = gu_buf_; moes_.hq = hq_buf_; moes_.hd = hd_buf_; moes_.part = part_buf_;
    seq_dev_.alloc(1);
    CUDA_CHECK(cudaHostAlloc((void **) &msg_, MoeMsg::bytes(E), cudaHostAllocMapped));
    memset((void *) msg_, 0, MoeMsg::bytes(E));
    CUDA_CHECK(cudaHostAlloc((void **) &h_io_, 64, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_prob_, 64, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_tk_ids_, kDraftK * sizeof(int32_t), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_tk_vals_, kDraftK * sizeof(float), cudaHostAllocMapped));
    kv_cell_bytes_ = (size_t) c.n_head_kv * kv_row_halves(c.head_dim) * sizeof(half);
    // optional draft vocabulary: the head rows of a token subset
    if (!draft_vocab.empty()) {
        FILE * f = fopen(draft_vocab.c_str(), "rb");
        if (f) {
            std::vector<int32_t> ids;
            int32_t v;
            while (fread(&v, 4, 1, f) == 1)
                if (v >= 0 && v < c.n_vocab) ids.push_back(v);
            fclose(f);
            const QMat & H = main.output;
            // The draft head's rows re-quantized to Q4_K (BNK_DRAFT_HEAD=TYPE another type, =keep the model's own):
            // they are read once per draft step (Q6_K: ~300 MB, 0.33 ms of a 0.82 ms step; Q4_K: step 0.72 ms, the
            // same acceptance, ~1.5 s more to load). Drafts only propose; the main model decides.
            const char * dh = getenv("BNK_DRAFT_HEAD") ? getenv("BNK_DRAFT_HEAD") : "q4_K";
            const TensorRef * ht = main.gguf.find("output.weight");
            int dt = -1;
            for (int t = 0; t < GGML_TYPE_COUNT; ++t)
                if (ggml_get_type_traits((ggml_type) t)->type_name && !strcmp(ggml_type_name((ggml_type) t), dh)) dt = t;
            if (dt >= 0 && (!r_supported(dt) || (ht && (int) ht->type == dt) || (ht && ht->ne[0] % 256))) dt = -1;
            if (!ids.empty() && ht && dt >= 0 && ggml_get_type_traits((ggml_type) ht->type)->to_float) {
                n_dvocab_ = (int) ids.size();
                CUDA_CHECK(cudaMalloc(&dvocab_, ids.size() * 4));
                allocs_.push_back(dvocab_);
                CUDA_CHECK(cudaMemcpy(dvocab_, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
                const int64_t cols = ht->ne[0], n = (int64_t) ids.size();
                const size_t rb = ggml_row_size((ggml_type) dt, cols);
                std::vector<uint8_t> q(rb * n);
                const auto * tr = ggml_get_type_traits((ggml_type) ht->type);
                const int nth = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
                std::vector<std::thread> th;
                for (int w = 0; w < nth; ++w)
                    th.emplace_back([&, w]() {
                        std::vector<float> f((size_t) cols * 64);
                        for (int64_t r0 = (int64_t) w * 64; r0 < n; r0 += (int64_t) nth * 64) {
                            const int64_t m = std::min<int64_t>(64, n - r0);
                            for (int64_t i = 0; i < m; ++i)
                                tr->to_float(ht->data + (size_t) ids[r0 + i] * ht->row_bytes(), f.data() + i * cols, cols);
                            ggml_quantize_chunk((ggml_type) dt, f.data(), q.data() + (size_t) r0 * rb, 0, m, cols, nullptr);
                        }
                    });
                for (auto & t : th) t.join();
                void * d;
                dhead_ = upload_matrix(q.data(), dt, n, cols, rb, true, &d);
                allocs_.push_back(d);
                vram_ += dhead_.row_bytes * n;
            } else if (!ids.empty() && H.row_bytes % 16 == 0) {
                n_dvocab_ = (int) ids.size();
                CUDA_CHECK(cudaMalloc(&dvocab_, ids.size() * 4));
                allocs_.push_back(dvocab_);
                CUDA_CHECK(cudaMemcpy(dvocab_, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
                void * d;
                CUDA_CHECK(cudaMalloc(&d, H.row_bytes * ids.size()));
                allocs_.push_back(d);
                gather_bytes_rows((const uint8_t *) H.data, H.row_bytes, dvocab_, n_dvocab_, (uint8_t *) d, nullptr);
                CUDA_CHECK(cudaDeviceSynchronize());
                dhead_ = H;
                dhead_.data = d;
                dhead_.rows = n_dvocab_;
                vram_ += H.row_bytes * ids.size();
            }
        }
    }
    // Full-vocabulary Q4_K draft head when no --draft-vocab subset was given: halves head GEMV bandwidth (~0.33 GiB
    // VRAM on 248K vocab) with zero vocabulary truncation and identical acceptance (the main model still verifies).
    const bool want_q4_head = !dhead_.valid() && (!getenv("BNK_MTP_Q4_HEAD") || atoi(getenv("BNK_MTP_Q4_HEAD")) != 0);
    if (want_q4_head) {
        const char * dh = getenv("BNK_DRAFT_HEAD") ? getenv("BNK_DRAFT_HEAD") : "q4_K";
        const TensorRef * ht = main.gguf.find("output.weight");
        int dt = -1;
        for (int t = 0; t < GGML_TYPE_COUNT; ++t)
            if (ggml_get_type_traits((ggml_type) t)->type_name && !strcmp(ggml_type_name((ggml_type) t), dh)) dt = t;
        if (dt >= 0 && (!r_supported(dt) || !ht || (int) ht->type == dt || ht->ne[0] % 256)) dt = -1;
        if (dt >= 0 && ht && ggml_get_type_traits((ggml_type) ht->type)->to_float) {
            const int64_t cols = ht->ne[0], n = ht->nrows();
            const size_t rb = ggml_row_size((ggml_type) dt, cols);
            size_t vfree = 0, vtotal = 0;
            cudaMemGetInfo(&vfree, &vtotal);
            if (rb < ht->row_bytes() && vfree > rb * (size_t) n + (4ULL << 30)) {
                std::vector<uint8_t> q(rb * (size_t) n);
                const auto * tr = ggml_get_type_traits((ggml_type) ht->type);
                const int nth = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
                std::vector<std::thread> th;
                for (int w = 0; w < nth; ++w)
                    th.emplace_back([&, w]() {
                        std::vector<float> f((size_t) cols * 64);
                        for (int64_t r0 = (int64_t) w * 64; r0 < n; r0 += (int64_t) nth * 64) {
                            const int64_t m = std::min<int64_t>(64, n - r0);
                            for (int64_t i = 0; i < m; ++i)
                                tr->to_float(ht->data + (size_t) (r0 + i) * ht->row_bytes(), f.data() + i * cols, cols);
                            ggml_quantize_chunk((ggml_type) dt, f.data(), q.data() + (size_t) r0 * rb, 0, m, cols, nullptr);
                        }
                    });
                for (auto & t : th) t.join();
                void * d = nullptr;
                dhead_ = upload_matrix(q.data(), dt, n, cols, rb, true, &d);
                allocs_.push_back(d);
                vram_ += dhead_.row_bytes * (size_t) n;
            }
        }
    }
    loaded_ = true;
    if (verbose)
        fprintf(stderr, "bnk: MTP draft layer: %.2f GiB of VRAM, draft head over %s tokens%s\n", vram_ / 1073741824.0,
                n_dvocab_ ? std::to_string(n_dvocab_).c_str() : "all",
                dhead_.valid() && !n_dvocab_ ? " (Q4_K)" : "");
}

void MtpLayer::hc_pre(const HcWeights & w, float * res, int T, bool inject, float * mixed, float * inj,
                      const float * comb_out, const float * comb_inj) {
    const Config & c = main_->cfg;
    const int E = c.n_embd, HC = c.hc_dim();
    if (!is_float_format(w.down.type)) {
        hc_norm_q(res, (const float *) w.norm.data, xn_, T, c.hc, E, c.rms_eps, act_, st_, comb_out, comb_inj);
        mtp_gemv_q(w.down, act_, xn_, HC, T, lo_, c.hc_rank, st_);
    } else {
        hc_norm_comb(res, (const float *) w.norm.data, xn_, T, c.hc, E, c.rms_eps, st_, comb_out, comb_inj);
        gemv_auto(w.down, xn_, HC, T, lo_, c.hc_rank, false, act_, st_);
    }
    if (inject) mtp_gemv_q(w.inject, act_, xn_, HC, T, inj, c.hc, st_);
    silu_scale(lo_, (int64_t) T * c.hc_rank, 1.f / c.hc, st_);
    gemv_auto(w.up, lo_, c.hc_rank, T, gpre_, HC, false, act_, st_);
    hc_mix_q(xn_, gpre_, mixed, T, c.hc, E, mixact_, st_);
}

float MtpLayer::temp_scale_for(int step_idx) const {
    if (temp_scales_.empty()) return 1.f;
    const int i = std::min(step_idx, (int) temp_scales_.size() - 1);
    return temp_scales_[i];
}

int32_t MtpLayer::sample_from_topk(Slot & sl, int step_idx, const int32_t * ids, const float * vals,
                                   std::vector<std::pair<int32_t, float>> & q, float * conf_out) {
    std::pair<int32_t, float> top[kDraftK];
    for (int i = 0; i < kDraftK; ++i) top[i] = {ids[i], vals[i]};
    std::sort(top, top + kDraftK, [](const auto & a, const auto & b) {
        return a.second > b.second || (a.second == b.second && a.first < b.first);
    });
    const float scale = temp_scale_for(step_idx);
    if (sl.sp.greedy() || scale <= 0.f) {
        // Greedy point mass at this step: leave q empty so verifier treats it as point mass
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
    if (conf_out) {
        static const char * cmode = getenv("BNK_MTP_CONF");
        if (cmode && !strcmp(cmode, "one")) {
            *conf_out = 1.f;
        } else if (cmode && !strcmp(cmode, "prob")) {
            float pt = 0.f;
            for (const auto & c : q) if (c.first == tok) { pt = c.second; break; }
            *conf_out = pt;
        } else if (cmode && !strcmp(cmode, "max")) {
            *conf_out = q.empty() ? 0.f : q[0].second;
        } else {
            *conf_out = q.empty() ? 0.f : q[0].second;
        }
    }
    return tok;
}

void MtpLayer::sync_async() {
    if (!async_pending_) return;
    DeviceScope ds(dev_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    async_pending_ = false;
}

void MtpLayer::after_main() {
    CUDA_CHECK(cudaEventRecord(main_ev_, main_st_));
    CUDA_CHECK(cudaStreamWaitEvent(st_, main_ev_, 0));
}

int MtpLayer::run(const float * R_rows, const int32_t * next_tokens, int n, int cell0, bool draft, float * prob) {
    DeviceScope ds(dev_);
    if (n < 1 || n > kMaxWindow) throw std::runtime_error("mtp: bad row count");
    const int HC = main_->cfg.hc_dim();
    sync_async();
    cur_->dists.clear();
    after_main();   // the rows come from the main model's last forward (and its commit, queued before)
    // no stream sync here: the pinned inputs below are read only by this layer's graphs, and forward() waits for
    // each of those; whatever else is queued (the main model's commit) runs first, in stream order
    CUDA_CHECK(cudaMemcpyAsync(Rin_.p, R_rows, (size_t) n * HC * 4, cudaMemcpyDeviceToDevice, st_));
    if (!draft) {
        // Ensure main_st_ cannot overwrite R_rows before Rin_ copy completes, so the !draft graph can run async.
        CUDA_CHECK(cudaEventRecord(main_ev_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(main_st_, main_ev_, 0));
    }
    memcpy(h_io_ + 8, next_tokens, n * 4);
    return forward(n, cell0, draft, false, prob);
}

void MtpLayer::feed_prompt(const float * R_rows, const int32_t * next_tokens, int n, int cell0, Gemm & gemm,
                           const PromptScratch & s, cudaStream_t st) {
    if (n <= 0) return;
    DeviceScope ds(dev_);
    sync_async();
    if (cell0 + n > max_ctx_) throw std::runtime_error("mtp: context full");
    const Config & c = main_->cfg;
    const int E = c.n_embd, HC = c.hc_dim(), Hkv = c.n_head_kv, D = c.head_dim;
    const int step = std::max(1, s.max_rows);
    for (int r0 = 0; r0 < n; r0 += step) {
        const int m = std::min(step, n - r0);
        h_io_[16] = cell0 + r0;
        CUDA_CHECK(cudaMemcpyAsync(pos_dev_.p, h_io_ + 16, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(s.tok, next_tokens + r0, (size_t) m * 4, cudaMemcpyHostToDevice, st));
        dequant_gather(main_->tok_embd, s.tok, m, s.emb, st);
        rmsnorm_rows(s.emb, w_emb_, s.en, m, E, E, E, c.rms_eps, st);
        gemm.run(fc_emb_, s.en, E, m, s.e2, E);
        rmsnorm_rows(R_rows + (size_t) r0 * HC, w_hid_, s.hn, m, HC, HC, HC, c.rms_eps, st);
        gemm.run(fc_hid_, s.hn, E, m * c.hc, s.R, E);
        add_bcast_streams(s.R, s.e2, m, c.hc, E, st);
        hc_norm_h(s.R, (const float *) hc_attn_.norm.data, s.hn, gemm.xbuf(), m, c.hc, E, c.rms_eps, st);
        gemm.run_h(hc_attn_.down, gemm.xbuf(), HC, m, s.lo, c.hc_rank);
        silu_scale(s.lo, (int64_t) m * c.hc_rank, 1.f / c.hc, st);
        gemm.run(hc_attn_.up, s.lo, c.hc_rank, m, s.gpre, HC);
        hc_mix_h(s.hn, s.gpre, s.mixed, gemm.xbuf(), m, c.hc, E, st);
        gemm.run_h(wk_, gemm.xbuf(), E, m, s.k, Hkv * D);
        gemm.run_h(wv_, gemm.xbuf(), E, m, s.v, Hkv * D);
        attn_prep(nullptr, s.k, s.v, q_norm_, k_norm_, nullptr, cur_->kc, cur_->vc, m, 0, Hkv, D, c.n_rot,
                  c.rope_base, pos_dev_.p, c.rms_eps, st);
        if (sparse_) {
            gemm.run_h(idx_k_, gemm.xbuf(), E, m, s.ik, c.idx_dim);
            qsa_store_keys(s.ik, cur_->kraw, m, c.idx_dim, pos_dev_.p, st);
            qsa_pool(cur_->kraw, idx_k_norm_, cur_->pooled, m, qsh_, pos_dev_.p, st);
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
    }
}

int MtpLayer::step(int32_t tok, int cell, float * prob) {
    DeviceScope ds(dev_);
    sync_async();
    h_io_[8] = tok;
    return forward(1, cell, true, true, prob);
}

int MtpLayer::forward(int n, int cell0, bool draft, bool from_R, float * prob) {
    const double t0 = now_ms();
    if (cell0 + n > max_ctx_) throw std::runtime_error("mtp: context full");
    const bool stoch = draft && slot_stochastic(*cur_);
    h_io_[16] = cell0;
    h_io_[17] = cell0 + n - 1;
    cudaGraphExec_t & g = from_R ? cur_->step_graphs[stoch ? 1 : 0]
                                 : cur_->graphs[n][!draft ? 0 : (stoch ? 2 : 1)];
    if (!g) {
        cudaGraph_t gr;
        CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        enqueue(n, draft, from_R, stoch);
        CUDA_CHECK(cudaStreamEndCapture(st_, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&g, gr, 0));
        cudaGraphDestroy(gr);
    }
    CUDA_CHECK(cudaGraphLaunch(g, st_));
    if (!draft) {
        async_pending_ = true;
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

// The layer for n rows (window inputs read from pinned memory, so the graph replays with new values).
void MtpLayer::enqueue(int n, bool draft, bool from_R, bool stoch) {
    const Config & c = main_->cfg;
    const int E = c.n_embd, HC = c.hc_dim(), H = c.n_head, Hkv = c.n_head_kv, D = c.head_dim;
    const float * Rsrc = from_R ? R_.p : Rin_.p;
    CUDA_CHECK(cudaMemcpyAsync(pos_dev_.p, h_io_ + 16, 8, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(tok_dev_.p, h_io_ + 8, n * 4, cudaMemcpyHostToDevice, st_));

    // the two input branches (overlapped across st_ and sb_)
    if (use_side_stream_) {
        CUDA_CHECK(cudaEventRecord(ev_fork_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(sb_, ev_fork_, 0));
        dequant_gather(main_->tok_embd, tok_dev_, n, emb_, st_);
        rmsnorm_rows(emb_, w_emb_, en_, n, E, E, E, c.rms_eps, st_);
        gemv_auto(fc_emb_, en_, E, n, e2_, E, false, act_, st_);
        rmsnorm_rows(Rsrc, w_hid_, hn_, n, HC, HC, HC, c.rms_eps, sb_);
        for (int r0 = 0; r0 < n * c.hc; r0 += kMaxWindow) {
            const int rr = std::min(kMaxWindow, n * c.hc - r0);
            gemv_auto(fc_hid_, hn_.p + (size_t) r0 * E, E, rr, R_.p + (size_t) r0 * E, E, false, act_b_, sb_);
        }
        CUDA_CHECK(cudaEventRecord(ev_join_, sb_));
        CUDA_CHECK(cudaStreamWaitEvent(st_, ev_join_, 0));
    } else {
        dequant_gather(main_->tok_embd, tok_dev_, n, emb_, st_);
        rmsnorm_rows(emb_, w_emb_, en_, n, E, E, E, c.rms_eps, st_);
        gemv_auto(fc_emb_, en_, E, n, e2_, E, false, act_, st_);
        rmsnorm_rows(Rsrc, w_hid_, hn_, n, HC, HC, HC, c.rms_eps, st_);
        for (int r0 = 0; r0 < n * c.hc; r0 += kMaxWindow) {
            const int rr = std::min(kMaxWindow, n * c.hc - r0);
            gemv_auto(fc_hid_, hn_.p + (size_t) r0 * E, E, rr, R_.p + (size_t) r0 * E, E, false, act_, st_);
        }
    }
    add_bcast_streams(R_, e2_, n, c.hc, E, st_);
    // Cache-only updates need K/V and index keys. Query and residual injection are used only for the last row when drafting.
    hc_pre(hc_attn_, R_, n, draft, mixed_, inj_);
    const bool overlap_qsa = use_side_stream_ && draft && n == 1 && sparse_ && idx_qk_.valid();
    if (overlap_qsa) {
        CUDA_CHECK(cudaEventRecord(ev_fork_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(sb_, ev_fork_, 0));
    }
    if (draft && n == 1) mtp_gemv_mq(wq_, mixact_, mixed_, E, 1, qfull_, H * D * 2, st_);
    if (wkv_.valid()) mtp_gemv_mq(wkv_, mixact_, mixed_, E, n, k_, Hkv * D, st_, GemvSplit{Hkv * D, v_, Hkv * D});
    else {
        mtp_gemv_mq(wk_, mixact_, mixed_, E, n, k_, Hkv * D, st_);
        mtp_gemv_mq(wv_, mixact_, mixed_, E, n, v_, Hkv * D, st_);
    }
    attn_prep(draft && n == 1 ? qfull_.p : nullptr, k_, v_, q_norm_, k_norm_, draft && n == 1 ? q_.p : nullptr,
              cur_->kc, cur_->vc, n, (draft && n == 1) ? H : 0, Hkv, D, c.n_rot, c.rope_base, pos_dev_.p, c.rms_eps, st_);
    if (overlap_qsa) {
        const int nq = c.idx_heads * c.idx_dim;
        mtp_gemv_mq(idx_qk_, mixact_, mixed_, E, 1, iq_, nq, sb_, GemvSplit{nq, ik_, c.idx_dim});
        qsa_store_keys(ik_, cur_->kraw, 1, c.idx_dim, pos_dev_.p, sb_);
        qsa_pool(cur_->kraw, idx_k_norm_, cur_->pooled, 1, qsh_, pos_dev_.p, sb_);
        qsa_queries(iq_, idx_q_norm_, 1, qsh_, pos_dev_.p + 1, sb_);
        qsa_select(iq_, cur_->pooled, scores_, max_blocks_, sel_, nsel_, 1, qsh_, pos_dev_.p + 1, 0, sb_);
        CUDA_CHECK(cudaEventRecord(ev_join_, sb_));
        CUDA_CHECK(cudaStreamWaitEvent(st_, ev_join_, 0));
    } else if (sparse_) {  // index keys of every row (pooled blocks that end in the window), plus query when n == 1 && draft
        if (draft && n == 1 && idx_qk_.valid()) {
            const int nq = c.idx_heads * c.idx_dim;
            mtp_gemv_mq(idx_qk_, mixact_, mixed_, E, 1, iq_, nq, st_, GemvSplit{nq, ik_, c.idx_dim});
        } else {
            mtp_gemv_mq(idx_k_, mixact_, mixed_, E, n, ik_, c.idx_dim, st_);
        }
        qsa_store_keys(ik_, cur_->kraw, n, c.idx_dim, pos_dev_.p, st_);
        qsa_pool(cur_->kraw, idx_k_norm_, cur_->pooled, n, qsh_, pos_dev_.p, st_);
    }
    if (!draft) return;
    // the rest of the layer on the last row only (for n > 1, skip wq_ and Q-prep on rows 0..n-2)
    const int L = n - 1;
    float * RL = R_.p + (size_t) L * HC;
    const float * mL = mixed_.p + (size_t) L * E;
    const ActQ8 mixL = act_row_view(mixact_, L, 1);
    if (n > 1) {
        mtp_gemv_mq(wq_, mixL, mL, E, 1, qfull_, H * D * 2, st_);
        attn_prep(qfull_, nullptr, nullptr, q_norm_, nullptr, q_, nullptr, nullptr, 1, H, 0, D, c.n_rot, c.rope_base,
                  pos_dev_.p + 1, c.rms_eps, st_);
    }
    if (sparse_) {
        if (!overlap_qsa) {
            // the draft row attends to the blocks its indexer selects, plus its tail (dense while the context is short)
            if (n > 1 || !idx_qk_.valid()) mtp_gemv_mq(idx_q_, mixL, mL, E, 1, iq_, c.idx_heads * c.idx_dim, st_);
            qsa_queries(iq_, idx_q_norm_, 1, qsh_, pos_dev_.p + 1, st_);
            qsa_select(iq_, cur_->pooled, scores_, max_blocks_, sel_, nsel_, 1, qsh_, pos_dev_.p + 1, 0, st_);
        }
        qsa_attention(q_, cur_->kc, cur_->vc, qfull_, sel_, nsel_, attn_o_, 1,
                      qsh_, pos_dev_.p + 1, 1.f / sqrtf((float) D), attn_scratch_, st_);
    } else {
        attention(q_, cur_->kc, cur_->vc, qfull_, attn_o_, 1, H, Hkv, D,
                  pos_dev_.p + 1, 1.f / sqrtf((float) D), attn_scratch_, st_);
    }
    gemv_auto(wo_, attn_o_, H * D, 1, bo_, E, false, act_, st_);
    // Fuse hc_combine(RL, bo_, inj_[L]) into hc_pre(hc_mlp_, RL)
    hc_pre(hc_mlp_, RL, 1, true, mixed_, inj2_, bo_, inj_.p + (size_t) L * c.hc);
    // MoE: routed experts on st_, shared expert overlapped on sb_ (both read mixact_/mixed_ only)
    if (use_side_stream_) {
        CUDA_CHECK(cudaEventRecord(ev_fork_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(sb_, ev_fork_, 0));
    }
    mtp_gemv_mq(router_, mixact_, mixed_, E, 1, rlog_, c.n_expert, st_);
    moe_route_plan(rlog_, c.n_expert, c.expert_weights_scale, ids_.p, rw_.p, 1, c.n_expert_used, moe_, moes_,
                   nullptr, mixed_, E, seq_dev_, nullptr, st_);
    moe_hits(moe_, moes_, mixact_, 1, c.n_expert_used, E, c.n_ff_exp, st_);
    cudaStream_t sh_st = use_side_stream_ ? sb_ : st_;
    ActQ8 & sh_act = use_side_stream_ ? act_b_ : act_;
    if (sh_gu_.valid())
        mtp_gemv_mq(sh_gu_, mixact_, mixed_, E, 1, sg_, c.n_ff_shexp, sh_st, GemvSplit{c.n_ff_shexp, su_, c.n_ff_shexp});
    else {
        mtp_gemv_mq(sh_gate_, mixact_, mixed_, E, 1, sg_, c.n_ff_shexp, sh_st);
        mtp_gemv_mq(sh_up_, mixact_, mixed_, E, 1, su_, c.n_ff_shexp, sh_st);
    }
    if (!is_float_format(sh_down_.type) && !use_ref_gemv()) {
        quantize_act_silu_mul(sg_, su_, c.n_ff_shexp, 1, c.n_ff_shexp, sh_act, sh_st);
        gemv(sh_down_, &sh_act, nullptr, 0, 1, shared_, E, false, sh_st);
    } else {
        silu_mul(sg_, su_, sh_, c.n_ff_shexp, sh_st);
        gemv_auto(sh_down_, sh_, c.n_ff_shexp, 1, shared_, E, false, sh_act, sh_st);
    }
    mtp_gemv_mq(sh_gate_inp_, mixact_, mixed_, E, 1, sgate_, 1, sh_st);
    if (use_side_stream_) {
        CUDA_CHECK(cudaEventRecord(ev_join_, sb_));
        CUDA_CHECK(cudaStreamWaitEvent(st_, ev_join_, 0));
    }
    moe_reduce(moes_, nullptr, shared_, sgate_, y_, 1, c.n_expert_used, E, st_, nullptr, true);
    // Fuse hc_combine(RL, y_, inj2_) into hc_pre(hc_mix_, RL), then keep R_ = RL for next step
    hc_pre(hc_mix_, RL, 1, false, sample_, nullptr, y_, inj2_);
    if (L > 0) copy_f32(R_, RL, HC, st_);
    const QMat & head = dhead_.valid() ? dhead_ : main_->output;
    mtp_gemv_mq(head, mixact_, sample_, E, 1, logits_, (int) head.rows, st_);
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

// ---------------------------------------------------------------------------------------------- batched drafting
// Several conversations' drafter passes in one forward. Each item contributes n rows (K/V for all of them in its own
// slot); its last row is its draft row. The draft rows (one per item) then run the rest of the layer, the MoE and the
// head together. Rows are at most kMaxWindow in all (the main model's batched window bounds them).

// buffers for up to kMaxWindow draft rows, allocated once (before any capture and before the inputs are staged)
void MtpLayer::ensure_multi() {
    if (h_multi_) return;
    const Config & c = main_->cfg;
    const int E = c.n_embd, HC = c.hc_dim(), W = kMaxWindow;
    const int V = n_dvocab_ ? n_dvocab_ : c.n_vocab;
    Dres_.alloc(W * HC); dmix_.alloc(W * E); dinj_.alloc(W * c.hc); dinj2_.alloc(W * c.hc);
    dattn_.alloc(W * c.n_head * c.head_dim); dbo_.alloc(W * E); drlog_.alloc(W * c.n_expert);
    drw_.alloc(W * c.n_expert_used); dids_.alloc(W * c.n_expert_used); dsg_.alloc(W * c.n_ff_shexp);
    dsu_.alloc(W * c.n_ff_shexp); dsh_.alloc(W * c.n_ff_shexp); dsgate_.alloc(W); dshared_.alloc(W * E);
    dy_.alloc(W * E); dsample_.alloc(W * E); dlogits_.alloc((size_t) W * V); dprob_.alloc(W); dout_.alloc(W);
    dtk_ids_.alloc((size_t) W * kDraftK); dtk_vals_.alloc((size_t) W * kDraftK);
    mpos_.alloc(2 * W);
    if (sparse_) diq_.alloc((size_t) W * c.idx_heads * c.idx_dim);
    CUDA_CHECK(cudaHostAlloc((void **) &h_multi_, 32 * 4, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_mprob_, 8 * 4, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_mtk_ids_, (size_t) W * kDraftK * sizeof(int32_t), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc((void **) &h_mtk_vals_, (size_t) W * kDraftK * sizeof(float), cudaHostAllocMapped));
}

void MtpLayer::run_multi(const std::vector<RunItem> & items, int32_t * tok_out, float * prob_out) {
    DeviceScope ds(dev_);
    sync_async();
    ensure_multi();
    const int HC = main_->cfg.hc_dim();
    std::vector<MItem> mi;
    int r = 0;
    after_main();
    for (const auto & it : items) {
        CUDA_CHECK(cudaMemcpyAsync(Rin_.p + (size_t) r * HC, it.R_rows, (size_t) it.n * HC * 4, cudaMemcpyDeviceToDevice, st_));
        memcpy(h_multi_ + r, it.tokens, it.n * 4);
        mi.push_back({it.slot, it.n, it.cell0});
        r += it.n;
    }
    if (r > kMaxWindow) throw std::runtime_error("mtp: more than kMaxWindow rows");
    forward_multi(mi, false, tok_out, prob_out);
}

void MtpLayer::step_multi(const std::vector<StepItem> & items, int32_t * tok_out, float * prob_out) {
    DeviceScope ds(dev_);
    sync_async();
    ensure_multi();
    const int HC = main_->cfg.hc_dim();
    std::vector<MItem> mi;
    for (size_t i = 0; i < items.size(); ++i) {
        const StepItem & it = items[i];
        // the item's draft residual from the previous call (its row in Dres_) is this step's hidden input
        CUDA_CHECK(cudaMemcpyAsync(Rin_.p + i * HC, Dres_.p + (size_t) it.prev * HC, (size_t) HC * 4,
                                   cudaMemcpyDeviceToDevice, st_));
        h_multi_[i] = it.tok;
        mi.push_back({multi_slots_.at(it.prev), 1, it.cell});
    }
    forward_multi(mi, true, tok_out, prob_out);
}

void MtpLayer::forward_multi(const std::vector<MItem> & items, bool is_step, int32_t * tok_out, float * prob_out) {
    const double t0 = now_ms();
    const int S = (int) items.size();
    if (S < 1 || S > kMaxWindow) throw std::runtime_error("mtp: bad batch");
    bool stoch = false;
    for (int i = 0; i < S; ++i)
        if (slot_stochastic(slots_.at(items[i].slot))) { stoch = true; break; }
    std::vector<int> key;
    key.push_back(stoch ? 1 : 0);
    for (int i = 0; i < S; ++i) {
        const MItem & it = items[i];
        if (it.cell0 + it.n > max_ctx_) throw std::runtime_error("mtp: context full");
        h_multi_[8 + 2 * i] = it.cell0;
        h_multi_[8 + 2 * i + 1] = it.cell0 + it.n - 1;
        key.push_back(it.slot);
        key.push_back(it.n);
    }
    MGraph & g = mgraphs_[key];
    if (!g.exec) {
        while (mgraphs_.size() > 48) {   // least recently used layouts go (each graph holds device memory)
            auto lru = mgraphs_.end();
            for (auto it = mgraphs_.begin(); it != mgraphs_.end(); ++it)
                if (it->second.exec && (lru == mgraphs_.end() || it->second.used < lru->second.used)) lru = it;
            if (lru == mgraphs_.end()) break;
            cudaGraphExecDestroy(lru->second.exec);
            mgraphs_.erase(lru);
        }
        cudaGraph_t gr;
        CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        enqueue_multi(items, stoch);
        CUDA_CHECK(cudaStreamEndCapture(st_, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&g.exec, gr, 0));
        cudaGraphDestroy(gr);
    }
    g.used = ++mgraph_age_;
    CUDA_CHECK(cudaGraphLaunch(g.exec, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    multi_slots_.clear();
    for (const auto & it : items) multi_slots_.push_back(it.slot);
    for (int i = 0; i < S; ++i) {
        Slot & sl = slots_.at(items[i].slot);
        if (!is_step) sl.dists.clear();
        if (stoch) {
            const int step_idx = (int) sl.dists.size();
            sl.dists.emplace_back();
            tok_out[i] = sample_from_topk(sl, step_idx, h_mtk_ids_ + (size_t) i * kDraftK,
                                          h_mtk_vals_ + (size_t) i * kDraftK, sl.dists.back(), &prob_out[i]);
        } else {
            tok_out[i] = h_multi_[24 + i];
            prob_out[i] = h_mprob_[i];
        }
    }
    ms += now_ms() - t0;
    calls += S;
}

void MtpLayer::enqueue_multi(const std::vector<MItem> & items, bool stoch) {
    const Config & c = main_->cfg;
    const int E = c.n_embd, HC = c.hc_dim(), H = c.n_head, Hkv = c.n_head_kv, D = c.head_dim;
    const int S = (int) items.size();
    int N = 0;
    std::vector<int> r0(S), last(S);
    for (int i = 0; i < S; ++i) {
        r0[i] = N;
        N += items[i].n;
        last[i] = N - 1;
    }
    CUDA_CHECK(cudaMemcpyAsync(mpos_.p, h_multi_ + 8, 2 * S * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(tok_dev_.p, h_multi_, N * 4, cudaMemcpyHostToDevice, st_));

    // the two input branches, every row
    dequant_gather(main_->tok_embd, tok_dev_, N, emb_, st_);
    rmsnorm_rows(emb_, w_emb_, en_, N, E, E, E, c.rms_eps, st_);
    gemv_auto(fc_emb_, en_, E, N, e2_, E, false, act_, st_);
    rmsnorm_rows(Rin_, w_hid_, hn_, N, HC, HC, HC, c.rms_eps, st_);
    for (int q0 = 0; q0 < N * c.hc; q0 += kMaxWindow) {
        const int rr = std::min(kMaxWindow, N * c.hc - q0);
        gemv_auto(fc_hid_, hn_.p + (size_t) q0 * E, E, rr, R_.p + (size_t) q0 * E, E, false, act_, st_);
    }
    add_bcast_streams(R_, e2_, N, c.hc, E, st_);
    // attention hyper-connection and K/V for every row, into each item's own slot
    hc_pre(hc_attn_, R_, N, true, mixed_, inj_);
    mtp_gemv_mq(wq_, mixact_, mixed_, E, N, qfull_, H * D * 2, st_);
    if (wkv_.valid()) mtp_gemv_mq(wkv_, mixact_, mixed_, E, N, k_, Hkv * D, st_, GemvSplit{Hkv * D, v_, Hkv * D});
    else {
        mtp_gemv_mq(wk_, mixact_, mixed_, E, N, k_, Hkv * D, st_);
        mtp_gemv_mq(wv_, mixact_, mixed_, E, N, v_, Hkv * D, st_);
    }
    if (sparse_) mtp_gemv_mq(idx_k_, mixact_, mixed_, E, N, ik_, c.idx_dim, st_);
    for (int i = 0; i < S; ++i) {
        Slot & sl = slots_.at(items[i].slot);
        const size_t r = (size_t) r0[i];
        attn_prep(qfull_.p + r * H * D * 2, k_.p + r * Hkv * D, v_.p + r * Hkv * D, q_norm_, k_norm_,
                  q_.p + r * H * D, sl.kc, sl.vc, items[i].n, H, Hkv, D, c.n_rot, c.rope_base, mpos_.p + 2 * i,
                  c.rms_eps, st_);
        if (sparse_) {
            qsa_store_keys(ik_.p + r * c.idx_dim, sl.kraw, items[i].n, c.idx_dim, mpos_.p + 2 * i, st_);
            qsa_pool(sl.kraw, idx_k_norm_, sl.pooled, items[i].n, qsh_, mpos_.p + 2 * i, st_);
        }
    }
    // the draft rows (each item's last) gathered: residual, mixed input, injection
    for (int i = 0; i < S; ++i) {
        copy_f32(Dres_.p + (size_t) i * HC, R_.p + (size_t) last[i] * HC, HC, st_);
        copy_f32(dmix_.p + (size_t) i * E, mixed_.p + (size_t) last[i] * E, E, st_);
        copy_f32(dinj_.p + (size_t) i * c.hc, inj_.p + (size_t) last[i] * c.hc, c.hc, st_);
    }
    if (sparse_) gemv_auto(idx_q_, dmix_, E, S, diq_, c.idx_heads * c.idx_dim, false, act_, st_);
    for (int i = 0; i < S; ++i) {
        Slot & sl = slots_.at(items[i].slot);
        const size_t L = (size_t) last[i];
        float * ao = dattn_.p + (size_t) i * H * D;
        if (sparse_) {
            float * iq = diq_.p + (size_t) i * c.idx_heads * c.idx_dim;
            qsa_queries(iq, idx_q_norm_, 1, qsh_, mpos_.p + 2 * i + 1, st_);
            qsa_select(iq, sl.pooled, scores_, max_blocks_, sel_, nsel_, 1, qsh_, mpos_.p + 2 * i + 1, 0, st_);
            qsa_attention(q_.p + L * H * D, sl.kc, sl.vc, qfull_.p + L * H * D * 2, sel_, nsel_, ao, 1, qsh_,
                          mpos_.p + 2 * i + 1, 1.f / sqrtf((float) D), attn_scratch_, st_);
        } else {
            attention(q_.p + L * H * D, sl.kc, sl.vc, qfull_.p + L * H * D * 2, ao, 1, H, Hkv, D, mpos_.p + 2 * i + 1,
                      1.f / sqrtf((float) D), attn_scratch_, st_);
        }
    }
    // the rest of the layer on the draft rows together
    gemv_auto(wo_, dattn_, H * D, S, dbo_, E, false, act_, st_);
    hc_pre(hc_mlp_, Dres_, S, true, dmix_, dinj2_, dbo_, dinj_);
    mtp_gemv_mq(router_, mixact_, dmix_, E, S, drlog_, c.n_expert, st_);
    moe_route_plan(drlog_, c.n_expert, c.expert_weights_scale, dids_.p, drw_.p, S, c.n_expert_used, moe_, moes_,
                   nullptr, dmix_, E, seq_dev_, nullptr, st_);
    moe_hits(moe_, moes_, mixact_, S, c.n_expert_used, E, c.n_ff_exp, st_);
    if (sh_gu_.valid())
        mtp_gemv_mq(sh_gu_, mixact_, dmix_, E, S, dsg_, c.n_ff_shexp, st_, GemvSplit{c.n_ff_shexp, dsu_, c.n_ff_shexp});
    else {
        mtp_gemv_mq(sh_gate_, mixact_, dmix_, E, S, dsg_, c.n_ff_shexp, st_);
        mtp_gemv_mq(sh_up_, mixact_, dmix_, E, S, dsu_, c.n_ff_shexp, st_);
    }
    if (!is_float_format(sh_down_.type) && !use_ref_gemv()) {
        quantize_act_silu_mul(dsg_, dsu_, c.n_ff_shexp, S, c.n_ff_shexp, act_, st_);
        gemv(sh_down_, &act_, nullptr, 0, S, dshared_, E, false, st_);
    } else {
        silu_mul(dsg_, dsu_, dsh_, (int64_t) S * c.n_ff_shexp, st_);
        gemv_auto(sh_down_, dsh_, c.n_ff_shexp, S, dshared_, E, false, act_, st_);
    }
    mtp_gemv_mq(sh_gate_inp_, mixact_, dmix_, E, S, dsgate_, 1, st_);
    moe_reduce(moes_, nullptr, dshared_, dsgate_, dy_, S, c.n_expert_used, E, st_, nullptr, true);
    hc_pre(hc_mix_, Dres_, S, false, dsample_, nullptr, dy_, dinj2_);
    const QMat & head = dhead_.valid() ? dhead_ : main_->output;
    mtp_gemv_mq(head, mixact_, dsample_, E, S, dlogits_, (int) head.rows, st_);
    if (stoch) {
        topk_rows(dlogits_, S, (int) head.rows, kDraftK, dtk_ids_, dtk_vals_, st_);
        if (n_dvocab_) map_ids(dtk_ids_, dvocab_, S * kDraftK, st_);
        CUDA_CHECK(cudaMemcpyAsync(h_mtk_ids_, dtk_ids_.p, (size_t) S * kDraftK * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(h_mtk_vals_, dtk_vals_.p, (size_t) S * kDraftK * sizeof(float), cudaMemcpyDeviceToHost, st_));
    } else {
        argmax_prob_rows(dlogits_, (int) head.rows, S, dout_, dprob_, st_);
        if (n_dvocab_) map_ids(dout_, dvocab_, S, st_);
        CUDA_CHECK(cudaMemcpyAsync(h_multi_ + 24, dout_.p, S * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(h_mprob_, dprob_.p, S * 4, cudaMemcpyDeviceToHost, st_));
    }
}

}  // namespace bnk
