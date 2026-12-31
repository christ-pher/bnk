#include "deepseek/ds_spark.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <algorithm>
#include <cmath>
#include <random>

#include "core/util.h"
#include "deepseek/ds_ops.h"
#include "ggml.h"
#include "kernels/ops.h"

namespace bnk {

DsSpark::~DsSpark() {
    for (auto & kv : graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto & kv : feed_graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
    if (vcp_ev_) cudaEventDestroy(vcp_ev_);
    if (vdone_ev_) cudaEventDestroy(vdone_ev_);
    if (vcp_st_) cudaStreamDestroy(vcp_st_);
    if (feed_ev_) cudaEventDestroy(feed_ev_);
    if (st_ && st_ != engine_st_) cudaStreamDestroy(st_);
    if (h_xp_) cudaFreeHost(h_xp_);
    if (h_outp_) cudaFreeHost(h_outp_);
    if (h_rwp_) cudaFreeHost(h_rwp_);
    if (h_ridsp_) cudaFreeHost(h_ridsp_);
    if (mail_) cudaFreeHost(mail_);
    if (h_vslot_of_) cudaFreeHost(h_vslot_of_);
    if (h_vcounts_) cudaFreeHost(h_vcounts_);
    if (h_spark_seq_) cudaFreeHost(h_spark_seq_);
    if (h_pos_) cudaFreeHost(h_pos_);
    if (h_feed_pos_) cudaFreeHost(h_feed_pos_);
    if (h_fed_lo_) cudaFreeHost(h_fed_lo_);
    if (h_ids_p_) cudaFreeHost(h_ids_p_);
    if (h_prev_p_) cudaFreeHost(h_prev_p_);
    if (h_mk_toks_p_) cudaFreeHost(h_mk_toks_p_);
    if (h_mk_confs_p_) cudaFreeHost(h_mk_confs_p_);
    if (h_mk_ids_p_) cudaFreeHost(h_mk_ids_p_);
    if (h_mk_vals_p_) cudaFreeHost(h_mk_vals_p_);
    if (h_mk_all_ids_p_) cudaFreeHost(h_mk_all_ids_p_);
    if (h_mk_all_cnts_p_) cudaFreeHost(h_mk_all_cnts_p_);
    if (h_mk_all_probs_p_) cudaFreeHost(h_mk_all_probs_p_);
    if (h_mk_u_p_) cudaFreeHost(h_mk_u_p_);
    if (h_mk_inv_temp_p_) cudaFreeHost(h_mk_inv_temp_p_);
    if (h_mk_cfg_p_) cudaFreeHost(h_mk_cfg_p_);
    if (main_kv_all_alloc_) cudaFree(main_kv_all_alloc_);
}

float DsSpark::conf_inv_temp_for(int step_idx) const {
    if (conf_temps_.empty()) return 1.f;
    const int i = std::min(step_idx, (int) conf_temps_.size() - 1);
    return 1.f / std::max(conf_temps_[i], 1e-3f);
}

float DsSpark::temp_scale_for(int step_idx) const {
    const auto & ts = (cur_ >= 0 && cur_ < (int) slots_.size() && !slots_[cur_].temp_scales.empty())
                          ? slots_[cur_].temp_scales
                          : temp_scales_;
    if (ts.empty()) return 1.f;
    const int i = std::min(step_idx, (int) ts.size() - 1);
    return ts[i];
}

QMat DsSpark::upload(const std::string & name, bool required) {
    const TensorRef * t = gguf_.find(name);
    if (!t) {
        if (required) throw std::runtime_error("dspark: missing tensor " + name);
        return QMat{};
    }
    const size_t before = main_->vram_dense_bytes;
    QMat m = main_->upload_tensor(*t, name);
    vram_bytes_ += main_->vram_dense_bytes - before;
    return m;
}

void DsSpark::load(const std::string & path, DsModel & m, CpuExpertPool & pool, int slots, int threads, cudaStream_t st,
                   bool verbose) {
    main_ = &m;
    pool_ = &pool;
    engine_st_ = st;
    CUDA_CHECK(cudaGetDevice(&dev_));
    // Own non-blocking stream so speculative chain_step() on la_worker_ never races on the engine's stage stream;
    // feed() syncs against engine_st_ via feed_ev_ before reading targets_dev_.
    CUDA_CHECK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&feed_ev_, cudaEventDisableTiming));
    gguf_.open(path);
    gguf_.prefetch({"_exps"});
    if (gguf_.get_str("general.architecture") != "dflash" || !gguf_.has_key("dflash.hyper_connection.single_pass"))
        throw std::runtime_error(path + " is not a DeepSeek-V4.1 DSpark draft (llama.cpp's DFLASH layout, tools/dspark_gguf.py)");
    const std::string a = "dflash.";
    // the drafter's hyper-parameters: the target's, with its own layers and expert counts; every stage window-only
    c_ = m.ds;
    c_.n_layer = (int) gguf_.get_u64(a + "block_count");
    c_.n_expert = (int) gguf_.get_u64(a + "expert_count");
    c_.n_used = (int) gguf_.get_u64(a + "expert_used_count");
    c_.n_ff = (int) gguf_.get_u64(a + "expert_feed_forward_length", m.ds.n_ff);
    c_.route_scale = (float) gguf_.get_f64(a + "expert_weights_scale", m.ds.route_scale);
    c_.route_norm = gguf_.get_bool(a + "expert_weights_norm", m.ds.route_norm);
    c_.window = (int) gguf_.get_u64(a + "attention.sliding_window", m.ds.window);
    if (c_.window == m.ds.window + 1) c_.window = m.ds.window;   // llama.cpp adds one for its mask row
    c_.ratio.assign(c_.n_layer, 0);
    c_.kv_src.assign(c_.n_layer, -1);
    c_.topk_src.assign(c_.n_layer, -1);
    c_.engram_layers.clear();
    block_ = (int) gguf_.get_u64(a + "block_size");
    noise_id_ = (int32_t) gguf_.get_u64("tokenizer.ggml.mask_token_id");
    for (int64_t v : gguf_.get_int_arr(a + "target_layers")) targets_.push_back((int) v);
    if (block_ < 2 || block_ > kMaxBlock || targets_.empty() || c_.n_layer < 1 || c_.n_expert < 1)
        throw std::runtime_error("dspark: unexpected block size, target layers or stage count");
    for (int il : targets_)
        if (il < 0 || il >= m.ds.n_layer) throw std::runtime_error("dspark: a target layer outside the model");
    if (gguf_.get_u64(a + "embedding_length") != (uint64_t) m.ds.n_embd || gguf_.get_u64(a + "attention.head_count") != (uint64_t) m.ds.n_head)
        throw std::runtime_error("dspark: the draft's dimensions do not match the target's");
    if (const char * pm = getenv("BNK_DS_SPARK_PMIN")) p_min_ = (float) atof(pm);
    if (const char * v = getenv("BNK_DS_SPARK_ROUND_MS")) round_ms_ = (float) atof(v);
    if (const char * v = getenv("BNK_DS_SPARK_ROW_MS")) row_ms_ = (float) atof(v);
    if (const char * dp = getenv("BNK_DS_SPARK_DUMP")) { dump_prefix_ = dp; dumps_left_ = env_int("BNK_DS_SPARK_DUMP_N", 3); }
    temp_scales_.clear();
    if (env_int("BNK_DS_SPARK_GREEDY_DRAFT", 0) != 0) {
        temp_scales_ = {0.f};
    } else if (const char * ts = getenv("BNK_DS_SPARK_TEMP_SCALE"); ts && *ts) {
        for (const char * p = ts; *p;) {
            char * end = nullptr;
            const float v = std::max(0.f, strtof(p, &end));
            if (end == p) break;
            temp_scales_.push_back(v);
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
    } else {
        // Calibrated flat draft temperature scaling for DeepSeek-V4.1-Flash-1214 DSpark (3xV100 FP16 KV, T=1.0):
        // DSpark's 3-stage MoE + Markov head stays uniformly ~0.04 flatter than the 40-layer backbone across pos 0-4;
        // scale=0.82 closes qmax-pmax to ~-0.01 without overshooting (+4-5% acc/rd, +2-3% tok/s, 100% lossless).
        // Override with BNK_DS_SPARK_TEMP_SCALE=1 for unscaled baseline, or diagnose with BNK_MTP_DIAG=1.
        temp_scales_ = {0.82f};
    }
    conf_temps_.clear();
    if (const char * ct = getenv("BNK_DS_SPARK_CONF_TEMP"); ct && *ct) {
        for (const char * p = ct; *p;) {
            char * end = nullptr;
            const float v = std::max(1e-3f, strtof(p, &end));
            if (end == p) break;
            conf_temps_.push_back(v);
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
    }
    conf_auto_ = env_int("BNK_DS_SPARK_CONF_AUTO", 0) != 0;

    const double t_load0 = now_ms();
    if (verbose) fprintf(stderr, "bnk: DSpark drafter: loading %s (%d stages, blocks of %d)\n", path.c_str(), c_.n_layer, block_);
    main_proj_ = upload("fc.weight");
    main_norm_ = upload("enc.output_norm.weight");
    out_norm_ = upload("output_norm.weight");
    markov_w1_ = upload("markov_w1.weight");
    markov_w2_ = upload("markov_w2.weight");
    conf_proj_ = upload("conf_proj.weight", false);
    if (main_proj_.cols != (int64_t) targets_.size() * m.ds.n_embd || main_proj_.rows != m.ds.n_embd)
        throw std::runtime_error("dspark: fc shape does not match the target layers");
    if (markov_w1_.rows != m.ds.n_vocab || markov_w2_.rows != m.ds.n_vocab || markov_w1_.cols != markov_w2_.cols)
        throw std::runtime_error("dspark: markov head shapes");

    // the stages, named as a model's layers (llama.cpp's names, the ones DsModel::load reads)
    stages_.resize(c_.n_layer);
    ev_.cfg.n_layer = c_.n_layer; ev_.cfg.n_embd = c_.n_embd; ev_.cfg.n_expert = c_.n_expert; ev_.cfg.n_ff_exp = c_.n_ff;
    ev_.cfg.n_vocab = c_.n_vocab;
    ev_.layers.assign(c_.n_layer, LayerWeights{});
    for (int il = 0; il < c_.n_layer; ++il) {
        DsLayer & L = stages_[il];
        const std::string b = "blk." + std::to_string(il) + ".";
        L.attn_norm = upload(b + "attn_norm.weight");
        L.ffn_norm = upload(b + "ffn_norm.weight");
        L.sinks = upload(b + "attn_sinks.weight");
        L.q_a = upload(b + "attn_q_a.weight");
        L.q_a_norm = upload(b + "attn_q_a_norm.weight");
        L.q_b = upload(b + "attn_q_b.weight");
        L.kv = upload(b + "attn_kv.weight");
        L.kv_norm = upload(b + "attn_kv_a_norm.weight");
        L.o_a = upload(b + "attn_output_a.weight");
        L.o_b = upload(b + "attn_output_b.weight");
        if (L.o_a.rows != (int64_t) c_.o_groups * c_.o_lora || L.o_a.cols != (int64_t) c_.n_head * c_.head_dim / c_.o_groups ||
            L.o_b.cols != (int64_t) c_.o_groups * c_.o_lora)
            throw std::runtime_error("dspark: attention output projection shapes in stage " + std::to_string(il));
        L.hc_attn_fn = upload(b + "hc_attn_fn.weight");
        L.hc_attn_base = upload(b + "hc_attn_base.weight");
        L.hc_attn_scale = upload(b + "hc_attn_scale.weight");
        L.hc_ffn_fn = upload(b + "hc_ffn_fn.weight");
        L.hc_ffn_base = upload(b + "hc_ffn_base.weight");
        L.hc_ffn_scale = upload(b + "hc_ffn_scale.weight");
        if (L.hc_attn_fn.type != GGML_TYPE_F32 || L.hc_attn_fn.rows != c_.mix_dim() || L.hc_attn_fn.cols != c_.hc_dim())
            throw std::runtime_error("dspark: hyper-connection mixer shape or type in stage " + std::to_string(il));
        L.router = upload(b + "ffn_gate_inp.weight");
        L.probs_b = upload(b + "exp_probs_b.bias");
        if (L.router.type != GGML_TYPE_F32 || L.probs_b.type != GGML_TYPE_F32 || L.router.rows != c_.n_expert)
            throw std::runtime_error("dspark: router / bias in stage " + std::to_string(il));
        L.sh_gate = upload(b + "ffn_gate_shexp.weight");
        L.sh_up = upload(b + "ffn_up_shexp.weight");
        L.sh_down = upload(b + "ffn_down_shexp.weight");
        static const bool stacks = !getenv("BNK_STACK") || atoi(getenv("BNK_STACK")) != 0;
        if (stacks) {
            const size_t vb0 = main_->vram_dense_bytes;
            if (!main_->stack_gguf(gguf_, {b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight"}, {&L.sh_gate, &L.sh_up}, L.sh_gu))
                main_->stack_f16({&L.sh_gate, &L.sh_up}, L.sh_gu);
            vram_bytes_ += main_->vram_dense_bytes - vb0;
        }
        // the routed experts: sources in the mapping, for the host store
        const TensorRef & g = gguf_.get(b + "ffn_gate_exps.weight");
        const TensorRef & u = gguf_.get(b + "ffn_up_exps.weight");
        const TensorRef & d = gguf_.get(b + "ffn_down_exps.weight");
        const int n = c_.n_expert;
        if (g.ne[2] != n || u.ne[2] != n || d.ne[2] != n || g.ne[0] != c_.n_embd || g.ne[1] != c_.n_ff || d.ne[0] != c_.n_ff ||
            d.ne[1] != c_.n_embd)
            throw std::runtime_error("dspark: expert tensor shapes in stage " + std::to_string(il));
        LayerWeights & W = ev_.layers[il];
        W.gate_type = g.type; W.up_type = u.type; W.down_type = d.type;
        W.gate_bytes = g.nbytes / n; W.up_bytes = u.nbytes / n; W.down_bytes = d.nbytes / n;
        W.gate_src = g.data; W.up_src = u.data; W.down_src = d.data;
    }
    // Stack all 3 stages' kv projections into main_kv_all_ for 1-launch feed() (3x fewer GEMVs in feed),
    // and stack each stage's q_a + kv into qkv_a for 1-launch stage attention projection!
    {
        static const bool stacks = !getenv("BNK_STACK") || atoi(getenv("BNK_STACK")) != 0;
        if (stacks && c_.n_layer >= 2 && c_.n_layer <= 3) {
            // 1. Build a compact stacked copy of stages_[0..n_layer-1].kv for feed()
            bool all_f16 = true;
            for (int il = 0; il < c_.n_layer; ++il)
                all_f16 &= stages_[il].kv.valid() && stages_[il].kv.type == GGML_TYPE_F16 &&
                           stages_[il].kv.layout == 0 && stages_[il].kv.cols == c_.n_embd &&
                           stages_[il].kv.rows == c_.head_dim;
            if (all_f16) {
                const size_t one_b = (size_t) c_.head_dim * stages_[0].kv.row_bytes;
                const size_t tot_b = one_b * (size_t) c_.n_layer;
                CUDA_CHECK(cudaMalloc(&main_kv_all_alloc_, tot_b));
                for (int il = 0; il < c_.n_layer; ++il)
                    CUDA_CHECK(cudaMemcpy((uint8_t *) main_kv_all_alloc_ + (size_t) il * one_b,
                                          stages_[il].kv.data, one_b, cudaMemcpyDeviceToDevice));
                main_kv_all_ = QMat{main_kv_all_alloc_, GGML_TYPE_F16, (int64_t) c_.n_layer * c_.head_dim,
                                    c_.n_embd, stages_[0].kv.row_bytes, 0, {0, 0, 0, 0, 0}, 1.f};
                vram_bytes_ += tot_b;
            } else {
                // Quantized kv tensors: concatenate raw GGUF bytes and upload as R-layout copy
                std::vector<const TensorRef *> ts;
                bool ok = true;
                for (int il = 0; il < c_.n_layer; ++il) {
                    const TensorRef * t = gguf_.find("blk." + std::to_string(il) + ".attn_kv.weight");
                    if (!t || t->type != gguf_.find("blk.0.attn_kv.weight")->type ||
                        t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 ||
                        t->ne[0] != c_.n_embd || t->nrows() != c_.head_dim) { ok = false; break; }
                    ts.push_back(t);
                }
                if (ok && !ts.empty()) {
                    const size_t one_b = (size_t) ts[0]->nrows() * ts[0]->row_bytes();
                    std::vector<uint8_t> buf(one_b * ts.size());
                    for (size_t i = 0; i < ts.size(); ++i) memcpy(buf.data() + i * one_b, ts[i]->data, one_b);
                    main_kv_all_ = upload_matrix(buf.data(), (int) ts[0]->type, (int64_t) c_.n_layer * c_.head_dim,
                                                 c_.n_embd, ts[0]->row_bytes(), true, &main_kv_all_alloc_);
                    vram_bytes_ += (size_t) main_kv_all_.row_bytes * (size_t) main_kv_all_.rows;
                }
            }
            // 2. Stack per-stage q_a + kv into stages_[il].qkv_a
            for (int il = 0; il < c_.n_layer; ++il) {
                DsLayer & L = stages_[il];
                const std::string b = "blk." + std::to_string(il) + ".";
                const size_t vb0 = main_->vram_dense_bytes;
                if (!main_->stack_gguf(gguf_, {b + "attn_q_a.weight", b + "attn_kv.weight"}, {&L.q_a, &L.kv}, L.qkv_a))
                    main_->stack_f16({&L.q_a, &L.kv}, L.qkv_a);
                vram_bytes_ += main_->vram_dense_bytes - vb0;
            }
        }
    }
    if (verbose) fprintf(stderr, "bnk: DSpark drafter: dense weights uploaded (%.2f GiB) in %.1f s; copying the experts into RAM\n", vram_bytes_ / 1073741824.0, (now_ms() - t_load0) / 1000);
    store_.build(ev_, std::min(threads, 16), verbose);
    // the per-slot rings and the blocks
    slots_.resize(std::max(1, slots));
    for (size_t si = 0; si < slots_.size(); ++si) {
        auto & s = slots_[si];
        s.temp_scales = temp_scales_;
        s.draft_sampler.seed(0x5eedULL + si * 977ULL);
        s.ring.resize(c_.n_layer);
        for (auto & r : s.ring) {
            r.alloc((size_t) kDsRing * c_.head_dim);
            ds_zero_half(r.p, (size_t) kDsRing * c_.head_dim, st);
        }
    }
    blocks_.resize(slots_.size());
    spec_blocks_.resize(slots_.size());
    // Stale-latent DSpark lookahead chaining has low full-window hit rate vs CPU expert cost; keep off by default
    // (lookahead still runs on prompt-lookup copy streaks & leftover non-stale block tokens).
    la_chain_ = env_int("BNK_DS_SPARK_LA_CHAIN", 0) != 0;
    // work buffers
    {
        const int T = block_, W = kMaxWindow, E = c_.n_embd, H = c_.n_head, D = c_.head_dim;
        const int64_t HD = (int64_t) H * D, GO = (int64_t) c_.o_groups * c_.o_lora, NT = (int64_t) targets_.size() * E;
        x_.alloc((size_t) T * E); res_blk_.alloc((size_t) T * c_.hc_dim()); mixed_.alloc((size_t) T * E); xn_.alloc((size_t) T * E);
        out_.alloc((size_t) T * E); pre_a_.alloc((size_t) T * c_.hc); pre_b_.alloc((size_t) T * c_.hc); attn_pre_.alloc((size_t) T * c_.hc);
        post_.alloc((size_t) T * c_.hc); comb_.alloc((size_t) T * c_.hc * c_.hc); mix_scratch_.alloc(kDsMixScratch);   // the mixer's scratch and counters (ds_hc_mixes: the counters must start at zero)
        CUDA_CHECK(cudaMemset(mix_scratch_.p, 0, kDsMixScratch * sizeof(float)));
        qr_.alloc((size_t) T * c_.q_lora); qrn_.alloc((size_t) T * c_.q_lora); q_.alloc((size_t) T * HD); kvr_.alloc((size_t) W * D);
        kvr_all_.alloc((size_t) std::max(1, c_.n_layer) * W * D);
        attn_o_.alloc((size_t) T * HD); oa_.alloc((size_t) T * GO);
        rlogits_.alloc((size_t) T * c_.n_expert); rids_.alloc((size_t) T * c_.n_used); rw_.alloc((size_t) T * c_.n_used);
        sg_.alloc((size_t) T * c_.n_ff); su_.alloc((size_t) T * c_.n_ff); shared_out_.alloc((size_t) T * E); cpu_out_.alloc((size_t) T * E);
        moe_out_.alloc((size_t) T * E); ones_.alloc(W);
        { std::vector<float> o(W, 1.f); CUDA_CHECK(cudaMemcpy(ones_.p, o.data(), W * sizeof(float), cudaMemcpyHostToDevice)); }
        logits_.alloc((size_t) T * c_.n_vocab); bias_.alloc((size_t) c_.n_vocab);
        w1_row_.alloc((size_t) markov_w1_.cols); main_x_.alloc((size_t) W * E); main_xn_.alloc((size_t) W * E);
        ids_.alloc(T); pos_.alloc(1);
        mrow_.alloc((size_t) c_.n_vocab); mk_vals_.alloc(kDraftK); mk_ids_.alloc(kDraftK);
        h_mk_vals_.resize(kDraftK); h_mk_ids_.resize(kDraftK);
        const int64_t maxcols = std::max<int64_t>({(int64_t) E, (int64_t) c_.q_lora, HD, GO, (int64_t) c_.n_ff, NT});
        actq_.alloc((size_t) W * maxcols); actd_.alloc((size_t) W * maxcols / 32); acts_.alloc((size_t) W * maxcols / 16); acth_.alloc((size_t) W * maxcols);
        act_.q = actq_; act_.d = actd_; act_.s = acts_; act_.h = acth_;
        actq2_.alloc((size_t) W * maxcols); actd2_.alloc((size_t) W * maxcols / 32); acts2_.alloc((size_t) W * maxcols / 16); acth2_.alloc((size_t) W * maxcols);
        act2_.q = actq2_; act2_.d = actd2_; act2_.s = acts2_; act2_.h = acth2_;
        CUDA_CHECK(cudaHostAlloc((void **) &h_xp_, (size_t) T * E * sizeof(float), 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_outp_, (size_t) T * E * sizeof(float), 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_rwp_, (size_t) T * c_.n_used * sizeof(float), 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_ridsp_, (size_t) T * c_.n_used * sizeof(int32_t), 0));
        h_logits_.resize((size_t) T * c_.n_vocab);
        h_bias_.resize(c_.n_vocab); h_mixed_.resize((size_t) T * E); h_w1_.resize(markov_w1_.cols); h_ids_.resize(T);
        if (conf_proj_.valid()) {
            conf_w_.resize((size_t) conf_proj_.cols);
            CUDA_CHECK(cudaMemcpy(conf_w_.data(), conf_proj_.data, conf_w_.size() * 4, cudaMemcpyDeviceToHost));
            if (conf_proj_.type != GGML_TYPE_F32 || conf_proj_.cols != E + markov_w1_.cols)
                throw std::runtime_error("dspark: confidence projection shape or type");
        }
        // CUDA-graphed mailbox + fused GPU Markov scratch (~8 MiB VRAM total)
        use_graph_ = env_int("BNK_DS_SPARK_GRAPH", 1) != 0 && c_.n_expert <= 512 && T <= 8;
        const int max_ent = std::min(kMaxRouted, kMaxBlock * c_.n_used);
        hits_buf_.alloc(sizeof(HitList));
        gu_buf_.alloc((size_t) max_ent * W * 2 * c_.n_ff);
        hq_buf_.alloc((size_t) max_ent * W * c_.n_ff);
        hd_buf_.alloc((size_t) max_ent * W * c_.n_ff / 32);
        part_buf_.alloc((size_t) max_ent * W * E);
        vcounts_.alloc((size_t) c_.n_layer * c_.n_expert);
        CUDA_CHECK(cudaMemset(vcounts_.p, 0, (size_t) c_.n_layer * c_.n_expert * 4));
        moes_.hits = (HitList *) hits_buf_.p;
        moes_.gu = gu_buf_; moes_.hq = hq_buf_; moes_.hd = hd_buf_; moes_.part = part_buf_; moes_.counts = vcounts_;
        mail_stride_ = MoeMsg::bytes(E);
        CUDA_CHECK(cudaHostAlloc((void **) &mail_, mail_stride_ * c_.n_layer, cudaHostAllocMapped));
        memset(mail_, 0, mail_stride_ * c_.n_layer);
        CUDA_CHECK(cudaHostAlloc((void **) &h_vcounts_, (size_t) c_.n_layer * c_.n_expert * 4, 0));
        memset(h_vcounts_, 0, (size_t) c_.n_layer * c_.n_expert * 4);
        last_vcounts_.assign((size_t) c_.n_layer * c_.n_expert, 0u);
        CUDA_CHECK(cudaHostAlloc((void **) &h_spark_seq_, 4, 0));
        d_spark_seq_.alloc(1);
        CUDA_CHECK(cudaHostAlloc((void **) &h_pos_, 4, 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_feed_pos_, 128 * sizeof(int32_t), 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_fed_lo_, 4, 0));
        d_fed_lo_.alloc(1);
        CUDA_CHECK(cudaHostAlloc((void **) &h_ids_p_, (size_t) kMaxBlock * 4, 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_prev_p_, 4, 0));
        mk_part_val_.alloc(128); mk_part_idx_.alloc(128);
        d_mk_toks_.alloc(kMaxBlock); d_mk_confs_.alloc(kMaxBlock);
        d_mk_all_ids_.alloc((size_t) kMaxBlock * kDraftK);
        d_mk_all_cnts_.alloc(kMaxBlock);
        d_mk_all_vals_.alloc((size_t) kMaxBlock * kDraftK);
        d_mk_all_probs_.alloc((size_t) kMaxBlock * kDraftK);
        d_mk_u_.alloc(kMaxBlock);
        d_mk_inv_temp_.alloc(kMaxBlock);
        d_mk_cfg_.alloc(1);
        feed_in_.alloc((size_t) W * NT);
        CUDA_CHECK(cudaHostAlloc((void **) &h_mk_toks_p_, (size_t) kMaxBlock * 4, 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_mk_confs_p_, (size_t) kMaxBlock * 4, 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_mk_ids_p_, (size_t) kDraftK * 4, 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_mk_vals_p_, (size_t) kDraftK * 4, 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_mk_all_ids_p_, (size_t) kMaxBlock * kDraftK * 4, 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_mk_all_cnts_p_, (size_t) kMaxBlock * 4, 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_mk_all_probs_p_, (size_t) kMaxBlock * kDraftK * 4, 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_mk_u_p_, (size_t) kMaxBlock * 4, 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_mk_inv_temp_p_, (size_t) kMaxBlock * 4, 0));
        CUDA_CHECK(cudaHostAlloc((void **) &h_mk_cfg_p_, sizeof(DsSparkSampleCfg), 0));
    }
    vram_init(verbose);
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (verbose) {
        std::string ts_str;
        for (size_t i = 0; i < temp_scales_.size(); ++i) {
            char buf[32];
            snprintf(buf, sizeof(buf), "%s%.2f", i ? "," : "", temp_scales_[i]);
            ts_str += buf;
        }
        fprintf(stderr, "bnk: DSpark drafter: %d stages, %d experts (%d used) a stage, blocks of %d, target layers %d-%d; dense %.2f GiB in VRAM, experts %.2f GiB in RAM (%s), temp_scale=[%s]\n",
                c_.n_layer, c_.n_expert, c_.n_used, block_, targets_.front(), targets_.back(), vram_bytes_ / 1073741824.0,
                store_.total_bytes() / 1073741824.0, ggml_type_str((ggml_type) ev_.layers[0].gate_type).c_str(),
                ts_str.c_str());
    }
    loaded_ = true;
}

void DsSpark::restart(int pos) {
    DeviceScope dsc(dev_);
    Slot & s = slots_[cur_];
    // positions below pos stay valid when the ring still holds them; past a deep rewind the slots hold later positions
    if (pos < s.fed_lo || s.fed_hi - pos > nslots_ - c_.window) s.fed_lo = pos;
    s.fed_hi = std::min(s.fed_hi, pos);
    s.prefed_pos0 = -1;
    s.prefed_T = 0;
    blocks_[cur_] = Block{};
}

static const float * F(const QMat & m) { return (const float *) m.data; }

void DsSpark::enqueue_feed_in_graph(cudaStream_t st, int slot, const int * pos0_dev, int n) {
    if (!loaded_ || !targets_dev_ || n <= 0 || n > kMaxWindow || slot < 0 || slot >= (int) slots_.size()) return;
    const int E = c_.n_embd, D = c_.head_dim, R = c_.n_rot;
    const int64_t NT = (int64_t) targets_.size() * E;
    Slot & sl = slots_[slot];
    ds_spark_gather_ring(targets_dev_, pos0_dev, nslots_, n, NT, feed_in_.p, st);
    quantize_act(feed_in_.p, NT, n, NT, act_, st);
    gemv(main_proj_, &act_, nullptr, 0, n, main_x_, E, false, st);
    rmsnorm_rows(main_x_, F(main_norm_), main_xn_, n, E, E, E, c_.eps, st);
    quantize_act(main_xn_, E, n, E, act_, st);
    if (main_kv_all_.valid() && c_.n_layer == 3) {
        float * k0 = kvr_all_.p;
        float * k1 = kvr_all_.p + (size_t) kMaxWindow * D;
        float * k2 = kvr_all_.p + (size_t) 2 * kMaxWindow * D;
        GemvSplit sp;
        sp.r1 = D; sp.y2 = k1; sp.ldy2 = D;
        sp.r2 = 2 * D; sp.y3 = k2; sp.ldy3 = D;
        gemv(main_kv_all_, &act_, nullptr, 0, n, k0, D, false, st, sp);
        ds_kv_prep(k0, F(stages_[0].kv_norm), sl.ring[0].p, n, D, R, pos0_dev, rope_, c_.eps, st);
        ds_kv_prep(k1, F(stages_[1].kv_norm), sl.ring[1].p, n, D, R, pos0_dev, rope_, c_.eps, st);
        ds_kv_prep(k2, F(stages_[2].kv_norm), sl.ring[2].p, n, D, R, pos0_dev, rope_, c_.eps, st);
    } else if (main_kv_all_.valid() && c_.n_layer == 2) {
        float * k0 = kvr_all_.p;
        float * k1 = kvr_all_.p + (size_t) kMaxWindow * D;
        GemvSplit sp;
        sp.r1 = D; sp.y2 = k1; sp.ldy2 = D;
        gemv(main_kv_all_, &act_, nullptr, 0, n, k0, D, false, st, sp);
        ds_kv_prep(k0, F(stages_[0].kv_norm), sl.ring[0].p, n, D, R, pos0_dev, rope_, c_.eps, st);
        ds_kv_prep(k1, F(stages_[1].kv_norm), sl.ring[1].p, n, D, R, pos0_dev, rope_, c_.eps, st);
    } else {
        for (int il = 0; il < c_.n_layer; ++il) {
            gemv(stages_[il].kv, &act_, nullptr, 0, n, kvr_, D, false, st);
            ds_kv_prep(kvr_, F(stages_[il].kv_norm), sl.ring[il].p, n, D, R, pos0_dev, rope_, c_.eps, st);
        }
    }
}

void DsSpark::mark_prefed(int slot, int pos0, int n) {
    if (slot < 0 || slot >= (int) slots_.size() || n <= 0) return;
    Slot & sl = slots_[slot];
    if (pos0 > sl.fed_hi || pos0 < sl.fed_lo) sl.fed_lo = pos0;
    sl.prefed_pos0 = pos0;
    sl.prefed_T = n;
}

void DsSpark::dump_host(const char * what, const void * host, size_t bytes) {
    if (dumps_left_ <= 0) return;
    const std::string fn = dump_prefix_ + "." + std::to_string(dump_n_) + "." + what;
    FILE * f = fopen(fn.c_str(), "wb");
    if (!f) throw std::runtime_error("dspark: cannot write " + fn);
    fwrite(host, 1, bytes, f);
    fclose(f);
}

void DsSpark::dump(const char * what, const void * dev, size_t bytes) {
    if (dumps_left_ <= 0) return;
    std::vector<uint8_t> h(bytes);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaMemcpy(h.data(), dev, bytes, cudaMemcpyDeviceToHost));
    dump_host(what, h.data(), bytes);
}

// the capture ring's rows at positions pos0..pos0+n-1 (the target layers' attention inputs) into every stage's ring
void DsSpark::feed(int pos0, int n, bool graphed) {
    const int E = c_.n_embd, D = c_.head_dim, R = c_.n_rot;
    const int64_t NT = (int64_t) targets_.size() * E;
    if (n <= 0) return;
    if (engine_st_ && st_ != engine_st_) {
        CUDA_CHECK(cudaEventRecord(feed_ev_, engine_st_));
        CUDA_CHECK(cudaStreamWaitEvent(st_, feed_ev_, 0));
    }
    Slot & sl = slots_[cur_];
    if (pos0 > sl.fed_hi || pos0 < sl.fed_lo) sl.fed_lo = pos0;   // a gap or a rewind: the span restarts here
    if (graphed && use_graph_ && dumps_left_ <= 0 && n <= kMaxWindow) {
        h_feed_pos_[0] = pos0;
        cudaGraphExec_t & fexec = feed_graphs_[{cur_, n}];
        if (!fexec) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            CUDA_CHECK(cudaMemcpyAsync(pos_.p, h_feed_pos_, 4, cudaMemcpyHostToDevice, st_));
            enqueue_feed_in_graph(st_, cur_, pos_.p, n);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&fexec, g, 0));
            cudaGraphDestroy(g);
        }
        CUDA_CHECK(cudaGraphLaunch(fexec, st_));
        sl.fed_hi = pos0 + n;
        return;
    }
    for (int done = 0; done < n;) {
        const int p = pos0 + done, slot = p % nslots_;
        const int m = std::min(n - done, nslots_ - slot);   // up to the ring's wrap
        if (m > kMaxWindow) throw std::runtime_error("dspark: feed chunk larger than a window");
        const float * rows = targets_dev_ + (size_t) slot * NT;
        if (dumps_left_ > 0) {
            static int feed_n = 0;
            const int32_t hdr[2] = {p, m};
            dump_host(("feed" + std::to_string(feed_n) + ".hdr").c_str(), hdr, sizeof hdr);
            dump(("feed" + std::to_string(feed_n) + ".rows").c_str(), rows, (size_t) m * NT * 4);
            ++feed_n;
        }
        const int fidx = feed_pos_idx_++ & 127;
        h_feed_pos_[fidx] = p;
        CUDA_CHECK(cudaMemcpyAsync(pos_.p, h_feed_pos_ + fidx, 4, cudaMemcpyHostToDevice, st_));
        quantize_act(rows, NT, m, NT, act_, st_);
        gemv(main_proj_, &act_, nullptr, 0, m, main_x_, E, false, st_);
        rmsnorm_rows(main_x_, F(main_norm_), main_xn_, m, E, E, E, c_.eps, st_);
        quantize_act(main_xn_, E, m, E, act_, st_);
        for (int il = 0; il < c_.n_layer; ++il) {
            gemv(stages_[il].kv, &act_, nullptr, 0, m, kvr_, D, false, st_);
            ds_kv_prep(kvr_, F(stages_[il].kv_norm), sl.ring[il].p, m, D, R, pos_.p, rope_, c_.eps, st_);
        }
        done += m;
    }
    sl.fed_hi = pos0 + n;
}

void DsSpark::feed_range(int p_from, int p_to) {
    DeviceScope dsc(dev_);
    p_from = std::max(p_from, p_to - nslots_);
    for (int p = p_from; p < p_to; p += kMaxWindow) feed(p, std::min(kMaxWindow, p_to - p));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

// one stage over the block rows: the hyper-connection mixes, the window attention over the ring and the block, the
// MoE on the CPU pool plus the shared expert (DsEngine::layer_forward without the Engram, the compressor and the graphs)
void DsSpark::stage_forward(int il, int T) {
    const DsLayer & L = stages_[il];
    const int E = c_.n_embd, H = c_.n_head, D = c_.head_dim, QL = c_.q_lora, R = c_.n_rot, k = c_.n_used, Fx = c_.n_ff;
    Slot & sl = slots_[cur_];
    ds_hc_mixes(res_blk_, F(L.hc_attn_fn), F(L.hc_attn_scale), F(L.hc_attn_base), attn_pre_, post_, comb_, T, c_.hc, E, c_.eps, c_.hc_eps,
                c_.sinkhorn, st_, mix_scratch_.p);
    ds_hc_pre_norm_q(res_blk_, pre_, F(L.attn_norm), mixed_, xn_, T, c_.hc, E, c_.eps, act_, st_);
    // attention: q through the low-rank pair, one latent per row into the ring at the block's positions
    gemv(L.q_a, &act_, nullptr, 0, T, qr_, QL, false, st_);
    rmsnorm_rows(qr_, F(L.q_a_norm), qrn_, T, QL, QL, QL, c_.eps, st_);
    quantize_act(qrn_, QL, T, QL, act2_, st_);
    gemv(L.q_b, &act2_, nullptr, 0, T, q_, (int64_t) H * D, false, st_);
    gemv(L.kv, &act_, nullptr, 0, T, kvr_, D, false, st_);
    ds_rope_kv_prep(q_, H, kvr_, F(L.kv_norm), sl.ring[il].p, T, D, R, pos_.p, rope_, c_.eps, st_);
    ds_attention_block(q_, sl.ring[il].p, F(L.sinks), attn_o_, T, H, D, c_.window, R, pos_.p, rope_, 1.f / sqrtf((float) D), st_, sl.fed_lo);
    const int G = c_.o_groups, GW = H * D / G, OL = c_.o_lora;
    if (L.o_a.layout == 1 && OL % 16 == 0) {
        quantize_act(attn_o_, (int64_t) H * D, T, (int64_t) H * D, act2_, st_);
        ActQ8 av = act2_;
        av.cols = GW;
        GemvSplit sp;
        sp.grp_rows = OL;
        sp.grp_cols = GW;
        gemv(L.o_a, &av, nullptr, 0, T, oa_, (int64_t) G * OL, false, st_, sp);
    } else {
        for (int g = 0; g < G; ++g) {
            quantize_act(attn_o_.p + (size_t) g * GW, (int64_t) H * D, T, GW, act2_, st_);
            gemv(qmat_rows(L.o_a, (int64_t) g * OL, OL), &act2_, nullptr, 0, T, oa_.p + (size_t) g * OL, (int64_t) G * OL, false, st_);
        }
    }
    quantize_act(oa_, (int64_t) G * OL, T, (int64_t) G * OL, act2_, st_);
    gemv(L.o_b, &act2_, nullptr, 0, T, out_, E, false, st_);
    dump(("attn_out" + std::to_string(il)).c_str(), out_.p, (size_t) T * E * 4);
    ds_hc_post(out_, res_blk_, post_, comb_, T, c_.hc, E, st_);
    dump(("res_attn" + std::to_string(il)).c_str(), res_blk_.p, (size_t) T * c_.hc_dim() * 4);
    // the FFN: routing on the GPU, the routed experts on the CPU pool, the shared expert on the GPU
    ds_hc_mixes(res_blk_, F(L.hc_ffn_fn), F(L.hc_ffn_scale), F(L.hc_ffn_base), pre_next_, post_, comb_, T, c_.hc, E, c_.eps, c_.hc_eps,
                c_.sinkhorn, st_, mix_scratch_.p);
    ds_hc_pre_norm_q(res_blk_, attn_pre_, F(L.ffn_norm), mixed_, xn_, T, c_.hc, E, c_.eps, act_, st_);
    gemv(L.router, nullptr, xn_, E, T, rlogits_, c_.n_expert, false, st_);
    ds_route(rlogits_, F(L.probs_b), T, c_.n_expert, k, c_.route_scale, c_.route_norm, rids_, rw_, st_);
    CUDA_CHECK(cudaMemcpyAsync(h_ridsp_, rids_.p, (size_t) T * k * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(h_rwp_, rw_.p, (size_t) T * k * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(h_xp_, xn_.p, (size_t) T * E * 4, cudaMemcpyDeviceToHost, st_));
    static const bool prof = env_int("BNK_DS_SPARK_PROF", 0) != 0;
    const double tp0 = prof ? now_ms() : 0;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    const double tp1 = prof ? now_ms() : 0;
    tasks_.clear();
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < k; ++j)
            if (h_ridsp_[(size_t) t * k + j] >= 0) tasks_.push_back({t, j, h_ridsp_[(size_t) t * k + j], h_rwp_[(size_t) t * k + j]});
    // the resident ones on this GPU (queued ahead of the CPU's share, so the two overlap), the rest on the pool
    cpu_tasks_.clear();
    vlist_.clear();
    const bool vram = !vk_.empty() && vk_[il] > 0;
    if (vram) {
        for (const auto & tk : tasks_) {
            vhits_[il][tk.expert] += 1.0;
            if (vslot_of_[il][tk.expert] < 0) { cpu_tasks_.push_back(tk); continue; }
            if (std::find(vlist_.begin(), vlist_.end(), tk.expert) == vlist_.end()) vlist_.push_back(tk.expert);
        }
    }
    if (!vlist_.empty()) {
        const LayerWeights & W = ev_.layers[il];
        const int F = c_.n_ff;
        const size_t blob = store_.blob_bytes(il);
        const bool is_r = store_.is_rlay(il);
        const RLayout gl = is_r ? store_.gate_layout(il) : RLayout{};
        const RLayout dl = is_r ? store_.down_layout(il) : RLayout{};
        const size_t dn_off = is_r ? (store_.gate_bytes(il) + store_.up_bytes(il)) : (W.gate_bytes + W.up_bytes);
        h_vw_.assign((size_t) vlist_.size() * T, 0.f);
        for (const auto & tk : tasks_) {
            const auto it = std::find(vlist_.begin(), vlist_.end(), tk.expert);
            if (it != vlist_.end()) h_vw_[(size_t) (it - vlist_.begin()) * T + tk.t] += tk.w;
        }
        CUDA_CHECK(cudaMemcpyAsync(vw_.p, h_vw_.data(), h_vw_.size() * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemsetAsync(vout_.p, 0, (size_t) T * E * 4, st_));
        for (size_t j = 0; j < vlist_.size(); ++j) {
            const uint8_t * b = vslab_[il].p + (size_t) vslot_of_[il][vlist_[j]] * blob;
            QMat gu, dn;
            gu.data = b; gu.type = W.gate_type; gu.rows = 2 * F; gu.cols = E;
            gu.row_bytes = is_r ? gl.row_bytes : W.gate_bytes / F;
            dn.data = b + dn_off; dn.type = W.down_type; dn.rows = E; dn.cols = F;
            dn.row_bytes = is_r ? dl.row_bytes : W.down_bytes / E;
            if (is_r) {
                gu.layout = 1;
                gu.r_off[0] = gl.off_a; gu.r_off[1] = gl.off_b; gu.r_off[2] = gl.off_c; gu.r_off[3] = gl.off_d; gu.r_off[4] = gl.off_e;
                dn.layout = 1;
                dn.r_off[0] = dl.off_a; dn.r_off[1] = dl.off_b; dn.r_off[2] = dl.off_c; dn.r_off[3] = dl.off_d; dn.r_off[4] = dl.off_e;
            }
            gemv(gu, &act_, nullptr, 0, T, vgu_, 2 * F, false, st_);   // act_: xn_ quantized (ds_hc_pre_norm_q)
            quantize_act_silu_mul(vgu_, vgu_.p + F, 2 * F, T, F, act2_, st_);
            gemv(dn, &act2_, nullptr, 0, T, vdn_, E, false, st_);
            ds_add_scaled_rows(vdn_, vw_.p + j * T, vout_, T, E, st_);
        }
    }
    // Enqueue the shared expert on GPU BEFORE pool_->run() so GPU computes both resident routed experts and the
    // shared expert completely in parallel with the CPU pool!
    if (L.sh_gu.valid()) gemv(L.sh_gu, &act_, nullptr, 0, T, sg_, Fx, false, st_, GemvSplit{Fx, su_, Fx});
    else {
        gemv(L.sh_gate, &act_, nullptr, 0, T, sg_, Fx, false, st_);
        gemv(L.sh_up, &act_, nullptr, 0, T, su_, Fx, false, st_);
    }
    quantize_act_silu_mul(sg_, su_, Fx, T, Fx, act2_, st_);
    gemv(L.sh_down, &act2_, nullptr, 0, T, shared_out_, E, false, st_);
    const std::vector<ExpertTask> & on_cpu = vram ? cpu_tasks_ : tasks_;
    const bool has_cpu = !on_cpu.empty();
    if (has_cpu) pool_->run(ev_, store_, il, T, h_xp_, on_cpu, h_outp_);
    else if (dumps_left_ > 0) memset(h_outp_, 0, (size_t) T * E * sizeof(float));
    if (prof) {
        static double gpu_ms = 0, cpu_ms = 0; static long n = 0; static std::vector<std::vector<long>> hits;
        if (hits.empty()) hits.assign(c_.n_layer, std::vector<long>(c_.n_expert, 0));
        gpu_ms += tp1 - tp0; cpu_ms += now_ms() - tp1;
        for (const auto & tk : tasks_) hits[il][tk.expert]++;
        if (il == c_.n_layer - 1 && ++n % 200 == 0) {
            fprintf(stderr, "PROF dspark %ld blocks: wait for GPU before MoE %.2f ms/block, CPU experts %.2f ms/block\n", n, gpu_ms / n, cpu_ms / n);
            for (int l = 0; l < c_.n_layer; ++l) {
                std::vector<long> h = hits[l]; std::sort(h.rbegin(), h.rend()); long tot = 0, a = 0; for (long v : h) tot += v;
                std::string line; for (int k2 = 0; k2 < c_.n_expert; ++k2) { a += h[k2]; if (k2 == 7 || k2 == 15 || k2 == 31 || k2 == 63) line += " top" + std::to_string(k2 + 1) + " " + std::to_string(tot ? 100 * a / tot : 0) + "%"; }
                fprintf(stderr, "PROF dspark stage %d expert share:%s\n", l, line.c_str());
            }
        }
    }
    if (has_cpu) CUDA_CHECK(cudaMemcpyAsync(cpu_out_.p, h_outp_, (size_t) T * E * 4, cudaMemcpyHostToDevice, st_));
    // moe_out = shared + routed
    if (has_cpu) ds_add(shared_out_, cpu_out_, moe_out_, (size_t) T * E, st_);
    else CUDA_CHECK(cudaMemcpyAsync(moe_out_.p, shared_out_.p, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, st_));
    if (!vlist_.empty()) ds_add(moe_out_, vout_, moe_out_, (size_t) T * E, st_);
    if (dumps_left_ > 0) {
        dump(("ffn_in" + std::to_string(il)).c_str(), xn_.p, (size_t) T * E * 4);
        dump_host(("routed" + std::to_string(il)).c_str(), h_outp_, (size_t) T * E * 4);
        dump(("shared" + std::to_string(il)).c_str(), shared_out_.p, (size_t) T * E * 4);
        std::vector<int32_t> ti; std::vector<float> tw;
        for (const auto & tk : tasks_) { ti.push_back(tk.t); ti.push_back(tk.expert); tw.push_back(tk.w); }
        dump_host(("tasks" + std::to_string(il) + ".ids").c_str(), ti.data(), ti.size() * 4);
        dump_host(("tasks" + std::to_string(il) + ".w").c_str(), tw.data(), tw.size() * 4);
    }
    ds_hc_post(moe_out_, res_blk_, post_, comb_, T, c_.hc, E, st_);
    std::swap(pre_, pre_next_);
}

bool DsSpark::stage_forward_graphed(int il, int T, bool attn_pre_done) {
    const DsLayer & L = stages_[il];
    const int E = c_.n_embd, H = c_.n_head, D = c_.head_dim, QL = c_.q_lora, R = c_.n_rot, k = c_.n_used, Fx = c_.n_ff;
    static const bool mhc_fuse = env_int("BNK_DS_MHC_FUSE", 1) != 0;
    Slot & sl = slots_[cur_];
    ds_hc_mixes(res_blk_, F(L.hc_attn_fn), F(L.hc_attn_scale), F(L.hc_attn_base), attn_pre_, post_, comb_, T, c_.hc, E, c_.eps, c_.hc_eps,
                c_.sinkhorn, st_, mix_scratch_.p);
    if (!attn_pre_done)
        ds_hc_pre_norm_q(res_blk_, pre_, F(L.attn_norm), mixed_, xn_, T, c_.hc, E, c_.eps, act_, st_);
    if (L.qkv_a.valid()) {
        gemv(L.qkv_a, &act_, nullptr, 0, T, qr_, QL, false, st_, GemvSplit{QL, kvr_, D});
    } else {
        gemv(L.q_a, &act_, nullptr, 0, T, qr_, QL, false, st_);
        gemv(L.kv, &act_, nullptr, 0, T, kvr_, D, false, st_);
    }
    rmsnorm_rows(qr_, F(L.q_a_norm), qrn_, T, QL, QL, QL, c_.eps, st_);
    quantize_act(qrn_, QL, T, QL, act2_, st_);
    gemv(L.q_b, &act2_, nullptr, 0, T, q_, (int64_t) H * D, false, st_);
    ds_rope_kv_prep(q_, H, kvr_, F(L.kv_norm), sl.ring[il].p, T, D, R, pos_.p, rope_, c_.eps, st_);
    ds_attention_block(q_, sl.ring[il].p, F(L.sinks), attn_o_, T, H, D, c_.window, R, pos_.p, rope_, 1.f / sqrtf((float) D), st_, 0, d_fed_lo_.p);
    const int G = c_.o_groups, GW = H * D / G, OL = c_.o_lora;
    if (L.o_a.layout == 1 && OL % 16 == 0) {
        quantize_act(attn_o_, (int64_t) H * D, T, (int64_t) H * D, act2_, st_);
        ActQ8 av = act2_;
        av.cols = GW;
        GemvSplit sp;
        sp.grp_rows = OL;
        sp.grp_cols = GW;
        gemv(L.o_a, &av, nullptr, 0, T, oa_, (int64_t) G * OL, false, st_, sp);
    } else {
        for (int g = 0; g < G; ++g) {
            quantize_act(attn_o_.p + (size_t) g * GW, (int64_t) H * D, T, GW, act2_, st_);
            gemv(qmat_rows(L.o_a, (int64_t) g * OL, OL), &act2_, nullptr, 0, T, oa_.p + (size_t) g * OL, (int64_t) G * OL, false, st_);
        }
    }
    quantize_act(oa_, (int64_t) G * OL, T, (int64_t) G * OL, act2_, st_);
    gemv(L.o_b, &act2_, nullptr, 0, T, out_, E, false, st_);
    if (mhc_fuse) {
        ds_hc_post_pre_norm_q(out_, res_blk_, post_, comb_, attn_pre_, F(L.ffn_norm), mixed_, xn_, T, c_.hc, E, c_.eps, act_, st_);
        ds_hc_mixes(res_blk_, F(L.hc_ffn_fn), F(L.hc_ffn_scale), F(L.hc_ffn_base), pre_next_, post_, comb_, T, c_.hc, E, c_.eps, c_.hc_eps,
                    c_.sinkhorn, st_, mix_scratch_.p);
    } else {
        ds_hc_post(out_, res_blk_, post_, comb_, T, c_.hc, E, st_);
        // FFN: fused route+plan+mailbox, fused resident moe_hits, shared expert, fused wait+reduce!
        ds_hc_mixes(res_blk_, F(L.hc_ffn_fn), F(L.hc_ffn_scale), F(L.hc_ffn_base), pre_next_, post_, comb_, T, c_.hc, E, c_.eps, c_.hc_eps,
                    c_.sinkhorn, st_, mix_scratch_.p);
        ds_hc_pre_norm_q(res_blk_, attn_pre_, F(L.ffn_norm), mixed_, xn_, T, c_.hc, E, c_.eps, act_, st_);
    }
    gemv(L.router, nullptr, xn_, E, T, rlogits_, c_.n_expert, false, st_);
    moe_route_plan_ds(rlogits_, F(L.probs_b), c_.n_expert, k, c_.route_scale, c_.route_norm, rids_, rw_, T,
                      vdesc_[il], moes_, msg(il), xn_, E, d_spark_seq_.p, vcounts_.p + (size_t) il * c_.n_expert, st_);
    moe_hits(vdesc_[il], moes_, act_, T, k, E, Fx, st_);
    if (L.sh_gu.valid()) gemv(L.sh_gu, &act_, nullptr, 0, T, sg_, Fx, false, st_, GemvSplit{Fx, su_, Fx});
    else {
        gemv(L.sh_gate, &act_, nullptr, 0, T, sg_, Fx, false, st_);
        gemv(L.sh_up, &act_, nullptr, 0, T, su_, Fx, false, st_);
    }
    quantize_act_silu_mul(sg_, su_, Fx, T, Fx, act2_, st_);
    gemv(L.sh_down, &act2_, nullptr, 0, T, shared_out_, E, false, st_);
    moe_reduce(moes_, msg(il), shared_out_, ones_, moe_out_, T, k, E, st_, d_spark_seq_.p, false);
    bool next_done = false;
    if (mhc_fuse) {
        const float * next_w = (il + 1 < c_.n_layer) ? F(stages_[il + 1].attn_norm) : F(out_norm_);
        ds_hc_post_pre_norm_q(moe_out_, res_blk_, post_, comb_, pre_next_, next_w, mixed_, xn_, T, c_.hc, E, c_.eps, act_, st_);
        next_done = true;
    } else {
        ds_hc_post(moe_out_, res_blk_, post_, comb_, T, c_.hc, E, st_);
    }
    std::swap(pre_, pre_next_);
    return next_done;
}

void DsSpark::enqueue_graph_block(int T, int markov_mode) {
    const int E = c_.n_embd, V = c_.n_vocab, RK = (int) markov_w1_.cols;
    CUDA_CHECK(cudaMemcpyAsync(ids_.p, h_ids_p_, (size_t) T * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(pos_.p, h_pos_, 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(d_fed_lo_.p, h_fed_lo_, 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(d_spark_seq_.p, h_spark_seq_, 4, cudaMemcpyHostToDevice, st_));
    if (markov_mode == 2) {
        CUDA_CHECK(cudaMemcpyAsync(d_mk_u_.p, h_mk_u_p_, (size_t) T * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(d_mk_inv_temp_.p, h_mk_inv_temp_p_, (size_t) T * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(d_mk_cfg_.p, h_mk_cfg_p_, sizeof(DsSparkSampleCfg), cudaMemcpyHostToDevice, st_));
    }
    dequant_gather(tok_embd_, ids_.p, T, x_, st_);
    hc_init(x_, res_blk_, T, c_.hc, E, st_);
    pre_ = pre_a_;
    pre_next_ = pre_b_;
    ds_onehot(pre_, T, c_.hc, st_);
    bool norm_done = false;
    for (int il = 0; il < c_.n_layer; ++il) norm_done = stage_forward_graphed(il, T, norm_done);
    if (!norm_done)
        ds_hc_pre_norm_q(res_blk_, pre_, F(out_norm_), mixed_, xn_, T, c_.hc, E, c_.eps, act_, st_);
    gemv(main_->output, &act_, nullptr, 0, T, logits_, V, false, st_);
    CUDA_CHECK(cudaMemcpyAsync(h_vcounts_, vcounts_.p, (size_t) c_.n_layer * c_.n_expert * 4, cudaMemcpyDeviceToHost, st_));
    if (markov_mode == 1) {
        // Entire T-step greedy Markov chain (in-place accumulate into logits_ + argmax + GPU conf) in 1 graph!
        for (int i = 0; i < T; ++i) {
            dequant_gather(markov_w1_, ids_.p, 1, w1_row_, st_);
            quantize_act(w1_row_, RK, 1, RK, act2_, st_);
            gemv(markov_w2_, &act2_, nullptr, 0, 1, logits_.p + (size_t) i * V, V, true, st_);
            ds_spark_markov_argmax(logits_.p + (size_t) i * V, nullptr, V, d_mk_toks_.p + i, ids_.p,
                                   mk_part_val_.p, mk_part_idx_.p, st_);
            if (conf_proj_.valid())
                ds_spark_conf(mixed_.p + (size_t) i * E, w1_row_.p, F(conf_proj_), E, RK, d_mk_confs_.p + i, st_,
                              conf_inv_temp_for(i));
        }
        CUDA_CHECK(cudaMemcpyAsync(h_mk_toks_p_, d_mk_toks_.p, (size_t) T * 4, cudaMemcpyDeviceToHost, st_));
        if (conf_proj_.valid())
            CUDA_CHECK(cudaMemcpyAsync(h_mk_confs_p_, d_mk_confs_.p, (size_t) T * 4, cudaMemcpyDeviceToHost, st_));
    } else if (markov_mode == 2) {
        // Entire T-step stochastic Markov chain (in-place accumulate + top-64 + exact double-precision sorted GPU
        // top_k/top_p/min_p + per-step temperature draw + normalized distribution + GPU conf) in 1 CUDA graph!
        for (int i = 0; i < T; ++i) {
            dequant_gather(markov_w1_, ids_.p, 1, w1_row_, st_);
            quantize_act(w1_row_, RK, 1, RK, act2_, st_);
            gemv(markov_w2_, &act2_, nullptr, 0, 1, logits_.p + (size_t) i * V, V, true, st_);
            topk_rows(logits_.p + (size_t) i * V, 1, V, kDraftK, d_mk_all_ids_.p + (size_t) i * kDraftK,
                      d_mk_all_vals_.p + (size_t) i * kDraftK, st_);
            ds_spark_markov_sample(d_mk_all_ids_.p + (size_t) i * kDraftK, d_mk_all_vals_.p + (size_t) i * kDraftK,
                                   kDraftK, d_mk_inv_temp_.p + i, d_mk_u_.p + i, d_mk_cfg_.p,
                                   d_mk_toks_.p + i, ids_.p,
                                   d_mk_all_ids_.p + (size_t) i * kDraftK,
                                   d_mk_all_probs_.p + (size_t) i * kDraftK,
                                   d_mk_all_cnts_.p + i, st_);
            if (conf_proj_.valid())
                ds_spark_conf(mixed_.p + (size_t) i * E, w1_row_.p, F(conf_proj_), E, RK, d_mk_confs_.p + i, st_,
                              conf_inv_temp_for(i));
        }
        CUDA_CHECK(cudaMemcpyAsync(h_mk_toks_p_, d_mk_toks_.p, (size_t) T * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(h_mk_all_ids_p_, d_mk_all_ids_.p, (size_t) T * kDraftK * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(h_mk_all_cnts_p_, d_mk_all_cnts_.p, (size_t) T * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(h_mk_all_probs_p_, d_mk_all_probs_.p, (size_t) T * kDraftK * 4, cudaMemcpyDeviceToHost, st_));
        if (conf_proj_.valid())
            CUDA_CHECK(cudaMemcpyAsync(h_mk_confs_p_, d_mk_confs_.p, (size_t) T * 4, cudaMemcpyDeviceToHost, st_));
    }
}

void DsSpark::service_mailboxes(uint32_t seq, int T) {
    const int E = c_.n_embd;
    for (int il = 0; il < c_.n_layer; ++il) {
        MoeMsg * m = msg(il);
        const double t0 = now_ms();
        for (uint64_t spins = 0; __atomic_load_n(&m->seq_req, __ATOMIC_ACQUIRE) != seq; ++spins) {
            __builtin_ia32_pause();
            if ((spins & 0xfffff) == 0 && now_ms() - t0 > 30000) {
                const cudaError_t q = cudaStreamQuery(st_), last = cudaGetLastError();
                throw std::runtime_error("dspark: stage " + std::to_string(il) + " mailbox stalled (stream " +
                                         cudaGetErrorString(q) + ", last " + cudaGetErrorString(last) + ")");
            }
        }
        const int n = m->n_miss;
        if (n > 0) {
            tasks_.clear();
            for (int i = 0; i < n; ++i) tasks_.push_back({m->miss_t[i], 0, m->miss_e[i], m->miss_w[i]});
            pool_->run(ev_, store_, il, T, m->x(), tasks_, m->out(E));
            __atomic_thread_fence(__ATOMIC_RELEASE);
            m->seq_done = seq;
        }
    }
}

void DsSpark::sync_vcounts() {
    if (vk_.empty()) return;
    const int NE = c_.n_expert;
    for (int il = 0; il < c_.n_layer; ++il) {
        for (int e = 0; e < NE; ++e) {
            const size_t idx = (size_t) il * NE + e;
            const uint32_t cur = h_vcounts_[idx];
            const uint32_t d = cur - last_vcounts_[idx];
            if (d) {
                vhits_[il][e] += (double) d;
                last_vcounts_[idx] = cur;
            }
        }
    }
}

// the block after `anchor` at position `pos`: embed anchor + noise, the stages, the head, the Markov chain and the
// confidence head on the host
void DsSpark::draft_block(int32_t anchor, int pos, Block * out_blk, int force_T) {
    // BNK_DS_SPARK_ROWS=n: draft blocks of n rows instead of the model's block size (the schedule keeps ~2.5 drafts a
    // round, and each row costs its routed experts on the CPU; drafts need not be exact, only their distribution known)
    static const int rows_env = env_int("BNK_DS_SPARK_ROWS", 0);
    const int base_T = rows_env >= 2 && rows_env < block_ ? rows_env : block_;
    const int T = (force_T >= 2 && force_T <= block_) ? force_T : base_T;
    const int E = c_.n_embd, V = c_.n_vocab, RK = (int) markov_w1_.cols;
    const double t_draft0 = now_ms();
    Block & b = out_blk ? *out_blk : blocks_[cur_];
    b = Block{};
    static const bool host_draft = env_int("BNK_DS_SPARK_HOST_DRAFT", 0) != 0;
    static const bool trace = env_int("BNK_DS_SPARK_TRACE", 0) != 0;
    static const int profile = env_int("BNK_DS_SPARK_PHASES", 0);
    Slot & sl = slots_[cur_];
    const SamplingParams & sp = sl.sp;
    // Fast CUDA-graphed mailbox path (1 graph launch for all 3 stages + head + full 5-step greedy OR stochastic Markov!)
    if (use_graph_ && dumps_left_ <= 0 && !host_draft && !trace) {
        bool all_greedy = sp.greedy();
        if (!all_greedy) {
            all_greedy = true;
            for (int i = 0; i < T; ++i)
                if (temp_scale_for(i) > 0.f) { all_greedy = false; break; }
        }
        const int markov_mode = all_greedy ? 1 : 2;
        h_ids_p_[0] = anchor;
        for (int i = 1; i < T; ++i) h_ids_p_[i] = noise_id_;
        *h_pos_ = pos;
        *h_fed_lo_ = sl.fed_lo;
        const uint32_t seq = ++spark_seq_;
        *h_spark_seq_ = seq;
        if (markov_mode == 2) {
            for (int i = 0; i < T; ++i) {
                const float sc = temp_scale_for(i);
                h_mk_inv_temp_p_[i] = sc > 0.f ? (1.f / std::max(sp.temperature * sc, 1e-4f)) : 0.f;
                h_mk_u_p_[i] = (float) sl.draft_sampler.uniform();
            }
            *h_mk_cfg_p_ = DsSparkSampleCfg{sp.top_k, sp.top_p, sp.min_p};
        }
        const auto key = std::make_tuple(cur_, T, markov_mode);
        cudaGraphExec_t & exec = graphs_[key];
        if (!exec) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            enqueue_graph_block(T, markov_mode);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
            cudaGraphDestroy(g);
        }
        CUDA_CHECK(cudaGraphLaunch(exec, st_));
        service_mailboxes(seq, T);
        CUDA_CHECK(cudaStreamSynchronize(st_));
        sync_vcounts();
        vram_step();
        // Monotonic sub-linear marginal row cost scaled to the current unified base round_ms_ EMA:
        // avoids cross-request stale per-T bucket subtraction (cold short vs warm 32K) that can trap
        // drafting at 1 token/round. Extra tokens share DDR4/HBM expert reads so marginal cost drops with i.
        static const bool pin_row = getenv("BNK_DS_SPARK_ROW_MS") != nullptr;
        static const float marg_scale = (float) env_double("BNK_DS_SPARK_MARG_SCALE", 1.0);
        static constexpr float kMarg[6] = {0.22f, 0.17f, 0.14f, 0.12f, 0.11f, 0.10f};
        auto row_cost = [&](int idx) -> float {
            return pin_row ? row_ms_ : (kMarg[std::min(idx, 5)] * marg_scale * round_ms_);
        };
        float survival = 1.f, expected = 1.f, cum_row = 0.f;
        for (int i = 0; i < T; ++i) {
            float conf = conf_proj_.valid() ? h_mk_confs_p_[i] : 1.f;
            if (conf_auto_ && conf_proj_.valid() && conf > 1e-6f && conf < 1.f - 1e-6f) {
                const float lg = logf(conf / (1.f - conf)) * conf_auto_scale_;
                conf = 1.f / (1.f + expf(-std::clamp(lg, -60.f, 60.f)));
            }
            const float rc = row_cost(i);
            survival *= conf;
            const float avg = expected / (round_ms_ + draft_ms_ + cum_row);
            if (i > 0 && (survival < p_min_ || survival < rc * avg)) break;
            expected += survival;
            cum_row += rc;
            b.toks.push_back(h_mk_toks_p_[i]);
            b.conf.push_back(conf);
            if (markov_mode == 2 && h_mk_all_cnts_p_[i] > 0) {
                const int cnt = std::min(h_mk_all_cnts_p_[i], kDraftK);
                std::vector<std::pair<int32_t, float>> dist;
                dist.reserve(cnt);
                const int32_t * ip = h_mk_all_ids_p_ + (size_t) i * kDraftK;
                const float * pp = h_mk_all_probs_p_ + (size_t) i * kDraftK;
                for (int j = 0; j < cnt; ++j) dist.push_back({ip[j], pp[j]});
                b.dist.push_back(std::move(dist));
            } else {
                b.dist.emplace_back();
            }
        }
        const double done = now_ms();
        if (!out_blk) draft_ms_ = 0.9f * draft_ms_ + 0.1f * (float) (done - t_draft0);
        if (profile > 0) {
            static thread_local int blocks = 0;
            if (++blocks % profile == 0)
                fprintf(stderr, "dspark graph(%s): %zu kept in %.3f ms\n",
                        markov_mode == 1 ? "greedy" : "sample", b.toks.size(), done - t_draft0);
        }
        return;
    }
    h_ids_[0] = anchor;
    for (int i = 1; i < T; ++i) h_ids_[i] = noise_id_;
    CUDA_CHECK(cudaMemcpyAsync(ids_.p, h_ids_.data(), T * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(pos_.p, &pos, 4, cudaMemcpyHostToDevice, st_));
    dequant_gather(tok_embd_, ids_.p, T, x_, st_);
    hc_init(x_, res_blk_, T, c_.hc, E, st_);
    pre_ = pre_a_;
    pre_next_ = pre_b_;
    ds_onehot(pre_, T, c_.hc, st_);
    {
        const int32_t hdr[2] = {anchor, pos};
        dump_host("block.hdr", hdr, sizeof hdr);
        dump("x", x_.p, (size_t) T * E * 4);
    }
    for (int il = 0; il < c_.n_layer; ++il) {
        stage_forward(il, T);
        dump(("res" + std::to_string(il)).c_str(), res_blk_.p, (size_t) T * c_.hc_dim() * 4);
    }
    vram_step();
    // The resident stages and head still have work queued here. Report host elapsed time, including waits below.
    const double head_start = profile > 0 ? now_ms() : 0;
    // the head: collapse with the last FFN's pre-mix (no head mixer), norm, the target's output matrix
    ds_hc_pre_norm_q(res_blk_, pre_, F(out_norm_), mixed_, xn_, T, c_.hc, E, c_.eps, act_, st_);
    gemv(main_->output, &act_, nullptr, 0, T, logits_, V, false, st_);
    dump("mixed", mixed_.p, (size_t) T * E * 4);
    dump("logits", logits_.p, (size_t) T * V * 4);
    if (dumps_left_ > 0) { --dumps_left_; ++dump_n_; }
    if (host_draft || trace)
        CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), logits_.p, (size_t) T * V * 4, cudaMemcpyDeviceToHost, st_));
    if (!conf_w_.empty() || trace)
        CUDA_CHECK(cudaMemcpyAsync(h_mixed_.data(), mixed_.p, (size_t) T * E * 4, cudaMemcpyDeviceToHost, st_));
    // The first Markov step waits for its own readbacks on this stream. That wait also covers the head data.
    // the Markov chain: position i's logits plus W2 W1[token_{i-1}], sampled (or argmax) at the request's temperature;
    // the confidence of position i from its collapsed state and W1[token_{i-1}]
    int32_t prev = anchor;
    float survival = 1.f, expected = 1.f;   // tokens the round yields in expectation: the bonus token plus the kept drafts
    std::vector<float> row(host_draft || trace ? (size_t) V : 0);
    std::vector<int> order;
    const double markov_start = profile > 0 ? now_ms() : 0;
    double readback_ms = 0;
    int evaluated_rows = 0;
    for (int i = 0; i < T; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(ids_.p, &prev, 4, cudaMemcpyHostToDevice, st_));
        dequant_gather(markov_w1_, ids_.p, 1, w1_row_, st_);
        quantize_act(w1_row_, RK, 1, RK, act2_, st_);
        gemv(markov_w2_, &act2_, nullptr, 0, 1, bias_, V, false, st_);
        if (!host_draft) {
            ds_add(logits_.p + (size_t) i * V, bias_.p, mrow_.p, (size_t) V, st_);
            topk_rows(mrow_.p, 1, V, kDraftK, mk_ids_.p, mk_vals_.p, st_);
            CUDA_CHECK(cudaMemcpyAsync(h_mk_ids_.data(), mk_ids_.p, kDraftK * 4, cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaMemcpyAsync(h_mk_vals_.data(), mk_vals_.p, kDraftK * 4, cudaMemcpyDeviceToHost, st_));
        }
        if (host_draft || trace) CUDA_CHECK(cudaMemcpyAsync(h_bias_.data(), bias_.p, (size_t) V * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(h_w1_.data(), w1_row_.p, (size_t) RK * 4, cudaMemcpyDeviceToHost, st_));
        const double wait_start = profile > 0 ? now_ms() : 0;
        CUDA_CHECK(cudaStreamSynchronize(st_));
        if (profile > 0) {
            readback_ms += now_ms() - wait_start;
            ++evaluated_rows;
        }
        const float * lg = h_logits_.data() + (size_t) i * V;
        float mx = -INFINITY;
        if (host_draft || trace)
            for (int v = 0; v < V; ++v) { row[v] = lg[v] + h_bias_[v]; mx = std::max(mx, row[v]); }
        float conf = 1.f;
        if (!conf_w_.empty()) {
            double a = 0;
            const float * h = h_mixed_.data() + (size_t) i * E;
            for (int e = 0; e < E; ++e) a += (double) conf_w_[e] * h[e];
            for (int r = 0; r < RK; ++r) a += (double) conf_w_[E + r] * h_w1_[r];
            a *= (double) conf_inv_temp_for(i) * (conf_auto_ ? (double) conf_auto_scale_ : 1.0);
            conf = 1.f / (1.f + expf((float) -std::clamp(a, -60.0, 60.0)));
        }
        int32_t tok;
        std::vector<std::pair<int32_t, float>> dist;
        const float sc = temp_scale_for(i);
        const bool step_greedy = sp.greedy() || sc <= 0.f;
        const float step_temp = std::max(sp.temperature * sc, 1e-4f);
        if (!host_draft) {   // the GPU head sorted & filtered identically to spark_markov_sample_k
            std::pair<int32_t, float> top[kDraftK];
            for (int j = 0; j < kDraftK; ++j) top[j] = {h_mk_ids_[j], h_mk_vals_[j]};
            std::sort(top, top + kDraftK, [](const auto & a, const auto & b) {
                return a.second > b.second || (a.second == b.second && a.first < b.first);
            });
            if (step_greedy) {
                tok = top[0].first;
            } else {
                const int k_use = (sp.top_k > 0 && sp.top_k < kDraftK) ? sp.top_k : kDraftK;
                int32_t sids[kDraftK];
                float svals[kDraftK];
                for (int j = 0; j < k_use; ++j) { sids[j] = top[j].first; svals[j] = top[j].second; }
                SamplingParams dsp = sp;
                dsp.temperature = step_temp;
                sl.draft_sampler.distribution_topk(sids, svals, k_use, dsp, dist);
                tok = sl.draft_sampler.draw(dist);
            }
        } else if (step_greedy) {
            tok = (int32_t) (std::max_element(row.begin(), row.end()) - row.begin());
        } else {
            const float inv = 1.f / step_temp;
            double z = 0;
            for (int v = 0; v < V; ++v) { row[v] = expf((row[v] - mx) * inv); z += row[v]; }
            const double u = sl.draft_sampler.uniform() * z;
            double acc = 0;
            tok = V - 1;
            for (int v = 0; v < V; ++v) { acc += row[v]; if (acc >= u) { tok = v; break; } }
            // the distribution the draft came from (its top candidates and the draft itself), for rejection sampling
            order.resize(V);
            for (int v = 0; v < V; ++v) order[v] = v;
            const int K = 64;
            std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int c) { return row[a] > row[c]; });
            bool has = false;
            for (int j = 0; j < K; ++j) { dist.push_back({order[j], (float) (row[order[j]] / z)}); has |= order[j] == tok; }
            if (!has) dist.push_back({tok, (float) (row[tok] / z)});
        }
        if (trace) {
            int nan = 0, base_arg = 0;
            float base_mx = -INFINITY, bias_mx = 0.f;
            for (int v = 0; v < V; ++v) {
                if (std::isnan(lg[v]) || std::isnan(h_bias_[v])) ++nan;
                if (lg[v] > base_mx) { base_mx = lg[v]; base_arg = v; }
                bias_mx = std::max(bias_mx, std::fabs(h_bias_[v]));
            }
            double hn = 0;
            for (int e = 0; e < E; ++e) hn += (double) h_mixed_[(size_t) i * E + e] * h_mixed_[(size_t) i * E + e];
            fprintf(stderr, "dspark pos %d row %d prev %d: tok %d (base argmax %d, max logit %.2f, |bias| max %.2f, nan %d), conf %.3f, |h| %.2f\n",
                    pos, i, prev, tok, base_arg, base_mx, bias_mx, nan, conf, sqrt(hn / E));
        }
        survival *= conf;
        // the schedule: the draft's expected tokens per millisecond of its verify row against the round's average so far
        const float avg = expected / (round_ms_ + draft_ms_ + row_ms_ * i);
        if (i > 0 && (survival < p_min_ || survival < row_ms_ * avg)) break;
        expected += survival;
        b.toks.push_back(tok);
        b.conf.push_back(conf);
        b.dist.push_back(std::move(dist));
        prev = tok;
    }
    const double done = now_ms();
    draft_ms_ = 0.9f * draft_ms_ + 0.1f * (float) (done - t_draft0);
    if (profile > 0) {
        static thread_local int blocks = 0;
        if (++blocks % profile == 0)
            fprintf(stderr,
                    "dspark block: %d rows evaluated, %zu kept, stage host %.3f ms, head enqueue %.3f ms, "
                    "Markov host %.3f ms (%.3f ms synchronizing)\n",
                    evaluated_rows, b.toks.size(), head_start - t_draft0, markov_start - head_start,
                    done - markov_start, readback_ms);
    }
}

void DsSpark::observe_verify(int T, double ms) {
    if (T <= 0 || T > 8 || ms <= 0.0 || ms > 2000.0) return;
    static const bool pin_round = getenv("BNK_DS_SPARK_ROUND_MS") != nullptr;
    static const bool pin_row = getenv("BNK_DS_SPARK_ROW_MS") != nullptr;
    if (pin_round && pin_row) return;
    // Unified sub-linear MoE verify scaling (T=1 -> 1.00, T=2 -> 1.22, T=3 -> 1.39, T=4 -> 1.53, T=5 -> 1.65, T=6 -> 1.76):
    // normalizes any observed verify window size to the current base round latency in 3-5 rounds, adapting smoothly
    // across cold vs warm cache without noisy cross-request bucket differences.
    static constexpr float kMult[9] = {1.f, 1.f, 1.22f, 1.39f, 1.53f, 1.65f, 1.76f, 1.86f, 1.96f};
    const float base = std::max(10.0f, (float) ms / kMult[T]);
    const float alpha = verify_obs_ < 4 ? 0.4f : 0.15f;
    ++verify_obs_;
    if (!pin_round) round_ms_ = (verify_obs_ == 1) ? base : ((1.f - alpha) * round_ms_ + alpha * base);
    if (!pin_row) row_ms_ = std::max(1.5f, 0.15f * round_ms_);
}

void DsSpark::observe_accept(int slot, int drafted, int accepted) {
    if (!conf_auto_ || drafted <= 0 || slot < 0 || slot >= (int) blocks_.size()) return;
    const Block & b = blocks_[slot];
    if (b.conf.empty()) return;
    const int n = std::min(drafted, (int) b.conf.size());
    double pred = 0.0, surv = 1.0;
    for (int i = 0; i < n; ++i) {
        surv *= (double) b.conf[i];
        pred += surv;
    }
    const double alpha = conf_obs_n_ < 16 ? 0.15 : 0.04;
    if (conf_obs_n_ == 0) {
        conf_pred_ema_ = pred;
        conf_obs_ema_ = (double) accepted;
    } else {
        conf_pred_ema_ = (1.0 - alpha) * conf_pred_ema_ + alpha * pred;
        conf_obs_ema_ = (1.0 - alpha) * conf_obs_ema_ + alpha * (double) accepted;
    }
    ++conf_obs_n_;
    // Gently steer confidence-head logit scale (clamped to [0.5, 2.0]) so predicted expected acceptance matches reality.
    if (conf_obs_n_ >= 8 && conf_pred_ema_ > 0.1) {
        const double ratio = conf_obs_ema_ / conf_pred_ema_;
        const double err = std::clamp(ratio - 1.0, -0.25, 0.25);
        conf_auto_scale_ = std::clamp(conf_auto_scale_ * (float) (1.0 + 0.05 * err), 0.5f, 2.0f);
    }
}

bool DsSpark::budget_batch_rows(const std::vector<int> & slots, const std::vector<int> & max_drafts, int total_rows,
                                std::vector<int> & out_rows) const {
    static const bool varlen_on = env_int("BNK_DS_SPARK_VARLEN", 1) != 0;
    if (!varlen_on || slots.size() < 2 || slots.size() != max_drafts.size()) return false;
    const int n = (int) slots.size();
    out_rows.assign(n, 1);
    int left = total_rows - n;
    if (left <= 0) return true;
    // DeepInfer MTPVarlen cross-slot survival-probability pooling: pool per-slot draft survival probabilities
    // cumprod(conf[0..j]) across all active slots, sort descending, and allocate each extra verify row to the
    // slot with the highest marginal expected-accepted-tokens gain (stopping if below marginal row cost).
    struct Cand { int gi; int step; float surv; };
    std::vector<Cand> cands;
    for (int i = 0; i < n; ++i) {
        const int sl = slots[i], md = max_drafts[i];
        if (md <= 0 || sl < 0 || sl >= (int) blocks_.size()) continue;
        const Block & b = blocks_[sl];
        const int avail = std::min(md, (int) b.toks.size());
        float surv = 1.f;
        for (int j = 0; j < avail; ++j) {
            const float c = j < (int) b.conf.size() ? b.conf[j] : 1.f;
            surv *= c;
            cands.push_back({i, j, surv});
        }
    }
    if (cands.empty()) return false;
    std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) {
        return a.surv != b.surv ? a.surv > b.surv : (a.step != b.step ? a.step < b.step : a.gi < b.gi);
    });
    static const bool pin_row = getenv("BNK_DS_SPARK_ROW_MS") != nullptr;
    static const float marg_scale = (float) env_double("BNK_DS_SPARK_MARG_SCALE", 1.0);
    static constexpr float kMarg[8] = {0.22f, 0.17f, 0.14f, 0.12f, 0.11f, 0.10f, 0.09f, 0.09f};
    float expected = (float) n;
    float cum_row = 0.f;
    int added = 0;
    // Track per-slot assigned drafts so we strictly assign prefixes 0, 1, 2... (monotonicity of cumprod ensures order)
    for (const Cand & c : cands) {
        if (left <= 0) break;
        if (out_rows[c.gi] - 1 != c.step) continue;
        const float rc = pin_row ? row_ms_ : (kMarg[std::min(added, 7)] * marg_scale * round_ms_);
        const float avg = expected / (round_ms_ + draft_ms_ + cum_row);
        if (added > 0 && (c.surv < p_min_ || c.surv < rc * avg)) break;
        out_rows[c.gi]++;
        --left;
        expected += c.surv;
        cum_row += rc;
        ++added;
    }
    return true;
}

void DsSpark::vram_init(bool verbose) {
    // default 48,32,16 across the 3 stages (same 96 experts / 1.68 GiB VRAM as 32,32,32, matched to the 79/92/99%
    // stage routing skew from docs/DSPARK.md to slash Stage-0 CPU misses); override via BNK_DS_SPARK_VRAM.
    const char * env = getenv("BNK_DS_SPARK_VRAM");
    if (!env) env = c_.n_layer == 3 ? "48,32,16" : "32";
    std::vector<int> k;
    if (env) {
        for (const char * p = env; *p;) {
            k.push_back(std::max(0, atoi(p)));
            while (*p && *p != ',') ++p;
            if (*p == ',') ++p;
        }
    }
    if (k.empty()) return;
    while ((int) k.size() < c_.n_layer) k.push_back(k.back());
    vk_.assign(c_.n_layer, 0);
    vslab_.resize(c_.n_layer);
    vslot_of_.assign(c_.n_layer, std::vector<int>(c_.n_expert, -1));
    vslot_of_dev_.resize(c_.n_layer);
    vdesc_.resize(c_.n_layer);
    CUDA_CHECK(cudaHostAlloc((void **) &h_vslot_of_, (size_t) c_.n_layer * c_.n_expert * 4, 0));
    std::fill_n(h_vslot_of_, (size_t) c_.n_layer * c_.n_expert, -1);
    vexp_in_.resize(c_.n_layer);
    vhits_.assign(c_.n_layer, std::vector<double>(c_.n_expert, 0.0));
    for (int il = 0; il < c_.n_layer; ++il) {
        vslot_of_dev_[il].alloc(c_.n_expert);
        CUDA_CHECK(cudaMemset(vslot_of_dev_[il].p, 0xff, (size_t) c_.n_expert * 4));
        const LayerWeights & W = ev_.layers[il];
        // gate | up as one 2F-row matrix: the same format and row size
        if (W.gate_type != W.up_type || W.gate_bytes != W.up_bytes || W.gate_type == GGML_TYPE_F32 || W.gate_type == GGML_TYPE_F16 ||
            W.gate_type == GGML_TYPE_BF16)
            continue;
        vk_[il] = std::min(k[il], c_.n_expert);
        if (vk_[il]) {
            vslab_[il].alloc((size_t) vk_[il] * store_.blob_bytes(il));
            vexp_in_[il].assign(vk_[il], -1);
            vram_experts_bytes_ += (size_t) vk_[il] * store_.blob_bytes(il);
        }
    }
    // Populate MoeLayerDesc for every stage so moe_route_plan_ds / moe_hits work inside the CUDA graph even if vk_[il]==0!
    for (int il = 0; il < c_.n_layer; ++il) {
        const LayerWeights & W = ev_.layers[il];
        const bool is_r = store_.is_rlay(il);
        MoeLayerDesc & d = vdesc_[il];
        d = MoeLayerDesc{};
        d.slot_of = vslot_of_dev_[il].p;
        d.base = vslab_[il].p;
        d.blob = store_.blob_bytes(il);
        d.gate_type = W.gate_type;
        d.down_type = W.down_type;
        if (is_r) {
            const RLayout & gl = store_.gate_layout(il), & dl = store_.down_layout(il);
            d.rlay = 1;
            d.gate_bytes = store_.gate_bytes(il);
            d.up_bytes = store_.up_bytes(il);
            d.grow = gl.row_bytes;
            d.drow = dl.row_bytes;
            const uint32_t g5[5] = {gl.off_a, gl.off_b, gl.off_c, gl.off_d, gl.off_e};
            const uint32_t d5[5] = {dl.off_a, dl.off_b, dl.off_c, dl.off_d, dl.off_e};
            for (int q = 0; q < 5; ++q) { d.go[q] = g5[q]; d.dof[q] = d5[q]; }
        } else {
            d.rlay = 0;
            d.gate_bytes = W.gate_bytes;
            d.up_bytes = W.up_bytes;
            d.grow = ggml_row_size((ggml_type) W.gate_type, c_.n_embd);
            d.drow = ggml_row_size((ggml_type) W.down_type, c_.n_ff);
        }
    }
    if (!vram_experts_bytes_) { vk_.clear(); return; }
    const int T = block_, E = c_.n_embd, F = c_.n_ff;
    if (!use_graph_) {
        vgu_.alloc((size_t) T * 2 * F); vdn_.alloc((size_t) T * E); vout_.alloc((size_t) T * E);
        vw_.alloc((size_t) c_.n_used * T * T);
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&vcp_st_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&vcp_ev_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&vdone_ev_, cudaEventDisableTiming));
    vram_bytes_ += vram_experts_bytes_;
    if (verbose) {
        std::string ks;
        for (int il = 0; il < c_.n_layer; ++il) ks += (il ? "," : "") + std::to_string(vk_[il]);
        fprintf(stderr, "bnk: DSpark drafter: %s hot experts a stage resident in VRAM (%.2f GiB, filled as the routing shows them%s)\n",
                ks.c_str(), vram_experts_bytes_ / 1073741824.0, use_graph_ ? ", CUDA-graphed" : "");
    }
}

// Batch up to 6 empty-slot fills (fast Turn-1 warmup in ~15 rounds instead of 96!) or 1 hot-swap eviction per block
// on vcp_st_, overlapped asynchronously with the target forward.
void DsSpark::vram_step() {
    if (vk_.empty()) return;
    ++vblocks_;
    if (vblocks_ % 4096 == 0)
        for (auto & h : vhits_) for (double & v : h) v *= 0.5;
    if (!vpend_.empty()) {
        if (cudaEventQuery(vcp_ev_) == cudaErrorNotReady) return;
        for (const auto & pc : vpend_) {
            vexp_in_[pc.stage][pc.slot] = pc.exp;
            vslot_of_[pc.stage][pc.exp] = pc.slot;
            if (h_vslot_of_ && pc.stage < (int) vslot_of_dev_.size()) {
                const size_t idx = (size_t) pc.stage * c_.n_expert + pc.exp;
                h_vslot_of_[idx] = pc.slot;
                CUDA_CHECK(cudaMemcpyAsync(vslot_of_dev_[pc.stage].p + pc.exp, h_vslot_of_ + idx, 4, cudaMemcpyHostToDevice, st_));
            }
        }
        vpend_.clear();
    }
    // Check if any empty slots can be warm-filled in a batch (up to 16 experts per block, hidden in target forward!)
    std::vector<PendingCopy> batch;
    std::vector<std::vector<char>> picked(c_.n_layer, std::vector<char>(c_.n_expert, 0));
    constexpr int kMaxWarmBatch = 16;
    for (int iter = 0; iter < kMaxWarmBatch; ++iter) {
        int best_il = -1, best_slot = -1, best_e = -1;
        double best_gain = 0.0;
        for (int il = 0; il < c_.n_layer; ++il) {
            if (!vk_[il]) continue;
            int hot = -1;
            for (int e = 0; e < c_.n_expert; ++e)
                if (vslot_of_[il][e] < 0 && !picked[il][e] && vhits_[il][e] > 0 &&
                    (hot < 0 || vhits_[il][e] > vhits_[il][hot]))
                    hot = e;
            if (hot < 0) continue;
            int slot = -1;
            double cold = 0.0;
            for (int sl = 0; sl < vk_[il]; ++sl) {
                const int e = vexp_in_[il][sl];
                if (e == -2) continue;   // reserved in this batch
                const double h = e < 0 ? -1.0 : vhits_[il][e];
                if (slot < 0 || h < cold) { slot = sl; cold = h; }
            }
            if (slot < 0) continue;
            if (iter > 0 && cold >= 0.0) continue;   // only batch empty-slot fills; evictions run 1 at a time
            const double gain = cold < 0 ? vhits_[il][hot] + 1e9 : vhits_[il][hot] - 1.25 * cold - 2.0;
            if (gain > best_gain) { best_gain = gain; best_il = il; best_slot = slot; best_e = hot; }
        }
        if (best_il < 0) break;
        if (!store_.blob(best_il, best_e)) break;
        const int old = vexp_in_[best_il][best_slot];
        if (old >= 0) {
            vslot_of_[best_il][old] = -1;
            if (h_vslot_of_ && best_il < (int) vslot_of_dev_.size()) {
                const size_t idx = (size_t) best_il * c_.n_expert + old;
                h_vslot_of_[idx] = -1;
                CUDA_CHECK(cudaMemcpyAsync(vslot_of_dev_[best_il].p + old, h_vslot_of_ + idx, 4, cudaMemcpyHostToDevice, st_));
            }
        }
        vexp_in_[best_il][best_slot] = -2;
        picked[best_il][best_e] = 1;
        batch.push_back({best_il, best_slot, best_e});
        if (old >= 0) break;   // single eviction per block
    }
    if (batch.empty()) return;
    CUDA_CHECK(cudaEventRecord(vdone_ev_, st_));   // the blocks queued so far may still read any evicted slot
    CUDA_CHECK(cudaStreamWaitEvent(vcp_st_, vdone_ev_, 0));
    for (const auto & pc : batch) {
        const size_t blob = store_.blob_bytes(pc.stage);
        CUDA_CHECK(cudaMemcpyAsync(vslab_[pc.stage].p + (size_t) pc.slot * blob, store_.blob(pc.stage, pc.exp),
                                   blob, cudaMemcpyHostToDevice, vcp_st_));
        vexp_in_[pc.stage][pc.slot] = -1;
    }
    CUDA_CHECK(cudaEventRecord(vcp_ev_, vcp_st_));
    vpend_ = std::move(batch);
}

int DsSpark::run(const float * R_rows, const int32_t * next_tokens, int n, int cell0, bool draft, float * prob) {
    if (prob) *prob = 0.f;
    if (!targets_dev_) throw std::runtime_error("dspark: the engine has not bound the target rows");
    DeviceScope dsc(dev_);
    (void) R_rows;   // the rows come from the capture ring by position
    Slot & sl = slots_[cur_];
    if (sl.prefed_pos0 == cell0 && n > 0 && n <= sl.prefed_T) {
        // Target decode CUDA graph already fed ring[0..2] for [cell0, cell0 + prefed_T) (a superset of [cell0, cell0 + n)).
        // Rejected positions >= cell0 + n are overwritten by draft_block / next target window before ever being read.
        sl.fed_hi = cell0 + n;
        sl.prefed_pos0 = -1;
        sl.prefed_T = 0;
    } else {
        sl.prefed_pos0 = -1;
        sl.prefed_T = 0;
        feed(cell0, n, draft);
    }
    spec_blocks_[cur_] = Block{};
    last_from_spec_ = false;
    if (!draft) return -1;
    draft_block(next_tokens[n - 1], cell0 + n);
    Block & b = blocks_[cur_];
    if (b.toks.empty()) return -1;
    // Adaptive 2-block DSpark extension (BNK_DS_SPARK_EXTEND=1): when --draft > block_ (up to kMaxWindow - 1 = 7)
    // and Block 1 kept all block_ tokens with high cumulative survival (>= BNK_DS_SPARK_EXTEND_SURV, default 0.45),
    // chain a compact second DSpark forward of T2 = max(2, max_ext) rows (~2.5 ms; block_ + T2 <= kDsRing - window = 8,
    // zero ring wraparound!) using Block 1's ring latents and append drafts that clear the global throughput rule.
    static const bool ext_on = env_int("BNK_DS_SPARK_EXTEND", 1) != 0;
    static const float ext_surv_min = (float) env_double("BNK_DS_SPARK_EXTEND_SURV", 0.55);
    static const float ext_decay = (float) env_double("BNK_DS_SPARK_EXTEND_DECAY", 0.90);
    static const bool ext_log = env_int("BNK_DS_SPARK_EXTEND_LOG", 0) != 0;
    const int max_ext = std::min(kMaxWindow - 1, max_draft_) - block_;
    const int ext_T = std::min(block_, std::max(2, max_ext));
    if (ext_on && max_ext > 0 && block_ + ext_T <= kDsRing - c_.window &&
        (int) b.toks.size() == block_ && (int) b.conf.size() == block_) {
        static const bool pin_row = getenv("BNK_DS_SPARK_ROW_MS") != nullptr;
        static const float marg_scale = (float) env_double("BNK_DS_SPARK_MARG_SCALE", 1.0);
        static constexpr float kMarg[8] = {0.22f, 0.17f, 0.14f, 0.12f, 0.11f, 0.10f, 0.09f, 0.09f};
        auto row_cost = [&](int idx) -> float {
            return pin_row ? row_ms_ : (kMarg[std::min(idx, 7)] * marg_scale * round_ms_);
        };
        float surv = 1.f, expected = 1.f, cum_row = 0.f;
        for (int i = 0; i < block_; ++i) {
            surv *= b.conf[i];
            expected += surv;
            cum_row += row_cost(i);
        }
        if (surv >= ext_surv_min) {
            Block b2;
            const float ext_draft_ms = draft_ms_ * ((float) ext_T / (float) block_);
            draft_block(b.toks.back(), cell0 + n + block_, &b2, ext_T);
            int added = 0;
            const int avail = std::min<int>(max_ext, (int) b2.toks.size());
            for (int j = 0; j < avail; ++j) {
                const float c2 = (j < (int) b2.conf.size() ? b2.conf[j] : 1.f) * ext_decay;
                const float rc = row_cost(block_ + j);
                surv *= c2;
                const float avg = expected / (round_ms_ + draft_ms_ + ext_draft_ms + cum_row);
                if (surv < p_min_ || surv < rc * avg) break;
                expected += surv;
                cum_row += rc;
                b.toks.push_back(b2.toks[j]);
                b.conf.push_back(c2);
                b.dist.push_back(j < (int) b2.dist.size() ? std::move(b2.dist[j]) : std::vector<std::pair<int32_t, float>>{});
                ++added;
            }
            if (ext_log) {
                static int ext_calls = 0, ext_toks = 0;
                ++ext_calls; ext_toks += added;
                if (ext_calls <= 5 || ext_calls % 10 == 0)
                    fprintf(stderr, "dspark extend: %d fires, %d extra drafts (avg %.2f, T2=%d)\n",
                            ext_calls, ext_toks, (double) ext_toks / ext_calls, ext_T);
            }
        }
    }
    b.next = 1;
    if (prob) *prob = b.conf.empty() ? 1.f : b.conf[0];
    return b.toks[0];
}

int DsSpark::step(int32_t, int, float * prob) {
    Block & b = blocks_[cur_];
    last_from_spec_ = false;
    if (prob) *prob = 0.f;
    if (b.next >= (int) b.toks.size()) return -1;
    if (prob) *prob = b.conf.empty() ? 1.f : b.conf[b.next];
    return b.toks[b.next++];
}

int DsSpark::chain_step(int32_t tok, int cell, float * prob) {
    Block & b = blocks_[cur_];
    if (b.next < (int) b.toks.size()) return step(tok, cell, prob);
    if (!la_chain_) {
        if (prob) *prob = 0.f;
        return -1;
    }
    Block & sb = spec_blocks_[cur_];
    if (sb.toks.empty()) {
        DeviceScope dsc(dev_);
        draft_block(tok, cell, &sb);
        sb.next = 0;
    }
    last_from_spec_ = true;
    if (prob) *prob = 0.f;
    if (sb.next >= (int) sb.toks.size()) return -1;
    if (prob) *prob = sb.conf.empty() ? 1.f : sb.conf[sb.next];
    return sb.toks[sb.next++];
}

void DsSpark::run_multi(const std::vector<RunItem> & items, int32_t * tok_out, float * prob_out) {
    for (size_t i = 0; i < items.size(); ++i) {
        const RunItem & it = items[i];
        select(it.slot);
        tok_out[i] = run(it.R_rows, it.tokens, it.n, it.cell0, true, &prob_out[i]);
    }
    item_slot_.clear();
    for (const auto & it : items) item_slot_.push_back(it.slot);
}

// items name their conversation by index into the previous call (StepItem::prev), not by slot: step each one in its own
// slot's block (stepping cur_, the last run_multi item's slot, gave a two-slot round one conversation's drafts for both)
void DsSpark::step_multi(const std::vector<StepItem> & items, int32_t * tok_out, float * prob_out) {
    std::vector<int> slots;
    slots.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const int prev = items[i].prev;
        const int slot = prev >= 0 && prev < (int) item_slot_.size() ? item_slot_[prev] : cur_;
        select(slot);
        tok_out[i] = step(items[i].tok, items[i].cell, &prob_out[i]);
        slots.push_back(slot);
    }
    item_slot_ = std::move(slots);
}

const std::vector<std::pair<int32_t, float>> * DsSpark::draft_dist(int slot, int i) const {
    const Block & b = blocks_[slot];
    if (i < 0 || i >= (int) b.dist.size() || b.dist[i].empty()) return nullptr;
    return &b.dist[i];
}

const std::vector<std::pair<int32_t, float>> * DsSpark::last_dist(int slot) const {
    const Block & b = last_from_spec_ ? spec_blocks_[slot] : blocks_[slot];
    const int idx = b.next - 1;
    if (idx < 0 || idx >= (int) b.dist.size() || b.dist[idx].empty()) return nullptr;
    return &b.dist[idx];
}

}  // namespace bnk
