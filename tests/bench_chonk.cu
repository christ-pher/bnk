// Microbenchmark & accuracy verification of NemoChonk kernels (MoE decode & prefill TC, GDP fused vs unfused,
// wide residual, DSA indexer TC & sparse MQA TC, and 4-block decode/verify/prefill end-to-end).
//   CUDA_VISIBLE_DEVICES=1 build/bench_chonk ~/.cache/bnk/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0.gguf
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk/chonk_engine.h"
#include "chonk/chonk_ops.h"
#include "core/gguf_model.h"
#include "core/util.h"
#include "kernels/gemm.h"
#include "kernels/gemv.h"
#include "kernels/ops.h"
#include "kernels/quant.cuh"

using namespace bnk;

static float time_ms(cudaStream_t st, int warmup, int reps, std::function<void()> fn) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, st));
    for (int i = 0; i < reps; ++i) fn();
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / reps;
}

static double rel_rms(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double) a[i] - b[i];
        num += d * d;
        den += (double) b[i] * b[i];
    }
    return std::sqrt(num / (den + 1e-30));
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: bench_chonk MODEL.gguf\n");
        return 1;
    }
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 0.5f);

    // ------------------------------------------------------------------ 1. Wide residual + GDP kernels
    printf("=== 1. Wide Residual & GDP Kernels ===\n");
    {
        const int E = 3072, H = 24, K = 128, V = 64, NH = 3;
        const int C = H * K + H * NH * K + H * NH * V;   // 16896
        const int OD = H * V, NZ = C + OD;
        const int maxT = 2048;
        DevBuf<float> S, u, u2, n1, n2, o1, o2, proj, conv_st, conv_w, cy, dbb, a_log, dt_b, g, beta, ssm, ssm2, o, yn, o_ref, wy_scr;
        DevBuf<int8_t> aq_q; DevBuf<float> aq_d; DevBuf<half> aq_h, h1;
        S.alloc((size_t) maxT * 3 * E); u.alloc((size_t) maxT * E); u2.alloc((size_t) maxT * E);
        n1.alloc(E); n2.alloc(E); o1.alloc((size_t) maxT * E); o2.alloc((size_t) maxT * E);
        proj.alloc((size_t) maxT * NZ); conv_st.alloc((size_t) 3 * C); conv_w.alloc((size_t) C * 4);
        cy.alloc((size_t) maxT * C); dbb.alloc((size_t) maxT * H * (1 + NH));
        a_log.alloc(H); dt_b.alloc(H); g.alloc((size_t) maxT * H); beta.alloc((size_t) maxT * H * NH);
        ssm.alloc((size_t) H * K * V); ssm2.alloc((size_t) H * K * V); o.alloc((size_t) maxT * OD); yn.alloc((size_t) maxT * OD);
        o_ref.alloc((size_t) maxT * OD);
        wy_scr.alloc(chonk_gdp_wy_scratch_floats(maxT, H, K, V));
        aq_q.alloc((size_t) 16 * E); aq_d.alloc((size_t) 16 * E / 32); aq_h.alloc((size_t) 16 * E);
        h1.alloc((size_t) maxT * E);
        std::vector<float> tmp(std::max((size_t) maxT * NZ, (size_t) maxT * 3 * E));
        for (size_t i = 0; i < (size_t) maxT * 3 * E; ++i) tmp[i] = nd(rng);
        CUDA_CHECK(cudaMemcpy(S.p, tmp.data(), (size_t) maxT * 3 * E * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(u.p, tmp.data(), (size_t) maxT * E * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(u2.p, tmp.data() + E, (size_t) maxT * E * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(n1.p, tmp.data(), (size_t) E * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(n2.p, tmp.data() + E, (size_t) E * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(proj.p, tmp.data(), (size_t) maxT * NZ * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(conv_w.p, tmp.data(), (size_t) C * 4 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dbb.p, tmp.data(), (size_t) maxT * H * (1 + NH) * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(a_log.p, 0, H * 4));
        CUDA_CHECK(cudaMemset(dt_b.p, 0, H * 4));
        CUDA_CHECK(cudaMemset(conv_st.p, 0, (size_t) 3 * C * 4));
        CUDA_CHECK(cudaMemset(ssm.p, 0, (size_t) H * K * V * 4));
        WideWr ww{{0.8f, 0.9f, 1.1f}, {0.95f, 0.96f, 0.97f}};
        WideRd r1{{0.5f, 0.6f, 0.7f}}, r2{{0.4f, 0.5f, 0.6f}};
        ActQ8 aq{aq_q, aq_d, nullptr, nullptr, E, 1, E};
        // Verify WY chunked GDP matches sequential exact FP32 on T=515 (non-multiple of 8!)
        {
            const int Tv = 515;
            CUDA_CHECK(cudaMemset(ssm.p, 0, (size_t) H * K * V * 4));
            CUDA_CHECK(cudaMemset(ssm2.p, 0, (size_t) H * K * V * 4));
            chonk_conv_silu_l2norm(proj, NZ, conv_st, nullptr, true, conv_w, cy, Tv, C, H + H * NH, K, 1e-6f, st);
            chonk_gdp_rec_fused(cy, C, dbb, H * (1 + NH), a_log, dt_b, ssm, nullptr, o_ref, Tv, H, K, V, NH, st, nullptr);
            chonk_gdp_rec_fused(cy, C, dbb, H * (1 + NH), a_log, dt_b, ssm2, nullptr, o, Tv, H, K, V, NH, st, wy_scr.p);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<float> ho((size_t) Tv * OD), href((size_t) Tv * OD), hs1(H * K * V), hs2(H * K * V);
            CUDA_CHECK(cudaMemcpy(ho.data(), o.p, ho.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(href.data(), o_ref.p, href.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs1.data(), ssm.p, hs1.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs2.data(), ssm2.p, hs2.size() * 4, cudaMemcpyDeviceToHost));
            printf("  GDP WY vs seq (T=%d): out rel_rms=%.2e, state rel_rms=%.2e\n",
                   Tv, rel_rms(ho, href), rel_rms(hs2, hs1));
        }
        for (int T : {1, 8, 512, 2048}) {
            const float w_ms = time_ms(st, 5, 50, [&] {
                chonk_wide(S, T, E, &ww, u, u2, r1, n1, o1, &r2, n2, o2, 1e-5f, st,
                           T <= 16 ? &aq : nullptr, nullptr, T > 16 ? h1.p : nullptr, nullptr);
            });
            const float c_ms = time_ms(st, 5, 50, [&] {
                chonk_conv_silu_l2norm(proj, NZ, conv_st, nullptr, true, conv_w, cy, T, C, H + H * NH, K, 1e-6f, st);
            });
            const float r_ms = time_ms(st, 5, 50, [&] {
                chonk_gdp_rec_fused(cy, C, dbb, H * (1 + NH), a_log, dt_b, ssm, nullptr, o, T, H, K, V, NH, st,
                                    T >= 64 ? wy_scr.p : nullptr);
            });
            const float gn_ms = time_ms(st, 5, 50, [&] {
                chonk_gated_norm(o, proj.p + C, NZ, n1, nullptr, T, H, V, 1e-5f, st,
                                 T <= 16 ? &aq : nullptr, T > 16 ? h1.p : nullptr);
            });
            printf("  T=%4d: wide=%.3f ms, conv+l2=%.3f ms, gdp_rec=%.3f ms, gated_norm=%.3f ms (x32 GDP=%.2f ms)\n",
                   T, w_ms, c_ms, r_ms, gn_ms, 32.f * (c_ms + r_ms + gn_ms));
        }
    }

    // ------------------------------------------------------------------ 2. DSA Indexer + Sparse Attention
    printf("\n=== 2. DSA Indexer & Sparse Attention (8 layers) ===\n");
    {
        const int IH = 4, ID = 128, K = 2048, AH = 16, AD = 256, max_ctx = 65536;
        DevBuf<float> iq, iw, iscore, q, ao, sp_scr, dots;
        DevBuf<half> ikc, kc, vc, qh;
        DevBuf<int32_t> isel; DevBuf<int> icnt, d_pos;
        DevBuf<int8_t> aq_q; DevBuf<float> aq_d;
        iq.alloc((size_t) 64 * IH * ID); iw.alloc((size_t) 64 * IH);
        iscore.alloc((size_t) 64 * max_ctx);
        q.alloc((size_t) 64 * AH * AD); ao.alloc((size_t) 64 * AH * AD);
        sp_scr.alloc(chonk_sparse_attn_scratch_floats(16, AH, 16));
        dots.alloc((size_t) 64 * 4 * 16384);
        ikc.alloc((size_t) max_ctx * ID); kc.alloc((size_t) max_ctx * AD); vc.alloc((size_t) max_ctx * AD);
        qh.alloc((size_t) 64 * IH * ID);
        isel.alloc((size_t) 64 * K); icnt.alloc(64); d_pos.alloc(1);
        aq_q.alloc((size_t) 16 * AH * AD); aq_d.alloc((size_t) 16 * AH * AD / 32);
        ActQ8 aq{aq_q, aq_d, nullptr, nullptr, AH * AD, 1, AH * AD};
        Gemm gemm;
        gemm.init(st, 1024 * 1024, (size_t) 64 * IH * ID);
        std::vector<float> fq((size_t) 64 * AH * AD);
        for (auto & v : fq) v = nd(rng);
        CUDA_CHECK(cudaMemcpy(iq.p, fq.data(), (size_t) 64 * IH * ID * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(iw.p, fq.data(), (size_t) 64 * IH * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(q.p, fq.data(), (size_t) 64 * AH * AD * 4, cudaMemcpyHostToDevice));
        std::vector<half> hk((size_t) max_ctx * AD);
        for (size_t i = 0; i < hk.size(); ++i) hk[i] = __float2half((float) ((i * 2654435761u) & 255) / 256.f - 0.5f);
        CUDA_CHECK(cudaMemcpy(ikc.p, hk.data(), (size_t) max_ctx * ID * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(kc.p, hk.data(), (size_t) max_ctx * AD * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(vc.p, hk.data(), (size_t) max_ctx * AD * 2, cudaMemcpyHostToDevice));
        for (int ctx : {10800, 65000}) {
            CUDA_CHECK(cudaMemcpy(d_pos.p, &ctx, 4, cudaMemcpyHostToDevice));
            // Decode T=1
            const float d_idx = time_ms(st, 3, 20, [&] {
                chonk_dsa_select(iq, iw, 0.044f, ikc, 1, IH, ID, ctx, K, iscore, max_ctx, isel, icnt, st, d_pos.p, max_ctx);
            });
            const float d_attn = time_ms(st, 3, 20, [&] {
                chonk_sparse_attn(q, kc, vc, isel, icnt, K, 1, AH, AD, 1.f / 16.f, nullptr, sp_scr, 16, st, AH * AD, &aq);
            });
            // Prefill T=64 (scaled x32 = 2048 tokens)
            const float p_idx_tc = time_ms(st, 2, 10, [&] {
                chonk_dsa_select_tc(gemm, iq, iw, 0.044f, ikc, 64, IH, ID, ctx, K, iscore, max_ctx, qh, dots, (int) dots.n,
                                    isel, icnt, st);
            });
            const float p_idx_vec = time_ms(st, 2, 10, [&] {
                chonk_dsa_select(iq, iw, 0.044f, ikc, 64, IH, ID, ctx, K, iscore, max_ctx, isel, icnt, st);
            });
            const float p_attn_tc = time_ms(st, 2, 10, [&] {
                chonk_sparse_attn(q, kc, vc, isel, icnt, K, 64, AH, AD, 1.f / 16.f, ao, sp_scr, 1, st);
            });
            printf("  ctx=%5d decode T=1: idx=%.3f ms, sparse_attn_tc=%.3f ms (x8=%.2f ms)\n",
                   ctx, d_idx, d_attn, 8.f * (d_idx + d_attn));
            printf("  ctx=%5d prefill T=64: idx_tc=%.3f ms (vs vec %.3f ms), sparse_attn_tc=%.3f ms\n",
                   ctx, p_idx_tc, p_idx_vec, p_attn_tc);
        }
    }

    // ------------------------------------------------------------------ 3. Real Layer 3 MXFP4 MoE (R-layout vs ggml)
    printf("\n=== 3. Layer 3 MXFP4 MoE (512 experts, top-10, L=768, F=4096) ===\n");
    {
        GgufModel g;
        g.open(argv[1]);
        const TensorRef & tu = g.get("blk.3.ffn_up_exps");
        const TensorRef & td = g.get("blk.3.ffn_down_exps");
        const TensorRef & tb = g.get("blk.3.exp_bias");
        const TensorRef & tn = g.get("blk.3.lat_norm");
        void * d_up_r = nullptr, * d_dn_r = nullptr;
        QMat up_r = upload_matrix(tu.data, (int) tu.type, tu.nrows(), tu.ne[0], tu.row_bytes(), true, &d_up_r);
        QMat dn_r = upload_matrix(td.data, (int) td.type, td.nrows(), td.ne[0], td.row_bytes(), true, &d_dn_r);
        DevBuf<float> bias, lnorm;
        bias.alloc(512); lnorm.alloc(768);
        CUDA_CHECK(cudaMemcpy(bias.p, tb.data, 512 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(lnorm.p, tn.data, 768 * 4, cudaMemcpyHostToDevice));
        const int maxT = 2048, k = 10, n_exp = 512, L = 768, F = 4096, maxP = maxT * k;
        DevBuf<float> logits, x, y, out, out_ref, mqd, mw;
        DevBuf<int32_t> mids, mplan, mperm, minv;
        DevBuf<int8_t> mq, oq; DevBuf<float> od; DevBuf<half> oh, xh, hh, dh;
        DevBuf<TcItem> iup, idn; DevBuf<TcBlock> bl;
        logits.alloc((size_t) maxT * n_exp); x.alloc((size_t) maxT * L);
        y.alloc((size_t) 160 * L); out.alloc((size_t) maxT * L); out_ref.alloc((size_t) maxT * L);
        mq.alloc((size_t) 160 * F); mqd.alloc((size_t) 160 * F / 32);
        oq.alloc((size_t) 16 * L); od.alloc((size_t) 16 * L / 32); oh.alloc((size_t) maxT * L);
        mids.alloc(maxP); mw.alloc(maxP); mplan.alloc(chonk_moe_plan_ints(160, n_exp));
        mperm.alloc(maxP); minv.alloc(maxP);
        xh.alloc((size_t) maxT * L); hh.alloc((size_t) maxP * F); dh.alloc((size_t) maxP * L);
        iup.alloc(n_exp); idn.alloc(n_exp);
        const int mb = chonk_moe_tc_max_blocks(maxP, n_exp);
        bl.alloc(mb);
        std::vector<float> hlog((size_t) maxT * n_exp), hx((size_t) maxT * L);
        for (auto & v : hlog) v = nd(rng);
        for (auto & v : hx) v = nd(rng);
        CUDA_CHECK(cudaMemcpy(logits.p, hlog.data(), hlog.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(x.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        ActQ8 out_aq{oq, od, nullptr, nullptr, L, 1, L};
        ChonkMoe a;
        a.logits = logits; a.bias = bias; a.w_scale = 3.16f; a.k = k; a.n_exp = n_exp; a.L = L; a.F = F; a.clamp = 16.f;
        a.x = x; a.up = (const uint8_t *) up_r.data; a.up_rb = up_r.row_bytes; a.up_layout = 1;
        a.down = (const uint8_t *) dn_r.data; a.down_rb = dn_r.row_bytes; a.down_layout = 1;
        for (int i = 0; i < 5; ++i) { a.up_off[i] = up_r.r_off[i]; a.down_off[i] = dn_r.r_off[i]; }
        a.lat_norm = lnorm; a.eps = 1e-5f;
        a.ids = mids; a.w = mw; a.plan = mplan; a.q = mq; a.qd = mqd; a.y = y;
        a.xh = xh; a.hh = hh; a.dh = dh; a.perm = mperm; a.inv = minv;
        a.items_up = iup; a.items_dn = idn; a.blocks = bl; a.max_blocks = mb;

        for (int T : {1, 4, 8, 512, 1024, 2048}) {
            a.T = T;
            a.out_aq = T <= 16 ? &out_aq : nullptr;
            a.out_h = T > 16 ? oh.p : nullptr;
            a.out = nullptr;
            const int reps = T <= 16 ? 50 : 10;
            const float ms = time_ms(st, 3, reps, [&] { chonk_moe(a, st); });
            const double flops = 2.0 * T * k * 2.0 * L * F;
            if (T <= 16)
                printf("  decode  T=%4d: %.3f ms (x28 layers = %.2f ms, eff BW = %.0f GB/s)\n",
                       T, ms, 28.f * ms, (double) (T * k * 2 * 1.671e6) / (ms * 1e6));
            else
                printf("  prefill T=%4d: %.2f ms (%.1f TFLOPS, x14 layers/GPU = %.1f ms -> %.0f tok/s MoE ceiling)\n",
                       T, ms, flops / (ms * 1e9), 14.f * ms, T / (14.f * ms / 1000.f));
        }
        cudaFree(d_up_r);
        cudaFree(d_dn_r);
    }

    // ------------------------------------------------------------------ 4. F32 vs F16 Router GEMV (512x3072) & db (96x3072)
    printf("\n=== 4. F32 vs F16 GEMV (Router 512x3072 x28, db 96x3072 x32) ===\n");
    {
        for (auto [rows, cols, mult, name] : std::vector<std::tuple<int, int, int, const char *>>{
                 {512, 3072, 28, "router"}, {96, 3072, 32, "db"}}) {
            DevBuf<float> wf32, x, y;
            DevBuf<half> wf16;
            wf32.alloc((size_t) rows * cols);
            wf16.alloc((size_t) rows * cols);
            x.alloc((size_t) 16 * cols);
            y.alloc((size_t) 16 * rows);
            CUDA_CHECK(cudaMemset(wf32.p, 0, (size_t) rows * cols * 4));
            CUDA_CHECK(cudaMemset(wf16.p, 0, (size_t) rows * cols * 2));
            CUDA_CHECK(cudaMemset(x.p, 0, (size_t) 16 * cols * 4));
            QMat mf32{wf32.p, QT_F32, rows, cols, (size_t) cols * 4};
            QMat mf16{wf16.p, QT_F16, rows, cols, (size_t) cols * 2};
            for (int T : {1, 4, 8}) {
                const float ms32 = time_ms(st, 5, 50, [&] { gemv_float2(mf32, x, cols, T, y, rows, false, st); });
                const float ms16 = time_ms(st, 5, 50, [&] { gemv_float2(mf16, x, cols, T, y, rows, false, st); });
                printf("  %-6s T=%d: F32=%.3f ms (x%d=%.2f ms, %.0f GB/s) | F16=%.3f ms (x%d=%.2f ms, %.0f GB/s)\n",
                       name, T, ms32, mult, mult * ms32, (double) rows * cols * 4 / (ms32 * 1e6),
                       ms16, mult, mult * ms16, (double) rows * cols * 2 / (ms16 * 1e6));
            }
        }
    }

    // ------------------------------------------------------------------ 5. 4-Block End-to-End Graph/Verify Accuracy & Timing
    printf("\n=== 5. 4-Block End-to-End (3 GDP + 1 MQA/MoE) Accuracy & Timing ===\n");
    {
        setenv("BNK_CHONK_BLOCKS", "4", 1);
        EngineOptions opt;
        opt.max_ctx = 4096;
        ChonkEngine eng;
        eng.load(argv[1], opt);
        const int E = eng.cfg().n_embd;
        const int S3 = 3 * E;
        std::vector<int32_t> toks(32);
        for (int i = 0; i < 32; ++i) toks[i] = 100 + i * 37;

        // (a) Reference: eager prefill of all 32 tokens with dump_streams
        eng.reset();
        eng.dump_streams = true;
        eng.prefill(toks);
        std::vector<std::vector<float>> ref_pre(4, std::vector<float>(S3));
        for (int b = 0; b < 4; ++b)
            memcpy(ref_pre[b].data(), eng.streams_dump[b].data() + (size_t) 31 * S3, (size_t) S3 * 4);
        eng.dump_streams = false;

        // (a2) Reference: eager T=1 decode (dump_streams=true disables CUDA graphs)
        eng.reset();
        eng.dump_streams = true;
        for (int i = 0; i < 32; ++i) eng.forward(&toks[i], 1, true);
        std::vector<std::vector<float>> ref_dec = eng.streams_dump;
        eng.dump_streams = false;

        // (b) CUDA-graph T=1 decode of tokens 0..30, then dump token 31
        eng.reset();
        for (int i = 0; i < 31; ++i) eng.forward(&toks[i], 1, true);
        const int64_t g_t1 = eng.graph_captures();
        eng.dump_streams = true;
        eng.forward(&toks[31], 1, true);
        std::vector<std::vector<float>> gr_dec = eng.streams_dump;
        eng.dump_streams = false;

        // (c) CUDA-graph verify (T=8, commit(3)) + (T=6, commit(6)) + (T=3, commit(2)) + (T=1, commit_all) -> token 31
        eng.reset();
        for (int i = 0; i < 20; ++i) eng.forward(&toks[i], 1, true);
        eng.forward(toks.data() + 20, 8, false);   // pos 20..27
        eng.commit(3);                              // keep 20..22 (pos = 23)
        eng.forward(toks.data() + 23, 6, false);   // pos 23..28
        eng.commit(6);                              // keep 23..28 (pos = 29)
        eng.forward(toks.data() + 29, 3, false);   // pos 29..31
        eng.commit(2);                              // keep 29..30 (pos = 31)
        const int64_t g_ver = eng.graph_captures();
        eng.dump_streams = true;
        eng.forward(&toks[31], 1, true);
        std::vector<std::vector<float>> gr_ver = eng.streams_dump;
        eng.dump_streams = false;

        for (int b = 0; b < 4; ++b) {
            printf("  blk %d: graph_dec vs eager_dec=%.2e | graph_ver vs eager_dec=%.2e | eager_dec vs prefill=%.2e\n",
                   b, rel_rms(gr_dec[b], ref_dec[b]), rel_rms(gr_ver[b], ref_dec[b]), rel_rms(ref_dec[b], ref_pre[b]));
        }
        printf("  graph captures: T=1 -> %lld, verify -> %lld\n", (long long) g_t1, (long long) g_ver);

        // (d) Pure forward timing (4 blocks: 3 GDP + 1 MQA/MoE)
        eng.reset();
        eng.forward(&toks[0], 1, true);   // capture graph
        const double td0 = now_ms();
        for (int i = 0; i < 50; ++i) eng.forward(&toks[i & 31], 1, true);
        const double dec_ms = (now_ms() - td0) / 50.0;

        eng.reset();
        eng.forward(toks.data(), 8, false);
        eng.commit(4);
        const double tv0 = now_ms();
        for (int i = 0; i < 20; ++i) {
            eng.forward(toks.data(), 8, false);
            eng.commit(4);
        }
        const double ver_ms = (now_ms() - tv0) / 20.0;

        std::vector<int32_t> p512(512, 100);
        eng.reset();
        eng.prefill(p512);
        const double tp0 = now_ms();
        for (int i = 0; i < 5; ++i) {
            eng.reset();
            eng.prefill(p512);
        }
        const double p512_ms = (now_ms() - tp0) / 5.0;

        std::vector<int32_t> p1024(1024, 100);
        eng.reset();
        eng.prefill(p1024);
        const double tp1 = now_ms();
        for (int i = 0; i < 3; ++i) {
            eng.reset();
            eng.prefill(p1024);
        }
        const double p1024_ms = (now_ms() - tp1) / 3.0;

        printf("  4-block timing: decode T=1 = %.3f ms, verify T=8+commit(4) = %.3f ms, prefill 512 = %.1f ms (%.0f tok/s), prefill 1024 = %.1f ms (%.0f tok/s)\n",
               dec_ms, ver_ms, p512_ms, 512000.0 / p512_ms, p1024_ms, 1024000.0 / p1024_ms);
    }
    cudaStreamDestroy(st);
    return 0;
}
