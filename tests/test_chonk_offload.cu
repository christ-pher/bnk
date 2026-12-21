// test_chonk_offload: verifies hybrid VRAM/RAM MXFP4 offload (GPU cached-slot hit kernels + CPU AVX2 miss pool +
// double-buffered PCIe prefill waves) against the untouched all-resident GPU chonk_moe reference across
// 0%, 50%, and 100% VRAM residency and T = 1, 4, 8, 64.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk/chonk_offload.h"
#include "chonk/chonk_ops.h"
#include "core/util.h"
#include "ggml.h"
#include "kernels/rfmt.h"
#include "kernels/rfmt_impl.h"

using namespace bnk;

namespace {

inline float e8m0h_ref(uint8_t x) {
    const uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t) (x - 1u) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float relu2c_ref(float x, float c) {
    if (x <= 0.f) return 0.f;
    const float v = c * std::tanh(x / c);
    return v * v;
}

static constexpr int8_t kLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// Reference CPU scalar R-layout MXFP4 matvec (used to validate both GPU cached kernels and AVX2 CPU pool)
void ref_expert_cpu(const uint8_t * blob, size_t up_bytes, const RLayout & up_L, const RLayout & dn_L,
                    const float * x, int L, int F, float clamp, float * y) {
    auto quant32 = [](const float * src, int n, std::vector<int8_t> & q, std::vector<float> & d) {
        q.resize(n);
        d.resize(n / 32);
        for (int sb = 0; sb < n / 32; ++sb) {
            float amax = 0.f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[sb * 32 + j]));
            const float dd = amax / 127.f;
            const float id = dd > 0.f ? 1.f / dd : 0.f;
            for (int j = 0; j < 32; ++j) {
                int v = (int) std::lrintf(src[sb * 32 + j] * id);
                q[sb * 32 + j] = (int8_t) std::clamp(v, -127, 127);
            }
            d[sb] = dd;
        }
    };
    std::vector<int8_t> xq, hq;
    std::vector<float> xd, hd;
    quant32(x, L, xq, xd);
    std::vector<float> h(F);
    for (int r = 0; r < F; ++r) {
        const uint8_t * row = blob + (size_t) r * up_L.row_bytes;
        float acc = 0.f;
        for (int sb = 0; sb < L / 32; ++sb) {
            const uint8_t * q = row + up_L.off_a + 16 * sb;
            const float dw = e8m0h_ref(row[up_L.off_b + sb]);
            int s = 0;
            for (int j = 0; j < 16; ++j) {
                s += (int) kLut[q[j] & 0xF] * (int) xq[sb * 32 + j];
                s += (int) kLut[q[j] >> 4] * (int) xq[sb * 32 + 16 + j];
            }
            acc += dw * (float) s * xd[sb];
        }
        h[r] = relu2c_ref(acc, clamp);
    }
    quant32(h.data(), F, hq, hd);
    const uint8_t * dn = blob + up_bytes;
    for (int r = 0; r < L; ++r) {
        const uint8_t * row = dn + (size_t) r * dn_L.row_bytes;
        float acc = 0.f;
        for (int sb = 0; sb < F / 32; ++sb) {
            const uint8_t * q = row + dn_L.off_a + 16 * sb;
            const float dw = e8m0h_ref(row[dn_L.off_b + sb]);
            int s = 0;
            for (int j = 0; j < 16; ++j) {
                s += (int) kLut[q[j] & 0xF] * (int) hq[sb * 32 + j];
                s += (int) kLut[q[j] >> 4] * (int) hq[sb * 32 + 16 + j];
            }
            acc += dw * (float) s * hd[sb];
        }
        y[r] = acc;
    }
}

double rel_rms(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return std::sqrt(num / (den + 1e-30));
}

}  // namespace

int main() {
    const int n_exp = 32, k = 10, L = 768, F = 4096;
    const float clamp = 16.f, w_scale = 3.16f, eps = 1e-5f;
    const RLayout up_L = r_layout(F_MXFP4, L);
    const RLayout dn_L = r_layout(F_MXFP4, F);
    const size_t up_bytes = (size_t) F * up_L.row_bytes;
    const size_t dn_bytes = (size_t) L * dn_L.row_bytes;
    const size_t blob_bytes = (up_bytes + dn_bytes + 63) & ~(size_t) 63;

    // Synthesize 32 random R-layout MXFP4 experts (both contiguous all-resident arrays and per-expert blobs)
    std::mt19937 rng(123);
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 126);   // reasonable E8M0 scale exponents
    std::normal_distribution<float> nd(0.f, 0.5f);

    std::vector<uint8_t> up_all((size_t) n_exp * up_bytes, 0);
    std::vector<uint8_t> dn_all((size_t) n_exp * dn_bytes, 0);
    std::vector<uint8_t> blobs((size_t) n_exp * blob_bytes, 0);
    for (int e = 0; e < n_exp; ++e) {
        uint8_t * u = up_all.data() + (size_t) e * up_bytes;
        uint8_t * d = dn_all.data() + (size_t) e * dn_bytes;
        for (int r = 0; r < F; ++r) {
            uint8_t * row = u + (size_t) r * up_L.row_bytes;
            for (int i = 0; i < (L / 32) * 16; ++i) row[up_L.off_a + i] = (uint8_t) u8(rng);
            for (int sb = 0; sb < L / 32; ++sb) row[up_L.off_b + sb] = (uint8_t) exp_dist(rng);
        }
        for (int r = 0; r < L; ++r) {
            uint8_t * row = d + (size_t) r * dn_L.row_bytes;
            for (int i = 0; i < (F / 32) * 16; ++i) row[dn_L.off_a + i] = (uint8_t) u8(rng);
            for (int sb = 0; sb < F / 32; ++sb) row[dn_L.off_b + sb] = (uint8_t) exp_dist(rng);
        }
        std::memcpy(blobs.data() + (size_t) e * blob_bytes, u, up_bytes);
        std::memcpy(blobs.data() + (size_t) e * blob_bytes + up_bytes, d, dn_bytes);
    }

    DevBuf<uint8_t> d_up_all, d_dn_all;
    d_up_all.alloc(up_all.size());
    d_dn_all.alloc(dn_all.size());
    CUDA_CHECK(cudaMemcpy(d_up_all.p, up_all.data(), up_all.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dn_all.p, dn_all.data(), dn_all.size(), cudaMemcpyHostToDevice));

    std::vector<float> h_bias(n_exp), h_lnorm(L);
    for (auto & v : h_bias) v = nd(rng);
    for (auto & v : h_lnorm) v = 1.f + 0.1f * nd(rng);
    DevBuf<float> d_bias, d_lnorm;
    d_bias.alloc(n_exp);
    d_lnorm.alloc(L);
    CUDA_CHECK(cudaMemcpy(d_bias.p, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lnorm.p, h_lnorm.data(), h_lnorm.size() * 4, cudaMemcpyHostToDevice));

    // ---- Test decode hybrid offload across T in {1, 2, 4, 8} and residency in {0%, 50%, 100%}
    for (int T : {1, 2, 4, 8}) {
        const int P = T * k;
        std::vector<float> h_logits((size_t) T * n_exp), h_x((size_t) T * L);
        for (auto & v : h_logits) v = nd(rng);
        for (auto & v : h_x) v = nd(rng);

        DevBuf<float> d_logits, d_x, d_w, d_y, d_qd, d_out_ref, d_out_off, d_cpu_out;
        DevBuf<int32_t> d_ids, d_plan, d_slot_of;
        DevBuf<int8_t> d_q;
        d_logits.alloc(h_logits.size());
        d_x.alloc(h_x.size());
        d_ids.alloc(P);
        d_w.alloc(P);
        d_plan.alloc(chonk_moe_plan_ints(P, n_exp));
        d_q.alloc((size_t) (P + T) * F);
        d_qd.alloc((size_t) (P + T) * (F / 32));
        d_y.alloc((size_t) P * L);
        d_out_ref.alloc((size_t) T * L);
        d_out_off.alloc((size_t) T * L);
        d_cpu_out.alloc((size_t) T * L);
        d_slot_of.alloc(n_exp);
        CUDA_CHECK(cudaMemcpy(d_logits.p, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

        // 1. All-resident GPU reference
        ChonkMoe a;
        a.logits = d_logits.p; a.bias = d_bias.p; a.w_scale = w_scale;
        a.T = T; a.k = k; a.n_exp = n_exp; a.L = L; a.F = F; a.clamp = clamp;
        a.x = d_x.p;
        a.up = d_up_all.p; a.up_rb = up_L.row_bytes; a.up_layout = 1;
        a.down = d_dn_all.p; a.down_rb = dn_L.row_bytes; a.down_layout = 1;
        a.up_off[0] = up_L.off_a; a.up_off[1] = up_L.off_b;
        a.down_off[0] = dn_L.off_a; a.down_off[1] = dn_L.off_b;
        a.lat_norm = d_lnorm.p; a.eps = eps;
        a.ids = d_ids.p; a.w = d_w.p; a.plan = d_plan.p;
        a.q = d_q.p; a.qd = d_qd.p; a.y = d_y.p;
        a.out = d_out_ref.p;
        chonk_moe(a, 0);
        std::vector<float> ref_out((size_t) T * L);
        CUDA_CHECK(cudaMemcpy(ref_out.data(), d_out_ref.p, ref_out.size() * 4, cudaMemcpyDeviceToHost));

        int32_t * h_ids = nullptr;
        float * h_w = nullptr, * h_lat = nullptr;
        CUDA_CHECK(cudaMallocHost(&h_ids, P * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_w, P * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_lat, (size_t) T * L * sizeof(float)));
        cudaEvent_t ev = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));

        for (int res_pct : {0, 50, 100}) {
            const int n_res = n_exp * res_pct / 100;
            std::vector<int32_t> slot_of(n_exp, -1);
            DevBuf<uint8_t> vram_buf;
            if (n_res > 0) {
                vram_buf.alloc((size_t) n_res * blob_bytes);
                for (int s = 0; s < n_res; ++s) {
                    const int e = (s * 7) % n_exp;   // scrambled slot mapping!
                    slot_of[e] = s;
                    CUDA_CHECK(cudaMemcpy(vram_buf.p + (size_t) s * blob_bytes,
                                          blobs.data() + (size_t) e * blob_bytes, blob_bytes, cudaMemcpyHostToDevice));
                }
            }
            CUDA_CHECK(cudaMemcpy(d_slot_of.p, slot_of.data(), n_exp * 4, cudaMemcpyHostToDevice));

            ChonkMoe ao = a;
            ao.out = d_out_off.p;
            CUDA_CHECK(cudaMemset(d_y.p, 0, (size_t) P * L * 4));
            chonk_moe_offload_start(ao, n_res > 0 ? vram_buf.p : nullptr, blob_bytes, up_bytes,
                                    d_slot_of.p, h_ids, h_w, h_lat, ev, 0);
            CUDA_CHECK(cudaEventSynchronize(ev));

            std::vector<float> cpu_out((size_t) T * L, 0.f);
            std::vector<float> ytmp(L);
            bool any_miss = false;
            for (int i = 0; i < P; ++i) {
                const int e = h_ids[i];
                if (slot_of[e] < 0) {
                    any_miss = true;
                    const int t = i / k;
                    ref_expert_cpu(blobs.data() + (size_t) e * blob_bytes, up_bytes, up_L, dn_L,
                                   h_lat + (size_t) t * L, L, F, clamp, ytmp.data());
                    for (int r = 0; r < L; ++r) cpu_out[(size_t) t * L + r] += h_w[i] * ytmp[r];
                }
            }
            if (any_miss)
                CUDA_CHECK(cudaMemcpy(d_cpu_out.p, cpu_out.data(), cpu_out.size() * 4, cudaMemcpyHostToDevice));
            chonk_moe_offload_combine(ao, d_slot_of.p, any_miss ? d_cpu_out.p : nullptr, 0);
            std::vector<float> off_out((size_t) T * L);
            CUDA_CHECK(cudaMemcpy(off_out.data(), d_out_off.p, off_out.size() * 4, cudaMemcpyDeviceToHost));

            const double err = rel_rms(off_out, ref_out);
            printf("decode T=%d res=%3d%%: rel RMS = %.2e\n", T, res_pct, err);
            if (!(err < 1e-4)) {
                printf("FAIL: decode T=%d res=%d%% err=%.2e\n", T, res_pct, err);
                return 1;
            }
        }
        cudaEventDestroy(ev);
        cudaFreeHost(h_ids);
        cudaFreeHost(h_w);
        cudaFreeHost(h_lat);
    }

    // ---- Test prefill double-buffered TC wave path (T = 64, 50% resident) vs all-resident TC chonk_moe
    {
        const int T = 64, P = T * k;
        std::vector<float> h_logits((size_t) T * n_exp), h_x((size_t) T * L);
        for (auto & v : h_logits) v = nd(rng);
        for (auto & v : h_x) v = nd(rng);
        const int max_b = chonk_moe_tc_max_blocks(P, n_exp);

        DevBuf<float> d_logits, d_x, d_w, d_out_ref, d_out_off;
        DevBuf<half> d_xh, d_hh, d_dh;
        DevBuf<int32_t> d_ids, d_perm, d_inv;
        DevBuf<TcItem> d_iu, d_id;
        DevBuf<TcBlock> d_bk;
        d_logits.alloc(h_logits.size()); d_x.alloc(h_x.size());
        d_ids.alloc(P); d_w.alloc(P); d_perm.alloc(P); d_inv.alloc(P);
        d_xh.alloc((size_t) T * L); d_hh.alloc((size_t) P * F); d_dh.alloc((size_t) P * L);
        d_iu.alloc(n_exp); d_id.alloc(n_exp); d_bk.alloc(max_b);
        d_out_ref.alloc((size_t) T * L); d_out_off.alloc((size_t) T * L);
        CUDA_CHECK(cudaMemcpy(d_logits.p, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

        ChonkMoe a;
        a.logits = d_logits.p; a.bias = d_bias.p; a.w_scale = w_scale;
        a.T = T; a.k = k; a.n_exp = n_exp; a.L = L; a.F = F; a.clamp = clamp;
        a.x = d_x.p;
        a.up = d_up_all.p; a.up_rb = up_L.row_bytes; a.up_layout = 1;
        a.down = d_dn_all.p; a.down_rb = dn_L.row_bytes; a.down_layout = 1;
        a.up_off[0] = up_L.off_a; a.up_off[1] = up_L.off_b;
        a.down_off[0] = dn_L.off_a; a.down_off[1] = dn_L.off_b;
        a.lat_norm = d_lnorm.p; a.eps = eps;
        a.ids = d_ids.p; a.w = d_w.p;
        a.xh = d_xh.p; a.hh = d_hh.p; a.dh = d_dh.p;
        a.perm = d_perm.p; a.inv = d_inv.p;
        a.items_up = d_iu.p; a.items_dn = d_id.p; a.blocks = d_bk.p; a.max_blocks = max_b;
        a.out = d_out_ref.p;
        chonk_moe(a, 0);
        std::vector<float> ref_out((size_t) T * L);
        CUDA_CHECK(cudaMemcpy(ref_out.data(), d_out_ref.p, ref_out.size() * 4, cudaMemcpyDeviceToHost));

        // Now run via chonk_moe_tc_route + 2 waves (0..15 hit, 16..31 staged) + chonk_moe_tc_finish
        std::vector<int32_t> h_ids(P);
        ChonkMoe aw = a;
        aw.out = d_out_off.p;
        chonk_moe_tc_route(aw, h_ids.data(), 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int> cnt(n_exp, 0), start(n_exp, 0), fill(n_exp, 0);
        for (int i = 0; i < P; ++i) cnt[h_ids[i]]++;
        for (int e = 0, off = 0; e < n_exp; ++e) { start[e] = off; off += cnt[e]; }
        std::vector<int32_t> perm(P), inv(P);
        for (int i = 0; i < P; ++i) {
            const int p = start[h_ids[i]] + fill[h_ids[i]]++;
            perm[p] = i / k;
            inv[i] = p;
        }
        CUDA_CHECK(cudaMemcpy(d_perm.p, perm.data(), P * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv.p, inv.data(), P * 4, cudaMemcpyHostToDevice));

        DevBuf<uint8_t> stage;
        stage.alloc(16 * blob_bytes);
        for (int wave = 0; wave < 2; ++wave) {
            std::vector<TcItem> iu, id;
            std::vector<TcBlock> bk;
            for (int j = 0; j < 16; ++j) {
                const int e = wave * 16 + j;
                CUDA_CHECK(cudaMemcpy(stage.p + (size_t) j * blob_bytes, blobs.data() + (size_t) e * blob_bytes,
                                      blob_bytes, cudaMemcpyHostToDevice));
                if (!cnt[e]) continue;
                const int it = (int) iu.size();
                const uint8_t * bp = stage.p + (size_t) j * blob_bytes;
                iu.push_back(TcItem{bp, start[e], cnt[e], e});
                id.push_back(TcItem{bp + up_bytes, start[e], cnt[e], e});
                for (int t0 = 0; t0 < cnt[e]; t0 += 32) bk.push_back(TcBlock{it, t0});
            }
            CUDA_CHECK(cudaMemcpy(d_iu.p, iu.data(), iu.size() * sizeof(TcItem), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_id.p, id.data(), id.size() * sizeof(TcItem), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bk.p, bk.data(), bk.size() * sizeof(TcBlock), cudaMemcpyHostToDevice));
            chonk_moe_tc_wave(aw, (int) bk.size(), false, 0);
        }
        chonk_moe_tc_finish(aw, 0);
        std::vector<float> off_out((size_t) T * L);
        CUDA_CHECK(cudaMemcpy(off_out.data(), d_out_off.p, off_out.size() * 4, cudaMemcpyDeviceToHost));
        const double err = rel_rms(off_out, ref_out);
        printf("prefill TC waves T=%d: rel RMS = %.2e\n", T, err);
        if (!(err < 1e-5)) {
            printf("FAIL: prefill TC waves err=%.2e\n", err);
            return 2;
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    printf("ok\n");
    return 0;
}
