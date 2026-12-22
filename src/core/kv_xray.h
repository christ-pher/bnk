#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/util.h"

namespace bnk {

inline const char * kv_xray_dir() {
    static const char * d = std::getenv("BNK_KV_XRAY_DIR");
    return (d && d[0]) ? d : nullptr;
}

inline bool kv_xray_enabled() { return kv_xray_dir() != nullptr; }

inline int kv_xray_pos() {
    static const int p = std::getenv("BNK_KV_XRAY_POS") ? std::atoi(std::getenv("BNK_KV_XRAY_POS")) : 16384;
    return p;
}

inline int kv_xray_steps() {
    static const int s = std::getenv("BNK_KV_XRAY_STEPS") ? std::atoi(std::getenv("BNK_KV_XRAY_STEPS")) : 64;
    return s;
}

// Dumps ground-truth FP16 K/V cache at pos0 == kv_xray_pos(), then appends Q (and new K/V, optional
// Inkling R/sink/rel_bias, optional pre-gate attn_o) for kv_xray_steps() consecutive single-token decode steps.
inline void kv_xray_capture(const char * tag, int layer, int rank, int H, int Hkv, int D, int n_rot, int pos0, int T,
                            const float * d_q, int64_t ldq, const half * d_kc, const half * d_vc,
                            const float * d_attn_o, const float * d_R, int64_t ldr, const float * d_sink, int64_t lds,
                            const float * d_rel_bias, int extent, int n_rel, cudaStream_t st) {
    const char * dir = kv_xray_dir();
    if (!dir || T != 1) return;
    const int p_start = kv_xray_pos();
    const int n_steps = kv_xray_steps();
    if (pos0 < p_start || pos0 >= p_start + n_steps) return;

    CUDA_CHECK(cudaStreamSynchronize(st));

    char base[512];
    std::snprintf(base, sizeof(base), "%s/%s_L%02d_R%d", dir, tag, layer, rank);
    const std::string pK = std::string(base) + "_K.f16";
    const std::string pV = std::string(base) + "_V.f16";
    const std::string pQ = std::string(base) + "_Q.f32";
    const std::string pO = std::string(base) + "_O.f32";
    const std::string pR = std::string(base) + "_R.f32";
    const std::string pS = std::string(base) + "_sink.f32";
    const std::string pRB = std::string(base) + "_relbias.f32";

    const size_t kv_row = (size_t) Hkv * D;
    if (pos0 == p_start) {
        const size_t n_init = (size_t) (pos0 + 1) * kv_row;
        std::vector<uint16_t> buf(n_init);
        CUDA_CHECK(cudaMemcpy(buf.data(), d_kc, n_init * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (FILE * f = std::fopen(pK.c_str(), "wb")) {
            std::fwrite(buf.data(), sizeof(uint16_t), n_init, f);
            std::fclose(f);
        }
        CUDA_CHECK(cudaMemcpy(buf.data(), d_vc, n_init * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (FILE * f = std::fopen(pV.c_str(), "wb")) {
            std::fwrite(buf.data(), sizeof(uint16_t), n_init, f);
            std::fclose(f);
        }
        if (d_rel_bias && extent > 0 && n_rel > 0) {
            std::vector<float> rb((size_t) extent * n_rel);
            CUDA_CHECK(cudaMemcpy(rb.data(), d_rel_bias, rb.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (FILE * f = std::fopen(pRB.c_str(), "wb")) {
                std::fwrite(rb.data(), sizeof(float), rb.size(), f);
                std::fclose(f);
            }
        }
        // Truncate step files on first capture
        if (FILE * f = std::fopen(pQ.c_str(), "wb")) std::fclose(f);
        if (d_attn_o) { if (FILE * f = std::fopen(pO.c_str(), "wb")) std::fclose(f); }
        if (d_R) { if (FILE * f = std::fopen(pR.c_str(), "wb")) std::fclose(f); }
        if (d_sink) { if (FILE * f = std::fopen(pS.c_str(), "wb")) std::fclose(f); }

        static std::mutex mu;
        std::lock_guard<std::mutex> lk(mu);
        const std::string meta = std::string(dir) + "/meta.jsonl";
        if (FILE * f = std::fopen(meta.c_str(), "a")) {
            std::fprintf(f,
                         "{\"tag\":\"%s\",\"layer\":%d,\"rank\":%d,\"H\":%d,\"Hkv\":%d,\"D\":%d,\"n_rot\":%d,"
                         "\"pos0\":%d,\"steps\":%d,\"extent\":%d,\"n_rel\":%d,\"has_o\":%d}\n",
                         tag, layer, rank, H, Hkv, D, n_rot, p_start, n_steps, extent, n_rel, d_attn_o ? 1 : 0);
            std::fclose(f);
        }
    } else {
        std::vector<uint16_t> row(kv_row);
        CUDA_CHECK(cudaMemcpy(row.data(), d_kc + (size_t) pos0 * kv_row, kv_row * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (FILE * f = std::fopen(pK.c_str(), "ab")) {
            std::fwrite(row.data(), sizeof(uint16_t), kv_row, f);
            std::fclose(f);
        }
        CUDA_CHECK(cudaMemcpy(row.data(), d_vc + (size_t) pos0 * kv_row, kv_row * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (FILE * f = std::fopen(pV.c_str(), "ab")) {
            std::fwrite(row.data(), sizeof(uint16_t), kv_row, f);
            std::fclose(f);
        }
    }

    // Q [H, D]
    {
        std::vector<float> q((size_t) H * D);
        CUDA_CHECK(cudaMemcpy(q.data(), d_q, q.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (FILE * f = std::fopen(pQ.c_str(), "ab")) {
            std::fwrite(q.data(), sizeof(float), q.size(), f);
            std::fclose(f);
        }
    }
    if (d_attn_o) {
        std::vector<float> o((size_t) H * D);
        CUDA_CHECK(cudaMemcpy(o.data(), d_attn_o, o.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (FILE * f = std::fopen(pO.c_str(), "ab")) {
            std::fwrite(o.data(), sizeof(float), o.size(), f);
            std::fclose(f);
        }
    }
    if (d_R && n_rel > 0) {
        std::vector<float> R((size_t) H * n_rel);
        CUDA_CHECK(cudaMemcpy(R.data(), d_R, R.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (FILE * f = std::fopen(pR.c_str(), "ab")) {
            std::fwrite(R.data(), sizeof(float), R.size(), f);
            std::fclose(f);
        }
    }
    if (d_sink) {
        std::vector<float> sk((size_t) H);
        CUDA_CHECK(cudaMemcpy(sk.data(), d_sink, sk.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (FILE * f = std::fopen(pS.c_str(), "ab")) {
            std::fwrite(sk.data(), sizeof(float), sk.size(), f);
            std::fclose(f);
        }
    }
}

}  // namespace bnk
