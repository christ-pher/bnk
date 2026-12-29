#include <cstdlib>
#include <cstdint>
#include "kernels/gemm.h"

#include <stdexcept>
#include <algorithm>
#include <string>

namespace bnk {

#define CUBLAS_CHECK(x)                                                                                    \
    do {                                                                                                   \
        cublasStatus_t s_ = (x);                                                                           \
        if (s_ != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS error " + std::to_string(s_)); \
    } while (0)

__device__ __forceinline__ float sat_h_gemm(float v) { return fminf(fmaxf(v, -65504.f), 65504.f); }

__global__ void f32_to_f16_k(const float * __restrict__ x, half * __restrict__ y, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __float2half_rn(sat_h_gemm(x[i]));
}
__global__ void f32_to_f16_vec4_k(const float4 * __restrict__ x, uint2 * __restrict__ y, int64_t n4) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = x[i];
        const half2 a = __floats2half2_rn(sat_h_gemm(v.x), sat_h_gemm(v.y));
        const half2 b = __floats2half2_rn(sat_h_gemm(v.z), sat_h_gemm(v.w));
        uint2 out;
        out.x = *(const uint32_t *) &a;
        out.y = *(const uint32_t *) &b;
        y[i] = out;
    }
}
void f32_to_f16(const float * x, half * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    if ((n & 3) == 0 && (((uintptr_t) x & 15) == 0) && (((uintptr_t) y & 7) == 0)) {
        const int64_t n4 = n >> 2, b = (n4 + 255) / 256;
        f32_to_f16_vec4_k<<<(int) (b < 65535 * 4 ? b : 65535 * 4), 256, 0, s>>>((const float4 *) x, (uint2 *) y, n4);
        return;
    }
    const int64_t b = (n + 255) / 256;
    f32_to_f16_k<<<(int) (b < 65535 * 4 ? b : 65535 * 4), 256, 0, s>>>(x, y, n);
}

__global__ void f16_to_f32_k(const half * __restrict__ x, float * __restrict__ y, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __half2float(x[i]);
}
void f16_to_f32(const half * x, float * y, int64_t n, cudaStream_t s) {
    const int64_t b = (n + 255) / 256;
    f16_to_f32_k<<<(int) (b < 65535 * 4 ? b : 65535 * 4), 256, 0, s>>>(x, y, n);
}
// rows x cols with a row stride: 2D grid avoids 64-bit div/mod
__global__ void f32_to_f16_rows_k(const float * __restrict__ x, int64_t ldx, int rows, int64_t cols, half * __restrict__ y) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    for (int r = blockIdx.y; r < rows; r += gridDim.y)
        y[(int64_t) r * cols + c] = __float2half_rn(sat_h_gemm(x[(int64_t) r * ldx + c]));
}
void f32_to_f16_rows(const float * x, int64_t ldx, int rows, int64_t cols, half * y, cudaStream_t s) {
    if (rows <= 0 || cols <= 0) return;
    const int gx = (int) ((cols + 255) / 256);
    const int gy = rows < 65535 ? rows : 65535;
    f32_to_f16_rows_k<<<dim3(gx, gy), 256, 0, s>>>(x, ldx, rows, cols, y);
}

// grid.x = rows (grid.y is capped at 65535; a chunk of 8192 tokens routes 81920 rows)
__global__ void gather_rows_f16_k(const float * x, int64_t cols, const int32_t * rows, half * y) {
    const int i = blockIdx.x;
    const float * src = x + (int64_t) rows[i] * cols;
    for (int64_t c = blockIdx.y * blockDim.x + threadIdx.x; c < cols; c += gridDim.y * blockDim.x)
        y[(int64_t) i * cols + c] = __float2half_rn(sat_h_gemm(src[c]));
}
void gather_rows_f16(const float * x, int64_t cols, const int32_t * rows, int n, half * y, cudaStream_t s) {
    if (n <= 0) return;
    gather_rows_f16_k<<<dim3(n, (unsigned) ((cols + 255) / 256)), 256, 0, s>>>(x, cols, rows, y);
}

__global__ void swiglu_f16_k(const half * gu, half * h, int F) {
    const int p = blockIdx.y;
    for (int f = blockIdx.x * blockDim.x + threadIdx.x; f < F; f += gridDim.x * blockDim.x) {
        const float g = __half2float(gu[(int64_t) p * 2 * F + f]);
        const float u = __half2float(gu[(int64_t) p * 2 * F + F + f]);
        h[(int64_t) p * F + f] = __float2half(g / (1.f + __expf(-g)) * u);
    }
}
void swiglu_f16(const half * gu, half * h, int P, int F, cudaStream_t s) {
    if (P <= 0) return;
    swiglu_f16_k<<<dim3((F + 255) / 256, P), 256, 0, s>>>(gu, h, F);
}

__global__ void moe_gather_sum_k(const half * __restrict__ D, const int32_t * __restrict__ inv, const float * __restrict__ w,
                                 int k, int E, const float * __restrict__ base, const float * __restrict__ scale,
                                 const float * __restrict__ extra, float * __restrict__ out) {
    const int t = blockIdx.y;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < E; e += gridDim.x * blockDim.x) {
        float acc = base ? base[(int64_t) t * E + e] * (scale ? scale[t] : 1.f) : 0.f;
        if (extra) acc += extra[(int64_t) t * E + e];
        for (int j = 0; j < k; ++j) acc += w[t * k + j] * __half2float(D[(int64_t) inv[t * k + j] * E + e]);
        out[(int64_t) t * E + e] = acc;
    }
}
__global__ void moe_gather_sum_vec4_k(const half * __restrict__ D, const int32_t * __restrict__ inv, const float * __restrict__ w,
                                      int k, int E4, const float * __restrict__ base, const float * __restrict__ scale,
                                      const float * __restrict__ extra, float * __restrict__ out) {
    __shared__ int32_t s_inv[32];
    __shared__ float s_w[32];
    const int t = blockIdx.y;
    if (threadIdx.x < k) {
        s_inv[threadIdx.x] = inv[t * k + threadIdx.x];
        s_w[threadIdx.x] = w[t * k + threadIdx.x];
    }
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E4) return;
    const int64_t E = (int64_t) E4 * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (base) {
        const float sc = scale ? scale[t] : 1.f;
        const float4 b = ((const float4 *) (base + (int64_t) t * E))[i];
        acc = make_float4(b.x * sc, b.y * sc, b.z * sc, b.w * sc);
    }
    if (extra) {
        const float4 ex = ((const float4 *) (extra + (int64_t) t * E))[i];
        acc.x += ex.x; acc.y += ex.y; acc.z += ex.z; acc.w += ex.w;
    }
    for (int j = 0; j < k; ++j) {
        const float wj = s_w[j];
        const uint2 d4 = ((const uint2 *) (D + (int64_t) s_inv[j] * E))[i];
        const half2 h0 = *(const half2 *) &d4.x;
        const half2 h1 = *(const half2 *) &d4.y;
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        acc.x += wj * f0.x; acc.y += wj * f0.y; acc.z += wj * f1.x; acc.w += wj * f1.y;
    }
    ((float4 *) (out + (int64_t) t * E))[i] = acc;
}
void moe_gather_sum(const half * D, const int32_t * inv, const float * w, int N, int k, int E, const float * base,
                    const float * scale, const float * extra, float * out, cudaStream_t s) {
    if ((E & 3) == 0 && k <= 32)
        moe_gather_sum_vec4_k<<<dim3((E / 4 + 255) / 256, N), 256, 0, s>>>(D, inv, w, k, E / 4, base, scale, extra, out);
    else
        moe_gather_sum_k<<<dim3((E + 255) / 256, N), 256, 0, s>>>(D, inv, w, k, E, base, scale, extra, out);
}

Gemm::~Gemm() {
    if (ptrs_) cudaFree(ptrs_);
    if (h_) cublasDestroy(h_);
    if (w16_) cudaFree(w16_);
    if (x16_) cudaFree(x16_);
}

void Gemm::init(cudaStream_t s, size_t max_w_elems, size_t max_x_elems) {
    st_ = s;
    CUBLAS_CHECK(cublasCreate(&h_));
    CUBLAS_CHECK(cublasSetStream(h_, s));
    CUBLAS_CHECK(cublasSetMathMode(h_, CUBLAS_TENSOR_OP_MATH));
    wcap_ = max_w_elems;
    xcap_ = max_x_elems;
    if (cudaMalloc(&w16_, wcap_ * 2) != cudaSuccess || cudaMalloc(&x16_, xcap_ * 2) != cudaSuccess)
        throw std::runtime_error("gemm: workspace allocation failed");
}

void Gemm::raw(const half * W, int M, int K, const half * X, int64_t ldx, int N, float * Y, int64_t ldy, float beta) {
    const float alpha = 1.f;
    // column-major view: Y^T (M x N) = W (row-major M x K, i.e. K x M col-major, transposed) . X^T (K x N)
    CUBLAS_CHECK(cublasGemmEx(h_, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, W, CUDA_R_16F, K, X, CUDA_R_16F,
                              (int) ldx, &beta, Y, CUDA_R_32F, (int) ldy, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void Gemm::raw_f16(const half * W, int M, int K, const half * X, int64_t ldx, int N, half * Y16, int64_t ldy, float beta) {
    const float alpha = 1.f;
    CUBLAS_CHECK(cublasGemmEx(h_, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, W, CUDA_R_16F, K, X, CUDA_R_16F,
                              (int) ldx, &beta, Y16, CUDA_R_16F, (int) ldy, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

const half * Gemm::prepare_w(const QMat & W) {
    static const bool copy_f16 = getenv("BNK_GEMM_F16_COPY") != nullptr;
    if (!copy_f16 && W.type == 1 /* GGML_TYPE_F16 */ && W.layout == 0 && W.scale == 1.f &&
        W.row_bytes == (size_t) W.cols * 2 && W.cols % 8 == 0 && ((uintptr_t) W.data & 15) == 0) {
        return (const half *) W.data;
    }
    if ((size_t) W.rows * W.cols > wcap_) throw std::runtime_error("gemm: prepare_w weight larger than workspace");
    dequant_rows_f16(W, 0, W.rows, w16_, st_);
    return w16_;
}

void Gemm::run_h_f16(const QMat & W, const half * X, int64_t ldx, int N, half * Y16, int64_t ldy, bool accumulate) {
    static const bool copy_f16 = getenv("BNK_GEMM_F16_COPY") != nullptr;
    if (!copy_f16 && W.type == 1 /* GGML_TYPE_F16 */ && W.layout == 0 && W.scale == 1.f &&
        W.row_bytes == (size_t) W.cols * 2 && W.cols % 8 == 0 && ((uintptr_t) W.data & 15) == 0) {
        raw_f16((const half *) W.data, (int) W.rows, (int) W.cols, X, ldx, N, Y16, ldy, accumulate ? 1.f : 0.f);
        return;
    }
    if ((size_t) W.rows * W.cols <= wcap_) {
        dequant_rows_f16(W, 0, W.rows, w16_, st_);
        raw_f16(w16_, (int) W.rows, (int) W.cols, X, ldx, N, Y16, ldy, accumulate ? 1.f : 0.f);
        return;
    }
    const int64_t step = (int64_t) (wcap_ / (size_t) W.cols) / 64 * 64;
    if (step < 64) throw std::runtime_error("gemm: weight larger than the workspace");
    for (int64_t r0 = 0; r0 < W.rows; r0 += step) {
        const int n = (int) std::min<int64_t>(step, W.rows - r0);
        dequant_rows_f16(W, r0, n, w16_, st_);
        raw_f16(w16_, n, (int) W.cols, X, ldx, N, Y16 + r0, ldy, accumulate ? 1.f : 0.f);
    }
}

void Gemm::run_h(const QMat & W, const half * X, int64_t ldx, int N, float * Y, int64_t ldy, bool accumulate) {
    // plain row-major fp16 weights (BF16 checkpoints converted at load): cuBLAS reads them where they are, instead
    // of a copy into the workspace per call (Qwen4-35B-A3B 64K read: 1.0 s of copies; BNK_GEMM_F16_COPY=1: the copy)
    static const bool copy_f16 = getenv("BNK_GEMM_F16_COPY") != nullptr;
    if (!copy_f16 && W.type == 1 /* GGML_TYPE_F16 */ && W.layout == 0 && W.scale == 1.f &&
        W.row_bytes == (size_t) W.cols * 2 && W.cols % 8 == 0 && ((uintptr_t) W.data & 15) == 0) {
        raw((const half *) W.data, (int) W.rows, (int) W.cols, X, ldx, N, Y, ldy, accumulate ? 1.f : 0.f);
        return;
    }
    if ((size_t) W.rows * W.cols <= wcap_) {
        dequant_rows_f16(W, 0, W.rows, w16_, st_);
        raw(w16_, (int) W.rows, (int) W.cols, X, ldx, N, Y, ldy, accumulate ? 1.f : 0.f);
        return;
    }
    // a weight larger than the workspace (a DeepSeek prompt helper's layers, sized out of it): by row ranges, each
    // dequantized in turn into the workspace and multiplied into its columns of Y
    const int64_t step = (int64_t) (wcap_ / (size_t) W.cols) / 64 * 64;
    if (step < 64) throw std::runtime_error("gemm: weight larger than the workspace");
    for (int64_t r0 = 0; r0 < W.rows; r0 += step) {
        const int n = (int) std::min<int64_t>(step, W.rows - r0);
        dequant_rows_f16(W, r0, n, w16_, st_);
        raw(w16_, n, (int) W.cols, X, ldx, N, Y + r0, ldy, accumulate ? 1.f : 0.f);
    }
}

void Gemm::run(const QMat & W, const float * X, int64_t ldx, int N, float * Y, int64_t ldy, bool accumulate) {
    if ((size_t) N * W.cols > xcap_) throw std::runtime_error("gemm: input larger than the workspace");
    if (ldx == W.cols) f32_to_f16(X, x16_, (int64_t) N * W.cols, st_);
    else f32_to_f16_rows(X, ldx, N, W.cols, x16_, st_);
    run_h(W, x16_, W.cols, N, Y, ldy, accumulate);
}

void Gemm::project_groups(const QMat & W, const float * X, int N, int G, float * Y, half * input_scratch) {
    const int M = (int) W.rows / G, K = (int) W.cols;
    if ((size_t) W.rows * K > wcap_) throw std::runtime_error("gemm: grouped weight larger than workspace");
    f32_to_f16(X, input_scratch, (int64_t) N * G * K, st_);
    dequant_rows_f16(W, 0, W.rows, w16_, st_);
    const float one = 1.f, zero = 0.f;
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(h_, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one,
                                          w16_, CUDA_R_16F, K, (int64_t) M * K,
                                          input_scratch, CUDA_R_16F, G * K, K, &zero,
                                          Y, CUDA_R_32F, G * M, M, G, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void Gemm::grouped_h(const std::vector<const half *> & W, const std::vector<const half *> & X,
                     const std::vector<half *> & Y, const std::vector<int> & N, int M, int K) {
    const int G = (int) W.size();
    if (G == 0) return;
    std::vector<cublasOperation_t> ta(G, CUBLAS_OP_T), tb(G, CUBLAS_OP_N);
    std::vector<int> m(G, M), k(G, K), lda(G, K), ldb(G, K), ldc(G, M), gs(G, 1);
    std::vector<float> alpha(G, 1.f), beta(G, 0.f);
    if (G > ptr_cap_) {
        if (ptrs_) cudaFree(ptrs_);
        ptr_cap_ = std::max(G, 256);
        if (cudaMalloc(&ptrs_, (size_t) 3 * ptr_cap_ * sizeof(void *)) != cudaSuccess)
            throw std::runtime_error("gemm: pointer arrays");
    }
    std::vector<const void *> host(3 * (size_t) G);
    for (int i = 0; i < G; ++i) {
        host[i] = W[i];
        host[G + i] = X[i];
        host[2 * G + i] = Y[i];
    }
    if (cudaMemcpyAsync(ptrs_, host.data(), host.size() * sizeof(void *), cudaMemcpyHostToDevice, st_) != cudaSuccess)
        throw std::runtime_error("gemm: pointer upload");
    CUBLAS_CHECK(cublasGemmGroupedBatchedEx(h_, ta.data(), tb.data(), m.data(), (int *) N.data(), k.data(),
                                            alpha.data(), (const void * const *) ptrs_, CUDA_R_16F, lda.data(),
                                            (const void * const *) (ptrs_ + G), CUDA_R_16F, ldb.data(), beta.data(),
                                            (void * const *) (ptrs_ + 2 * G), CUDA_R_16F, ldc.data(), G, gs.data(),
                                            CUBLAS_COMPUTE_32F));
    // the pageable `host` array must outlive the copy: cudaMemcpyAsync from pageable memory has returned only
    // after staging it, so it is safe to let it go here
}

}  // namespace bnk
