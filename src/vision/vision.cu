#include "vision/vision.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "core/util.h"
#include "ggml.h"
#include "kernels/mma.cuh"

namespace bnk {

#define BLAS_CHECK(x)                                                                                    \
    do {                                                                                                 \
        cublasStatus_t s_ = (x);                                                                         \
        if (s_ != CUBLAS_STATUS_SUCCESS)                                                                 \
            throw std::runtime_error("cuBLAS error " + std::to_string((int) s_) + " at " + __FILE__ + ":" + \
                                     std::to_string(__LINE__));                                          \
    } while (0)

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
// block-wide reduction (sum or max); `sh` holds 32 floats
template <bool MAX>
__device__ __forceinline__ float block_red(float v, float * sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = MAX ? warp_max(v) : warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = threadIdx.x < nw ? sh[threadIdx.x] : (MAX ? -FLT_MAX : 0.f);
    if (wid == 0) v = MAX ? warp_max(v) : warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}

static inline int nblk(int64_t n, int t) { return (int) ((n + t - 1) / t); }

// patch p of the encoder's order (2x2 merge blocks row-major over the merged grid, each block row-major) ->
// its row and column in the patch grid
__host__ __device__ __forceinline__ void patch_rc(int p, int gw, int merge, int * r, int * c) {
    const int mm = merge * merge, blk = p / mm, in = p % mm, bw = gw / merge;
    *r = (blk / bw) * merge + in / merge;
    *c = (blk % bw) * merge + in % merge;
}

// x[p][:] = y[p][:] + bias + the position table bilinearly resized (corners aligned) to the gh x gw grid
__global__ void pos_embed_k(const float * y, const float * bias, const float * table, float * x, int E, int gh,
                            int gw, int side, int merge) {
    const int p = blockIdx.x;
    int r, c;
    patch_rc(p, gw, merge, &r, &c);
    const float fy = gh > 1 ? (float) r * (side - 1) / (gh - 1) : 0.f;
    const float fx = gw > 1 ? (float) c * (side - 1) / (gw - 1) : 0.f;
    const int y0 = (int) floorf(fy), x0 = (int) floorf(fx);
    const int y1 = min(y0 + 1, side - 1), x1 = min(x0 + 1, side - 1);
    const float dy = fy - y0, dx = fx - x0;
    const float w00 = (1 - dy) * (1 - dx), w01 = (1 - dy) * dx, w10 = dy * (1 - dx), w11 = dy * dx;
    const float * t00 = table + (int64_t) (y0 * side + x0) * E, * t01 = table + (int64_t) (y0 * side + x1) * E;
    const float * t10 = table + (int64_t) (y1 * side + x0) * E, * t11 = table + (int64_t) (y1 * side + x1) * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x)
        x[(int64_t) p * E + i] = y[(int64_t) p * E + i] + bias[i] + w00 * t00[i] + w01 * t01[i] + w10 * t10[i] +
                                 w11 * t11[i];
}

__device__ __forceinline__ float sat_h_v(float v) { return fminf(fmaxf(v, -65504.f), 65504.f); }

// LayerNorm of fp32 rows (E wide) -> fp16
__global__ void layernorm_k(const float * x, const float * w, const float * b, half * y, int E, float eps) {
    __shared__ float sh[32];
    const float * xr = x + (int64_t) blockIdx.x * E;
    float s = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) s += xr[i];
    const float mean = block_red<false>(s, sh) / E;
    float v = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) { const float d = xr[i] - mean; v += d * d; }
    const float rstd = rsqrtf(block_red<false>(v, sh) / E + eps);
    for (int i = threadIdx.x; i < E; i += blockDim.x)
        y[(int64_t) blockIdx.x * E + i] = __float2half_rn(sat_h_v((xr[i] - mean) * rstd * w[i] + b[i]));
}

// qkv rows [n][3E] of patches p0.. (fp32, bias not yet added) -> q, k, v [N][E] fp16; q and k rotated by the patch's
// row (first half of each head's rotary pairs) and column (second half), pairs (i, i + D/2)
__global__ void qkv_rope_k(const float * qkv, const float * bias, half * q, half * k, half * v, int E, int H,
                           int gw, int merge, float base, int p0) {
    const int p = p0 + blockIdx.x;
    int r, c;
    patch_rc(p, gw, merge, &r, &c);
    const int D = E / H, half_d = D / 2, quarter = D / 4;
    const float * row = qkv + (int64_t) blockIdx.x * 3 * E;
    for (int j = threadIdx.x; j < H * half_d; j += blockDim.x) {
        const int h = j / half_d, i = j % half_d;
        const int sec = i < quarter ? i : i - quarter;
        const float theta = (float) (i < quarter ? r : c) * powf(base, -2.f * sec / half_d);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const int a = h * D + i, bb = a + half_d;
        for (int part = 0; part < 2; ++part) {
            const float x0 = row[part * E + a] + bias[part * E + a], x1 = row[part * E + bb] + bias[part * E + bb];
            half * o = part ? k : q;
            o[(int64_t) p * E + a] = __float2half_rn(sat_h_v(x0 * cs - x1 * sn));
            o[(int64_t) p * E + bb] = __float2half_rn(sat_h_v(x1 * cs + x0 * sn));
        }
    }
    for (int i = threadIdx.x; i < E; i += blockDim.x) v[(int64_t) p * E + i] = __float2half_rn(sat_h_v(row[2 * E + i] + bias[2 * E + i]));
}

// x += y + b (b may be null)
__global__ void residual_k(float * x, const float * y, const float * b, int E, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i] + (b ? b[i % E] : 0.f);
}

// RMSNorm of fp32 rows (E wide) -> fp16 (DeepSeek's ViT: weight * (x * rsqrt(mean(x^2) + eps)) in fp32)
__global__ void rmsnorm_k(const float * x, const float * w, half * y, int E, float eps) {
    __shared__ float sh[32];
    const float * xr = x + (int64_t) blockIdx.x * E;
    float s = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) s += xr[i] * xr[i];
    const float r = rsqrtf(block_red<false>(s, sh) / E + eps);
    for (int i = threadIdx.x; i < E; i += blockDim.x) y[(int64_t) blockIdx.x * E + i] = __float2half_rn(sat_h_v(w[i] * (xr[i] * r)));
}

// SwiGLU: rows of [gate | up] (fp32, 2F wide) -> silu(gate) * up (fp16, F wide)
__global__ void silu_mul_k(const float * gu, half * h, int F, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / F, j = i % F;
    const float g = gu[r * 2 * F + j], u = gu[r * 2 * F + F + j];
    h[i] = __float2half_rn(sat_h_v(g / (1.f + __expf(-g)) * u));
}

// the aligner's input: each cell (ly, lx) of the merged grid gets its 3x3 block of normalized patches, ordered as
// torch's unfold (channel, ky, kx); patches past the grid's edge are zeros (the reference pads after the norm)
__global__ void unfold_k(const half * xn, half * u, int E, int nvh, int nvw, int gw, int m) {
    const int cell = blockIdx.x, ly = cell / gw, lx = cell % gw, mm = m * m;
    half * dst = u + (int64_t) cell * E * mm;
    for (int j = threadIdx.x; j < E * mm; j += blockDim.x) {
        const int ch = j / mm, ky = (j % mm) / m, kx = j % m, r = ly * m + ky, c = lx * m + kx;
        dst[j] = r < nvh && c < nvw ? xn[((int64_t) r * nvw + c) * E + ch] : __float2half(0.f);
    }
}

// columns [c0, c0 + nc) of rows y (ld wide): exact GELU of y + b (b: the part's nc values) -> o (fp16, ld wide), or
// just y + b in place
template <bool GELU>
__global__ void cols_bias_k(float * y, const float * b, half * o, int ld, int c0, int nc, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / nc, j = i % nc, at = r * ld + c0 + j;
    const float x = y[at] + b[j];
    if (GELU) o[at] = __float2half_rn(sat_h_v(0.5f * x * (1.f + erff(x * 0.70710678f))));
    else y[at] = x;
}

// y16 = gelu(y + b): tanh approximation (the ViT's MLP) or exact (the merger)
template <bool TANH>
__global__ void gelu_k(const float * y, const float * b, half * o, int E, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = y[i] + b[i % E];
    const float g = TANH ? 0.5f * x * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)))
                         : 0.5f * x * (1.f + erff(x * 0.70710678f));
    o[i] = __float2half_rn(sat_h_v(g));
}

__global__ void add_bias_k(float * y, const float * b, int E, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += b[i % E];
}

// softmax of each row of S (n wide, fp16), in place: max and sum in one pass (online), then the probabilities
__global__ void softmax_k(half * S, int n) {
    __shared__ float shm[32], shl[32];
    half * s = S + (int64_t) blockIdx.x * n;
    float m = -FLT_MAX, l = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = sat_h_v(__half2float(s[i]));
        if (x > m) { l = l * __expf(m - x) + 1.f; m = x; }
        else l += __expf(x - m);
    }
    const float gm = block_red<true>(m, shm);
    const float gl = block_red<false>(l * __expf(m - gm), shl);
    const float inv = gl > 0.f ? 1.f / gl : 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s[i] = __float2half_rn(sat_h_v(__expf(sat_h_v(__half2float(s[i])) - gm) * inv));
}

float bf16_to_f32(uint16_t v) {
    const uint32_t u = (uint32_t) v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// a GGUF tensor's values as fp32 (F32, F16, BF16)
std::vector<float> to_f32(const TensorRef & t) {
    const int64_t n = t.ne[0] * t.nrows();
    std::vector<float> out(n);
    if (t.type == GGML_TYPE_F32) memcpy(out.data(), t.data, n * 4);
    else if (t.type == GGML_TYPE_BF16) for (int64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(((const uint16_t *) t.data)[i]);
    else if (t.type == GGML_TYPE_F16) for (int64_t i = 0; i < n; ++i) out[i] = ggml_fp16_to_fp32(((const ggml_fp16_t *) t.data)[i]);
    else throw std::runtime_error("vision: " + t.name + " has an unsupported type " + ggml_type_str(t.type));
    return out;
}

}  // namespace

VisionEncoder::~VisionEncoder() {
    for (auto & s : stages_) if (s.host) cudaFreeHost(s.host);
    if (pos_table_) cudaFree(pos_table_);
    if (plain_) cudaFree(plain_);
    for (int i = 0; i < 2; ++i) {
        if (copied_[i]) cudaEventDestroy(copied_[i]);
        if (used_[i]) cudaEventDestroy(used_[i]);
    }
    if (blas_) cublasDestroy(blas_);
    if (st_) cudaStreamDestroy(st_);
    if (copy_) cudaStreamDestroy(copy_);
}

// parts: (tensor, as fp16)
void VisionEncoder::add_stage(const std::vector<std::pair<const TensorRef *, bool>> & parts) {
    std::vector<std::pair<std::vector<float>, bool>> vals;
    std::string names;
    for (const auto & [t, f16] : parts) {
        vals.emplace_back(to_f32(*t), f16);
        names += (names.empty() ? "" : ", ") + t->name;
    }
    add_stage_vals(std::move(vals), names);
}

// parts: (values, as fp16); `what` names them in errors
void VisionEncoder::add_stage_vals(std::vector<std::pair<std::vector<float>, bool>> parts, const std::string & what) {
    Stage s;
    size_t off = 0;
    for (const auto & [v, f16] : parts) {
        off = (off + 255) / 256 * 256;
        s.off.push_back(off);
        off += v.size() * (f16 ? 2 : 4);
    }
    s.bytes = (off + 255) / 256 * 256;
    CUDA_CHECK(cudaHostAlloc((void **) &s.host, s.bytes, cudaHostAllocPortable));
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto & v = parts[i].first;
        if (parts[i].second) {
            half * d = (half *) (s.host + s.off[i]);
            for (size_t j = 0; j < v.size(); ++j) {
                if (!(fabsf(v[j]) < 65504.f)) throw std::runtime_error("vision: " + what + " does not fit fp16");
                d[j] = __float2half(v[j]);
            }
        } else {
            memcpy(s.host + s.off[i], v.data(), v.size() * 4);
        }
    }
    stage_max_ = std::max(stage_max_, s.bytes);
    stages_.push_back(std::move(s));
}

void VisionEncoder::load(const std::string & path, int device, VramBudget * budget, bool verbose) {
    DeviceScope ds(device);
    dev_ = device;
    budget_ = budget;
    const double t0 = now_ms();
    gguf_.open(path);
    gguf_.prefetch();
    // the projector's key: clip.projector_type (most converters), clip.vision.projector_type (newer mmproj files)
    const std::string proj = gguf_.get_str("clip.projector_type", gguf_.get_str("clip.vision.projector_type"));
    if (proj == "deepseek41v") {
        load_ds();
    } else if (proj == "inkling2v") {
        load_ink();
    } else if (proj == "nemochonk") {
        load_nemo();
    } else if (proj == "muse-glimmer-1.5" || proj == "muse-glimmer") {
        load_muse(proj == "muse-glimmer-1.5");
    } else {
    if (proj != "qwen3vl_merger")
        throw std::runtime_error("vision: projector '" + proj + "' is not supported (qwen3vl_merger, deepseek41v, inkling2v, nemochonk, muse-glimmer-1.5)");
    auto & c = cfg_;
    c.n_embd = (int) gguf_.get_u64("clip.vision.embedding_length");
    c.n_ff = (int) gguf_.get_u64("clip.vision.feed_forward_length");
    c.n_layer = (int) gguf_.get_u64("clip.vision.block_count");
    c.n_head = (int) gguf_.get_u64("clip.vision.attention.head_count");
    c.patch = (int) gguf_.get_u64("clip.vision.patch_size", 16);
    c.merge = (int) gguf_.get_u64("clip.vision.spatial_merge_size", 2);
    c.out_dim = (int) gguf_.get_u64("clip.vision.projection_dim");
    c.eps = (float) gguf_.get_f64("clip.vision.attention.layer_norm_epsilon", 1e-6);
    auto mean = gguf_.get_f32_arr("clip.vision.image_mean"), sd = gguf_.get_f32_arr("clip.vision.image_std");
    for (int i = 0; i < 3 && i < (int) mean.size() && i < (int) sd.size(); ++i) { c.mean[i] = mean[i]; c.std[i] = sd[i]; }
    for (int il = 0; il < c.n_layer; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        if (gguf_.find("v.deepstack." + std::to_string(il) + ".fc1.weight") || gguf_.find("v." + b + "deepstack_fc1.weight"))
            throw std::runtime_error("vision: deepstack layers are not supported");
    }
    const TensorRef & pos = gguf_.get("v.position_embd.weight");
    c.pos_side = (int) lrint(sqrt((double) pos.ne[1]));
    if (c.pos_side * c.pos_side != pos.ne[1] || pos.ne[0] != c.n_embd) throw std::runtime_error("vision: position table is not square");
    if (c.head_dim() % 4) throw std::runtime_error("vision: head dim not divisible by 4");

    // stage 0: the patch embedding (the two temporal taps summed: an image is its own second frame)
    {
        const TensorRef & w0 = gguf_.get("v.patch_embd.weight");
        add_stage({{&w0, true}, {&gguf_.get("v.patch_embd.bias"), false}});
        if (const TensorRef * w1 = gguf_.find("v.patch_embd.weight.1")) {
            std::vector<float> a = to_f32(w0), b = to_f32(*w1);
            half * d = (half *) (stages_[0].host + stages_[0].off[0]);
            for (size_t j = 0; j < a.size(); ++j) d[j] = __float2half(a[j] + b[j]);
        }
    }
    for (int il = 0; il < c.n_layer; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        auto T = [&](const char * n) { return &gguf_.get(b + n); };
        add_stage({{T("attn_qkv.weight"), true}, {T("attn_out.weight"), true}, {T("ffn_up.weight"), true},
                   {T("ffn_down.weight"), true}, {T("attn_qkv.bias"), false}, {T("attn_out.bias"), false},
                   {T("ffn_up.bias"), false}, {T("ffn_down.bias"), false}, {T("ln1.weight"), false},
                   {T("ln1.bias"), false}, {T("ln2.weight"), false}, {T("ln2.bias"), false}});
    }
    add_stage({{&gguf_.get("v.post_ln.weight"), false}, {&gguf_.get("v.post_ln.bias"), false},
               {&gguf_.get("mm.0.weight"), true}, {&gguf_.get("mm.0.bias"), false}, {&gguf_.get("mm.2.weight"), true},
               {&gguf_.get("mm.2.bias"), false}});
    if (gguf_.get("mm.0.weight").ne[0] != c.n_embd * c.merge * c.merge || gguf_.get("mm.2.weight").ne[1] != c.out_dim)
        throw std::runtime_error("vision: merger shapes do not match");

    std::vector<float> table = to_f32(pos);
    CUDA_CHECK(cudaMalloc(&pos_table_, table.size() * 4));
    CUDA_CHECK(cudaMemcpy(pos_table_, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
    }
    const auto & c = cfg_;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&copied_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&used_[i], cudaEventDisableTiming));
    }
    BLAS_CHECK(cublasCreate(&blas_));
    BLAS_CHECK(cublasSetStream(blas_, st_));
    BLAS_CHECK(cublasSetMathMode(blas_, CUBLAS_TENSOR_OP_MATH));
    if (budget_ && c.kind != Projector::DeepSeek41V) arena_.reserve((size_t) 8 << 30, budget_, "vision scratch");
    loaded_ = true;
    size_t host = 0;
    for (auto & s : stages_) host += s.bytes;
    if (verbose)
        fprintf(stderr, "bnk: vision encoder %s: %d layers x %d, %d heads, out %d; %.0f MiB page-locked, %.1f s\n",
                gguf_.get_str("general.name", path).c_str(), c.n_layer, c.n_embd, c.n_head, c.out_dim, host / 1048576.0,
                (now_ms() - t0) / 1000);
}

void * VisionEncoder::scratch(size_t bytes) {
    if (fixed_) {
        if (bytes > fixed_bytes_)
            throw std::runtime_error("vision: the image needs " + std::to_string(bytes >> 20) + " MiB of scratch, the workspace has " +
                                     std::to_string(fixed_bytes_ >> 20));
        return fixed_;
    }
    if (budget_ && cfg_.kind != Projector::DeepSeek41V) {
        arena_.ensure(bytes);
        return arena_.ptr();
    }
    if (bytes > plain_bytes_) {
        if (plain_) cudaFree(plain_);
        plain_ = nullptr;
        CUDA_CHECK(cudaMalloc(&plain_, bytes));
        plain_bytes_ = bytes;
    }
    return plain_;
}

void VisionEncoder::release_scratch() {
    if (budget_ && !fixed_ && cfg_.kind != Projector::DeepSeek41V) arena_.shrink_to(0);
    else if (!fixed_ && plain_) {
        DeviceScope ds(dev_);
        cudaFree(plain_);
        plain_ = nullptr;
        plain_bytes_ = 0;
    }
}

void VisionEncoder::fetch(int s, int buf) {
    CUDA_CHECK(cudaStreamWaitEvent(copy_, used_[buf], 0));
    CUDA_CHECK(cudaMemcpyAsync(wbuf_[buf], stages_[s].host, stages_[s].bytes, cudaMemcpyHostToDevice, copy_));
    CUDA_CHECK(cudaEventRecord(copied_[buf], copy_));
}

void VisionEncoder::encode(const uint8_t * rgb, int H, int W, float * out) {
    if (!loaded_) throw std::runtime_error("vision: no encoder loaded");
    if (cfg_.kind == Projector::DeepSeek41V) return encode_ds(rgb, H, W, out);
    if (cfg_.kind == Projector::Inkling2V) return encode_ink(rgb, H, W, out);
    if (cfg_.kind == Projector::Nemochonk) return encode_nemo(rgb, H, W, out);
    if (cfg_.kind == Projector::MuseGlimmer) return encode_muse(rgb, H, W, out);
    const auto & c = cfg_;
    if (H % c.unit() || W % c.unit() || H <= 0 || W <= 0) throw std::runtime_error("vision: image sides must be multiples of " + std::to_string(c.unit()));
    DeviceScope ds(dev_);
    const double t0 = now_ms();
    const int P = c.patch, gh = H / P, gw = W / P, N = gh * gw, mm = c.merge * c.merge, M = N / mm;
    const int E = c.n_embd, F = c.n_ff, D = c.head_dim(), Hn = c.n_head, K0 = 3 * P * P;
    // attention: query rows per pass, bounded so the scores (fp16, softmaxed in place) take ~128 MiB
    const int R = std::max(16, std::min(N, (int) (((size_t) 128 << 20) / ((size_t) Hn * N * 2))));

    size_t off = 0;
    auto carve = [&](size_t bytes) { off = (off + 255) / 256 * 256; const size_t o = off; off += bytes; return o; };
    const size_t o_w0 = carve(stage_max_), o_w1 = carve(stage_max_);
    const size_t o_x = carve((size_t) N * E * 4), o_h = carve((size_t) N * std::max({F, E, K0}) * 2);
    const size_t o_y = carve((size_t) N * std::max(3 * E, F) * 4);
    const size_t o_q = carve((size_t) N * E * 2), o_k = carve((size_t) N * E * 2), o_v = carve((size_t) N * E * 2);
    const size_t o_o = carve((size_t) N * E * 2);
    const size_t o_s = carve((size_t) Hn * R * N * 2);
    uint8_t * base = (uint8_t *) scratch(off);
    wbuf_[0] = base + o_w0;
    wbuf_[1] = base + o_w1;
    float * x = (float *) (base + o_x), * y = (float *) (base + o_y);
    half * h = (half *) (base + o_h), * q = (half *) (base + o_q), * k = (half *) (base + o_k), * v = (half *) (base + o_v);
    half * o = (half *) (base + o_o), * S = (half *) (base + o_s);

    // patches in the encoder's order, normalized, fp16
    std::vector<half> px((size_t) N * K0);
    for (int p = 0; p < N; ++p) {
        int r, cc;
        patch_rc(p, gw, c.merge, &r, &cc);
        half * d = px.data() + (size_t) p * K0;
        for (int ch = 0; ch < 3; ++ch)
            for (int ky = 0; ky < P; ++ky)
                for (int kx = 0; kx < P; ++kx) {
                    const uint8_t u = rgb[((size_t) (r * P + ky) * W + cc * P + kx) * 3 + ch];
                    d[(ch * P + ky) * P + kx] = __float2half((u / 255.f - c.mean[ch]) / c.std[ch]);
                }
    }
    CUDA_CHECK(cudaMemcpyAsync(h, px.data(), px.size() * 2, cudaMemcpyHostToDevice, st_));

    // Y[n][m] = X[n][k] . W[m][k]^T (fp16 in, fp32 out)
    auto gemm = [&](const half * Wm, int m, int kk, const half * X, int n, float * Y) {
        const float one = 1.f, zero = 0.f;
        BLAS_CHECK(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, m, n, kk, &one, Wm, CUDA_R_16F, kk, X, CUDA_R_16F, kk,
                                &zero, Y, CUDA_R_32F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    const int ns = (int) stages_.size();
    fetch(0, 0);
    for (int s = 0; s < ns; ++s) {
        const int b = s & 1;
        if (s + 1 < ns) fetch(s + 1, b ^ 1);
        CUDA_CHECK(cudaStreamWaitEvent(st_, copied_[b], 0));
        const uint8_t * w = wbuf_[b];
        const auto & so = stages_[s].off;
        auto H16 = [&](int i) { return (const half *) (w + so[i]); };
        auto F32 = [&](int i) { return (const float *) (w + so[i]); };
        if (s == 0) {
            gemm(H16(0), E, K0, h, N, y);
            pos_embed_k<<<N, 256, 0, st_>>>(y, F32(1), pos_table_, x, E, gh, gw, c.pos_side, c.merge);
        } else if (s <= c.n_layer) {
            // 0 qkv, 1 out, 2 up, 3 down, 4-7 their biases, 8/9 ln1, 10/11 ln2
            layernorm_k<<<N, 256, 0, st_>>>(x, F32(8), F32(9), h, E, c.eps);
            gemm(H16(0), 3 * E, E, h, N, y);
            qkv_rope_k<<<N, 256, 0, st_>>>(y, F32(4), q, k, v, E, Hn, gw, c.merge, 10000.f, 0);
            const float scale = 1.f / sqrtf((float) D), one = 1.f, zero = 0.f;
            for (int r0 = 0; r0 < N; r0 += R) {
                const int rn = std::min(R, N - r0);
                // per head: S^T (N x rn, column-major) = K_h . Q_h^T, then P = softmax over each query's column
                BLAS_CHECK(cublasGemmStridedBatchedEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, N, rn, D, &scale, k, CUDA_R_16F,
                                                      E, D, q + (size_t) r0 * E, CUDA_R_16F, E, D, &zero, S, CUDA_R_16F,
                                                      N, (long long) N * rn, Hn, CUBLAS_COMPUTE_32F,
                                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                softmax_k<<<Hn * rn, 256, 0, st_>>>(S, N);
                // O_h (D x rn, column-major in rows of E) = V_h . P_h
                BLAS_CHECK(cublasGemmStridedBatchedEx(blas_, CUBLAS_OP_N, CUBLAS_OP_N, D, rn, N, &one, v, CUDA_R_16F, E,
                                                      D, S, CUDA_R_16F, N, (long long) N * rn, &zero,
                                                      o + (size_t) r0 * E, CUDA_R_16F, E, D, Hn, CUBLAS_COMPUTE_32F,
                                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            gemm(H16(1), E, E, o, N, y);
            residual_k<<<nblk((int64_t) N * E, 256), 256, 0, st_>>>(x, y, F32(5), E, (int64_t) N * E);
            layernorm_k<<<N, 256, 0, st_>>>(x, F32(10), F32(11), h, E, c.eps);
            gemm(H16(2), F, E, h, N, y);
            gelu_k<true><<<nblk((int64_t) N * F, 256), 256, 0, st_>>>(y, F32(6), h, F, (int64_t) N * F);
            gemm(H16(3), E, F, h, N, y);
            residual_k<<<nblk((int64_t) N * E, 256), 256, 0, st_>>>(x, y, F32(7), E, (int64_t) N * E);
        } else {
            // 0/1 post norm, 2 mm0 weight, 3 its bias, 4 mm2 weight, 5 its bias; the norm is per patch, the
            // merger's rows are a block's mm patches side by side (they are adjacent in the encoder's order)
            const int EM = E * mm;
            layernorm_k<<<N, 256, 0, st_>>>(x, F32(0), F32(1), h, E, c.eps);
            gemm(H16(2), EM, EM, h, M, y);
            gelu_k<false><<<nblk((int64_t) M * EM, 256), 256, 0, st_>>>(y, F32(3), h, EM, (int64_t) M * EM);
            gemm(H16(4), c.out_dim, EM, h, M, y);
            add_bias_k<<<nblk((int64_t) M * c.out_dim, 256), 256, 0, st_>>>(y, F32(5), c.out_dim, (int64_t) M * c.out_dim);
        }
        CUDA_CHECK(cudaEventRecord(used_[b], st_));
        static const char * dump = getenv("BNK_VISION_DUMP");   // debugging: the residual after every stage
        if (dump && s < ns - 1) {
            std::vector<float> hx((size_t) N * E);
            CUDA_CHECK(cudaMemcpyAsync(hx.data(), x, hx.size() * 4, cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaStreamSynchronize(st_));
            FILE * f = fopen((std::string(dump) + "/x" + std::to_string(s) + ".bin").c_str(), "wb");
            if (f) { fwrite(hx.data(), 4, hx.size(), f); fclose(f); }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(out, y, (size_t) M * c.out_dim * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaStreamSynchronize(copy_));
    release_scratch();
    ms += now_ms() - t0;
    ++images;
    tokens += M;
}

// ------------------------------------------------------------------------------------------------ DeepSeek-V4.1
namespace {
// the aligner's matrices stream in column parts, so that no stage outweighs a ViT block (~26 MB): the largest
// stage sets both weight buffers of the fixed workspace
constexpr int kAlignParts1 = 4, kAlignParts2 = 2;
constexpr int kDsRowBlock = 2048;              // rows per GEMM pass of the QKV and MLP (their fp32 outputs)
constexpr size_t kDsScores = (size_t) 32 << 20;   // attention scores per pass
}  // namespace

void VisionEncoder::load_ds() {
    auto & c = cfg_;
    c.kind = Projector::DeepSeek41V;
    c.n_embd = (int) gguf_.get_u64("clip.vision.embedding_length");
    c.n_ff = (int) gguf_.get_u64("clip.vision.feed_forward_length");
    c.n_layer = (int) gguf_.get_u64("clip.vision.block_count");
    c.n_head = (int) gguf_.get_u64("clip.vision.attention.head_count");
    c.patch = (int) gguf_.get_u64("clip.vision.patch_size", 14);
    c.merge = (int) gguf_.get_u64("clip.vision.projector.scale_factor", 3);
    c.out_dim = (int) gguf_.get_u64("clip.vision.projection_dim");
    c.eps = (float) gguf_.get_f64("clip.vision.attention.layer_norm_epsilon", 1e-6);
    auto mean = gguf_.get_f32_arr("clip.vision.image_mean"), sd = gguf_.get_f32_arr("clip.vision.image_std");
    for (int i = 0; i < 3 && i < (int) mean.size() && i < (int) sd.size(); ++i) { c.mean[i] = mean[i]; c.std[i] = sd[i]; }
    if (c.head_dim() % 4) throw std::runtime_error("vision: head dim not divisible by 4");
    const int E = c.n_embd, F = c.n_ff, EM = E * c.merge * c.merge, O = c.out_dim;
    if (O % (kAlignParts1 * 64) || O % (kAlignParts2 * 64)) throw std::runtime_error("vision: the aligner's width does not split");
    add_stage({{&gguf_.get("v.patch_embd.weight"), true}, {&gguf_.get("v.patch_embd.bias"), false}});
    for (int il = 0; il < c.n_layer; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        auto T = [&](const char * n) { return &gguf_.get(b + n); };
        // gate and up back to back: one GEMM gives [gate | up] per row
        add_stage({{T("attn_qkv.weight"), true}, {T("attn_out.weight"), true}, {T("ffn_gate.weight"), true}, {T("ffn_up.weight"), true},
                   {T("ffn_down.weight"), true}, {T("attn_qkv.bias"), false}, {T("attn_out.bias"), false}, {T("ln1.weight"), false},
                   {T("ln2.weight"), false}});
        const auto & so = stages_.back().off;
        if (so[3] != so[2] + (size_t) F * E * 2) throw std::runtime_error("vision: gate and up are not adjacent");
    }
    const TensorRef & w1 = gguf_.get("mm.1.weight"), & w2 = gguf_.get("mm.2.weight");
    if (w1.ne[0] != EM || w1.ne[1] != O || w2.ne[0] != O || w2.ne[1] != O) throw std::runtime_error("vision: aligner shapes do not match");
    const std::vector<float> W1 = to_f32(w1), B1 = to_f32(gguf_.get("mm.1.bias")), W2 = to_f32(w2), B2 = to_f32(gguf_.get("mm.2.bias"));
    auto part = [&](const std::vector<float> & w, const std::vector<float> & bias, int k, int p0, int n) {
        std::vector<std::pair<std::vector<float>, bool>> v;
        v.emplace_back(std::vector<float>(w.begin() + (size_t) p0 * k, w.begin() + (size_t) (p0 + n) * k), true);
        v.emplace_back(std::vector<float>(bias.begin() + p0, bias.begin() + p0 + n), false);
        return v;
    };
    for (int j = 0; j < kAlignParts1; ++j) {
        auto v = part(W1, B1, EM, j * (O / kAlignParts1), O / kAlignParts1);
        if (j == 0) v.emplace_back(to_f32(gguf_.get("v.post_ln.weight")), false);
        add_stage_vals(std::move(v), "mm.1.weight");
    }
    for (int j = 0; j < kAlignParts2; ++j) add_stage_vals(part(W2, B2, O, j * (O / kAlignParts2), O / kAlignParts2), "mm.2.weight");
    markers_.clear();
    for (const char * n : {"v.token_embd.img_start", "v.token_embd.img_end", "v.image_newline"}) {
        const std::vector<float> m = to_f32(gguf_.get(n));
        if ((int) m.size() != O) throw std::runtime_error(std::string("vision: ") + n + " has the wrong width");
        markers_.insert(markers_.end(), m.begin(), m.end());
    }
}

// the scratch of an image of N patches and M merged cells; offs (12): w0 w1 x h y q k v o s u g
size_t VisionEncoder::ds_carve(int N, int M, size_t * offs) const {
    const auto & c = cfg_;
    const int E = c.n_embd, F = c.n_ff, K0 = 3 * c.patch * c.patch, mm = c.merge * c.merge, O = c.out_dim;
    const int RB = std::min(N, kDsRowBlock);
    const int R = std::max(16, std::min(N, (int) (kDsScores / ((size_t) c.n_head * N * 2))));
    size_t off = 0;
    auto carve = [&](size_t bytes) { off = (off + 255) / 256 * 256; const size_t o = off; off += bytes; return o; };
    offs[0] = carve(stage_max_);
    offs[1] = carve(stage_max_);
    offs[2] = carve((size_t) N * E * 4);                                                   // x: the residual
    offs[3] = carve((size_t) N * std::max(K0, E) * 2);                                     // h: patches, normed rows
    offs[4] = carve((size_t) std::max({(size_t) RB * std::max(3 * E, 2 * F), (size_t) N * E, (size_t) M * O}) * 4);   // y
    offs[5] = carve((size_t) std::max((size_t) N * E, (size_t) M * E * mm) * 2);           // q, then u (the unfolded cells)
    offs[6] = carve((size_t) N * E * 2);                                                   // k
    offs[7] = carve((size_t) N * E * 2);                                                   // v
    offs[8] = carve((size_t) std::max({(size_t) N * E, (size_t) RB * F, (size_t) M * O}) * 2);   // o, the MLP's middle, g
    offs[9] = carve((size_t) c.n_head * R * N * 2);                                        // s: scores
    offs[10] = offs[5];
    offs[11] = offs[8];
    return (off + 255) / 256 * 256;
}

size_t VisionEncoder::workspace_bytes(int max_cells) const {
    size_t offs[12];
    const int mm = cfg_.merge * cfg_.merge;
    return ds_carve(max_cells * mm, max_cells, offs);
}

void VisionEncoder::encode_ds(const uint8_t * rgb, int H, int W, float * out) {
    const auto & c = cfg_;
    if (H % c.patch || W % c.patch || H <= 0 || W <= 0) throw std::runtime_error("vision: image sides must be multiples of " + std::to_string(c.patch));
    DeviceScope ds(dev_);
    const double t0 = now_ms();
    const int P = c.patch, nvh = H / P, nvw = W / P, N = nvh * nvw, m = c.merge, mm = m * m;
    int gh, gw;
    c.grid(H, W, &gh, &gw);
    const int M = gh * gw, E = c.n_embd, F = c.n_ff, D = c.head_dim(), Hn = c.n_head, K0 = 3 * P * P, O = c.out_dim;
    const int RB = std::min(N, kDsRowBlock);
    const int R = std::max(16, std::min(N, (int) (kDsScores / ((size_t) Hn * N * 2))));
    size_t o_[12];
    uint8_t * base = (uint8_t *) scratch(ds_carve(N, M, o_));
    wbuf_[0] = base + o_[0];
    wbuf_[1] = base + o_[1];
    float * x = (float *) (base + o_[2]), * y = (float *) (base + o_[4]);
    half * h = (half *) (base + o_[3]), * q = (half *) (base + o_[5]), * k = (half *) (base + o_[6]), * v = (half *) (base + o_[7]);
    half * o = (half *) (base + o_[8]), * S = (half *) (base + o_[9]), * u = (half *) (base + o_[10]), * g = (half *) (base + o_[11]);

    // patches row-major over the grid, each (channel, ky, kx), normalized, fp16
    std::vector<half> px((size_t) N * K0);
    for (int p = 0; p < N; ++p) {
        const int r = p / nvw, cc = p % nvw;
        half * d = px.data() + (size_t) p * K0;
        for (int ch = 0; ch < 3; ++ch)
            for (int ky = 0; ky < P; ++ky)
                for (int kx = 0; kx < P; ++kx) {
                    const uint8_t b = rgb[((size_t) (r * P + ky) * W + cc * P + kx) * 3 + ch];
                    d[(ch * P + ky) * P + kx] = __float2half((b / 255.f - c.mean[ch]) / c.std[ch]);
                }
    }
    CUDA_CHECK(cudaMemcpyAsync(h, px.data(), px.size() * 2, cudaMemcpyHostToDevice, st_));

    // Y[n][ldc] = X[n][k] . W[m][k]^T (fp16 in, fp32 out)
    auto gemm = [&](const half * Wm, int mo, int kk, const half * X, int n, float * Y, int ldc) {
        const float one = 1.f, zero = 0.f;
        BLAS_CHECK(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, mo, n, kk, &one, Wm, CUDA_R_16F, kk, X, CUDA_R_16F, kk,
                                &zero, Y, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    const int ns = (int) stages_.size(), a1 = c.n_layer + 1, a2 = a1 + kAlignParts1;
    fetch(0, 0);
    for (int s = 0; s < ns; ++s) {
        const int b = s & 1;
        if (s + 1 < ns) fetch(s + 1, b ^ 1);
        CUDA_CHECK(cudaStreamWaitEvent(st_, copied_[b], 0));
        const uint8_t * w = wbuf_[b];
        const auto & so = stages_[s].off;
        auto H16 = [&](int i) { return (const half *) (w + so[i]); };
        auto F32 = [&](int i) { return (const float *) (w + so[i]); };
        if (s == 0) {
            gemm(H16(0), E, K0, h, N, x, E);
            add_bias_k<<<nblk((int64_t) N * E, 256), 256, 0, st_>>>(x, F32(1), E, (int64_t) N * E);
        } else if (s < a1) {
            // 0 qkv, 1 out, 2 gate (3 up right after), 4 down, 5 qkv bias, 6 out bias, 7 norm1, 8 norm2
            rmsnorm_k<<<N, 256, 0, st_>>>(x, F32(7), h, E, c.eps);
            for (int r0 = 0; r0 < N; r0 += RB) {
                const int rn = std::min(RB, N - r0);
                gemm(H16(0), 3 * E, E, h + (size_t) r0 * E, rn, y, 3 * E);
                qkv_rope_k<<<rn, 256, 0, st_>>>(y, F32(5), q, k, v, E, Hn, nvw, 1, 10000.f, r0);
            }
            const float scale = 1.f / sqrtf((float) D), one = 1.f, zero = 0.f;
            for (int r0 = 0; r0 < N; r0 += R) {
                const int rn = std::min(R, N - r0);
                BLAS_CHECK(cublasGemmStridedBatchedEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, N, rn, D, &scale, k, CUDA_R_16F,
                                                      E, D, q + (size_t) r0 * E, CUDA_R_16F, E, D, &zero, S, CUDA_R_16F,
                                                      N, (long long) N * rn, Hn, CUBLAS_COMPUTE_32F,
                                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                softmax_k<<<Hn * rn, 256, 0, st_>>>(S, N);
                BLAS_CHECK(cublasGemmStridedBatchedEx(blas_, CUBLAS_OP_N, CUBLAS_OP_N, D, rn, N, &one, v, CUDA_R_16F, E,
                                                      D, S, CUDA_R_16F, N, (long long) N * rn, &zero,
                                                      o + (size_t) r0 * E, CUDA_R_16F, E, D, Hn, CUBLAS_COMPUTE_32F,
                                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            gemm(H16(1), E, E, o, N, y, E);
            residual_k<<<nblk((int64_t) N * E, 256), 256, 0, st_>>>(x, y, F32(6), E, (int64_t) N * E);
            rmsnorm_k<<<N, 256, 0, st_>>>(x, F32(8), h, E, c.eps);
            for (int r0 = 0; r0 < N; r0 += RB) {
                const int rn = std::min(RB, N - r0);
                gemm(H16(2), 2 * F, E, h + (size_t) r0 * E, rn, y, 2 * F);
                silu_mul_k<<<nblk((int64_t) rn * F, 256), 256, 0, st_>>>(y, o, F, (int64_t) rn * F);
                gemm(H16(4), E, F, o, rn, y, E);
                residual_k<<<nblk((int64_t) rn * E, 256), 256, 0, st_>>>(x + (size_t) r0 * E, y, nullptr, E, (int64_t) rn * E);
            }
        } else if (s < a2) {
            // the aligner's first matrix, a column part at a time: 0 weight, 1 bias (2: the ViT's final norm, part 0)
            const int j = s - a1, nc = O / kAlignParts1;
            if (j == 0) {
                rmsnorm_k<<<N, 256, 0, st_>>>(x, F32(2), h, E, c.eps);
                unfold_k<<<M, 256, 0, st_>>>(h, u, E, nvh, nvw, gw, m);
            }
            gemm(H16(0), nc, E * mm, u, M, y + (size_t) j * nc, O);
            cols_bias_k<true><<<nblk((int64_t) M * nc, 256), 256, 0, st_>>>(y, F32(1), g, O, j * nc, nc, (int64_t) M * nc);
        } else {
            const int j = s - a2, nc = O / kAlignParts2;
            gemm(H16(0), nc, O, g, M, y + (size_t) j * nc, O);
            cols_bias_k<false><<<nblk((int64_t) M * nc, 256), 256, 0, st_>>>(y, F32(1), nullptr, O, j * nc, nc, (int64_t) M * nc);
        }
        CUDA_CHECK(cudaEventRecord(used_[b], st_));
        static const char * dump = getenv("BNK_VISION_DUMP");   // debugging: the residual after every ViT stage
        if (dump && s < a1) {
            std::vector<float> hx((size_t) N * E);
            CUDA_CHECK(cudaMemcpyAsync(hx.data(), x, hx.size() * 4, cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaStreamSynchronize(st_));
            FILE * f = fopen((std::string(dump) + "/x" + std::to_string(s) + ".bin").c_str(), "wb");
            if (f) { fwrite(hx.data(), 4, hx.size(), f); fclose(f); }
        }
    }
    // the span: start, each row's cells and a newline, end
    std::vector<float> cells((size_t) M * O);
    CUDA_CHECK(cudaMemcpyAsync(cells.data(), y, cells.size() * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaStreamSynchronize(copy_));
    const float * start = markers_.data(), * end = start + O, * nl = start + 2 * O;
    float * dst = out;
    auto put = [&](const float * src, size_t rows) { memcpy(dst, src, rows * O * 4); dst += rows * O; };
    put(start, 1);
    for (int r = 0; r < gh; ++r) {
        put(cells.data() + (size_t) r * gw * O, gw);
        put(nl, 1);
    }
    put(end, 1);
    release_scratch();
    ms += now_ms() - t0;
    ++images;
    tokens += c.cells(H, W);
}

}  // namespace bnk

// ------------------------------------------------------------------------------------------------ Inkling 2
namespace bnk {
namespace {

// x[0] = the CLS row; x[1 + p] = y[p] + the resized table's row p
__global__ void ink_embed_k(const float * y, const float * table, const float * cls, float * x, int E) {
    const int r = blockIdx.x;
    for (int i = threadIdx.x; i < E; i += blockDim.x)
        x[(int64_t) r * E + i] = r == 0 ? cls[i] : y[(int64_t) (r - 1) * E + i] + table[(int64_t) (r - 1) * E + i];
}

// LayerNorm of fp32 rows in place
__global__ void ink_layernorm_inplace_k(float * x, const float * w, const float * b, int E, float eps) {
    __shared__ float sh[32];
    float * xr = x + (int64_t) blockIdx.x * E;
    float s = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) s += xr[i];
    const float mean = block_red<false>(s, sh) / E;
    float v = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) { const float d = xr[i] - mean; v += d * d; }
    const float rstd = rsqrtf(block_red<false>(v, sh) / E + eps);
    for (int i = threadIdx.x; i < E; i += blockDim.x) xr[i] = (xr[i] - mean) * rstd * w[i] + b[i];
}

// qkv rows [n][3E] (fp32, bias not yet added) -> q, k, v fp16 [n][E]; q and k rotated (llama.cpp's build_rope_2d,
// normal pairs): dims [0, D/2) by the column position, [D/2, D) by the row position, theta_i = pos 10000^(-2i/(D/2));
// row 0 the CLS token (positions 0), patch p (r, c) of the gw-wide grid at (c + 1, r + 1)
__global__ void ink_qkv_rope_k(const float * qkv, const float * bias, half * q, half * k, half * v, int E, int H,
                               int gw, float base) {
    const int row = blockIdx.x;
    const int pw = row == 0 ? 0 : (row - 1) % gw + 1, ph = row == 0 ? 0 : (row - 1) / gw + 1;
    const int D = E / H, hd = D / 2, npair = hd / 2;
    const float * x = qkv + (int64_t) row * 3 * E;
    for (int j = threadIdx.x; j < H * 2 * npair; j += blockDim.x) {
        const int h = j / (2 * npair), sec = (j / npair) % 2, i = j % npair;   // section 0: the column, 1: the row
        const float theta = (float) (sec ? ph : pw) * powf(base, -2.f * i / hd);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const int a = h * D + sec * hd + 2 * i, b = a + 1;
        for (int part = 0; part < 2; ++part) {
            const float x0 = x[part * E + a] + bias[part * E + a], x1 = x[part * E + b] + bias[part * E + b];
            half * o = part ? k : q;
            o[(int64_t) row * E + a] = __float2half(x0 * cs - x1 * sn);
            o[(int64_t) row * E + b] = __float2half(x0 * sn + x1 * cs);
        }
    }
    for (int i = threadIdx.x; i < E; i += blockDim.x) v[(int64_t) row * E + i] = __float2half(x[2 * E + i] + bias[2 * E + i]);
}

// x += (y + b) * ls
__global__ void ink_residual_ls_k(float * x, const float * y, const float * b, const float * ls, int E, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += (y[i] + b[i % E]) * ls[i % E];
}

// the merged rows: token (j, i) of the gh2 x gw2 merged grid = patches (2j, 2i), (2j, 2i + 1), (2j + 1, 2i),
// (2j + 1, 2i + 1) side by side (llama.cpp's build_patch_merge_permute), without the CLS row, fp16
__global__ void ink_merge_k(const float * x, half * h, int E, int gw) {
    const int m = blockIdx.x, gw2 = gw / 2, j = m / gw2, i = m % gw2;
    for (int t = threadIdx.x; t < 4 * E; t += blockDim.x) {
        const int part = t / E, e = t % E;
        const int r = 2 * j + part / 2, c = 2 * i + part % 2;
        h[(int64_t) m * 4 * E + t] = __float2half(x[(int64_t) (1 + r * gw + c) * E + e]);
    }
}

__global__ void ink_gelu_k(const float * y, half * o, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = y[i];
    o[i] = __float2half(0.5f * x * (1.f + erff(x * 0.70710678f)));
}

}  // namespace

void VisionEncoder::load_ink() {
    auto & c = cfg_;
    c.kind = Projector::Inkling2V;
    c.n_embd = (int) gguf_.get_u64("clip.vision.embedding_length");
    c.n_ff = (int) gguf_.get_u64("clip.vision.feed_forward_length");
    c.n_layer = (int) gguf_.get_u64("clip.vision.block_count");
    c.n_head = (int) gguf_.get_u64("clip.vision.attention.head_count");
    c.patch = (int) gguf_.get_u64("clip.vision.patch_size", 20);
    c.merge = (int) gguf_.get_u64("clip.vision.spatial_merge_size", 2);
    c.out_dim = (int) gguf_.get_u64("clip.vision.projection_dim");
    c.eps = (float) gguf_.get_f64("clip.vision.attention.layer_norm_epsilon", 1e-5);
    auto mean = gguf_.get_f32_arr("clip.vision.image_mean"), sd = gguf_.get_f32_arr("clip.vision.image_std");
    for (int i = 0; i < 3 && i < (int) mean.size() && i < (int) sd.size(); ++i) { c.mean[i] = mean[i]; c.std[i] = sd[i]; }
    const TensorRef & pos = gguf_.get("v.position_embd.weight");
    c.pos_side = (int) lrint(sqrt((double) pos.ne[1]));
    if (c.pos_side * c.pos_side != pos.ne[1] || pos.ne[0] != c.n_embd || c.merge != 2 || c.head_dim() % 4)
        throw std::runtime_error("vision: unexpected inkling2v shapes");
    pos_host_ = to_f32(pos);
    {
        std::vector<float> a = to_f32(gguf_.get("v.class_embd")), b = to_f32(gguf_.get("v.class_position_embd.weight"));
        cls_.resize(c.n_embd);
        for (int i = 0; i < c.n_embd; ++i) cls_[i] = a[i] + b[i];
    }
    // stage 0: the patch embedding, the pre-norm
    add_stage({{&gguf_.get("v.patch_embd.weight"), true}, {&gguf_.get("v.pre_ln.weight"), false}, {&gguf_.get("v.pre_ln.bias"), false}});
    for (int il = 0; il < c.n_layer; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        auto V = [&](const char * n) { return to_f32(gguf_.get(b + n)); };
        auto cat = [&](const char * a, const char * k, const char * v) {
            std::vector<float> o = V(a), x = V(k), y = V(v);
            o.insert(o.end(), x.begin(), x.end());
            o.insert(o.end(), y.begin(), y.end());
            return o;
        };
        // 0 qkv, 1 out, 2 up, 3 down, 4-7 their biases, 8/9 ln1, 10/11 ln2, 12/13 the layer scales
        add_stage_vals({{cat("attn_q.weight", "attn_k.weight", "attn_v.weight"), true}, {V("attn_out.weight"), true},
                        {V("ffn_up.weight"), true}, {V("ffn_down.weight"), true},
                        {cat("attn_q.bias", "attn_k.bias", "attn_v.bias"), false}, {V("attn_out.bias"), false},
                        {V("ffn_up.bias"), false}, {V("ffn_down.bias"), false}, {V("ln1.weight"), false},
                        {V("ln1.bias"), false}, {V("ln2.weight"), false}, {V("ln2.bias"), false},
                        {V("ls1.weight"), false}, {V("ls2.weight"), false}}, b);
    }
    add_stage({{&gguf_.get("mm.1.weight"), true}, {&gguf_.get("mm.2.weight"), true}});
    if (gguf_.get("mm.1.weight").ne[0] != 4 * c.n_embd || gguf_.get("mm.2.weight").ne[1] != c.out_dim)
        throw std::runtime_error("vision: inkling2v projector shapes do not match");
}

void VisionEncoder::encode_ink(const uint8_t * rgb, int H, int W, float * out) {
    const auto & c = cfg_;
    DeviceScope ds(dev_);
    const double t0 = now_ms();
    // padded to whole merged cells with the reference's raw -1 (normalized: (-1 / 255 - mean) / std)
    const int U = c.unit(), Hp = (H + U - 1) / U * U, Wp = (W + U - 1) / U * U;
    const int P = c.patch, gh = Hp / P, gw = Wp / P, N = gh * gw, NP = N + 1, M = N / 4;
    const int E = c.n_embd, F = c.n_ff, D = c.head_dim(), Hn = c.n_head, K0 = 3 * P * P;
    const int R = std::max(16, std::min(NP, (int) (((size_t) 128 << 20) / ((size_t) Hn * NP * 2))));
    size_t off = 0;
    auto carve = [&](size_t bytes) { off = (off + 255) / 256 * 256; const size_t o = off; off += bytes; return o; };
    const size_t o_w0 = carve(stage_max_), o_w1 = carve(stage_max_);
    const size_t o_x = carve((size_t) NP * E * 4), o_h = carve((size_t) NP * std::max({F, 4 * E, K0}) * 2);
    const size_t o_y = carve((size_t) NP * std::max({3 * E, F, 4 * E}) * 4);
    const size_t o_q = carve((size_t) NP * E * 2), o_k = carve((size_t) NP * E * 2), o_v = carve((size_t) NP * E * 2);
    const size_t o_o = carve((size_t) NP * E * 2), o_s = carve((size_t) Hn * R * NP * 2);
    const size_t o_t = carve((size_t) N * E * 4), o_c = carve((size_t) E * 4);
    uint8_t * base = (uint8_t *) scratch(off);
    wbuf_[0] = base + o_w0;
    wbuf_[1] = base + o_w1;
    float * x = (float *) (base + o_x), * y = (float *) (base + o_y), * table = (float *) (base + o_t), * cls = (float *) (base + o_c);
    half * h = (half *) (base + o_h), * q = (half *) (base + o_q), * k = (half *) (base + o_k), * v = (half *) (base + o_v);
    half * o = (half *) (base + o_o), * S = (half *) (base + o_s);

    // patches row-major, normalized, fp16; the position table resized to gh x gw (ggml's bilinear, half-pixel centers)
    std::vector<half> px((size_t) N * K0);
    for (int p = 0; p < N; ++p) {
        const int r = p / gw, cc = p % gw;
        half * d = px.data() + (size_t) p * K0;
        for (int ch = 0; ch < 3; ++ch)
            for (int ky = 0; ky < P; ++ky)
                for (int kx = 0; kx < P; ++kx) {
                    const int yy = r * P + ky, xx = cc * P + kx;
                    const float u = yy < H && xx < W ? (float) rgb[((size_t) yy * W + xx) * 3 + ch] : -1.f;
                    d[(ch * P + ky) * P + kx] = __float2half((u / 255.f - c.mean[ch]) / c.std[ch]);
                }
    }
    std::vector<float> tab((size_t) N * E);
    {
        const int sd = c.pos_side;
        const float sx = (float) gw / sd, sy = (float) gh / sd;
        for (int r = 0; r < gh; ++r) {
            const float fy = (r + 0.5f) / sy - 0.5f;
            int y0 = (int) floorf(fy), y1 = y0 + 1;
            y0 = std::max(0, std::min(y0, sd - 1)); y1 = std::max(0, std::min(y1, sd - 1));
            const float dy = std::max(0.f, std::min(fy - y0, 1.f));
            for (int cc = 0; cc < gw; ++cc) {
                const float fx = (cc + 0.5f) / sx - 0.5f;
                int x0 = (int) floorf(fx), x1 = x0 + 1;
                x0 = std::max(0, std::min(x0, sd - 1)); x1 = std::max(0, std::min(x1, sd - 1));
                const float dx = std::max(0.f, std::min(fx - x0, 1.f));
                const float * a = &pos_host_[(size_t) (y0 * sd + x0) * E], * b = &pos_host_[(size_t) (y0 * sd + x1) * E];
                const float * c2 = &pos_host_[(size_t) (y1 * sd + x0) * E], * d2 = &pos_host_[(size_t) (y1 * sd + x1) * E];
                float * t = &tab[(size_t) (r * gw + cc) * E];
                for (int e = 0; e < E; ++e)
                    t[e] = a[e] * (1 - dx) * (1 - dy) + b[e] * dx * (1 - dy) + c2[e] * (1 - dx) * dy + d2[e] * dx * dy;
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(h, px.data(), px.size() * 2, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(table, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(cls, cls_.data(), (size_t) E * 4, cudaMemcpyHostToDevice, st_));

    auto gemm = [&](const half * Wm, int m, int kk, const half * X, int n, float * Y) {
        const float one = 1.f, zero = 0.f;
        BLAS_CHECK(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, m, n, kk, &one, Wm, CUDA_R_16F, kk, X, CUDA_R_16F, kk,
                                &zero, Y, CUDA_R_32F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    const int ns = (int) stages_.size();
    fetch(0, 0);
    for (int s = 0; s < ns; ++s) {
        const int b = s & 1;
        if (s + 1 < ns) fetch(s + 1, b ^ 1);
        CUDA_CHECK(cudaStreamWaitEvent(st_, copied_[b], 0));
        const uint8_t * w = wbuf_[b];
        const auto & so = stages_[s].off;
        auto H16 = [&](int i) { return (const half *) (w + so[i]); };
        auto F32 = [&](int i) { return (const float *) (w + so[i]); };
        if (s == 0) {
            gemm(H16(0), E, K0, h, N, y);
            ink_embed_k<<<NP, 256, 0, st_>>>(y, table, cls, x, E);
            ink_layernorm_inplace_k<<<NP, 256, 0, st_>>>(x, F32(1), F32(2), E, c.eps);
        } else if (s <= c.n_layer) {
            layernorm_k<<<NP, 256, 0, st_>>>(x, F32(8), F32(9), h, E, c.eps);
            gemm(H16(0), 3 * E, E, h, NP, y);
            ink_qkv_rope_k<<<NP, 256, 0, st_>>>(y, F32(4), q, k, v, E, Hn, gw, 10000.f);
            const float scale = 1.f / sqrtf((float) D), one = 1.f, zero = 0.f;
            for (int r0 = 0; r0 < NP; r0 += R) {
                const int rn = std::min(R, NP - r0);
                BLAS_CHECK(cublasGemmStridedBatchedEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, NP, rn, D, &scale, k, CUDA_R_16F,
                                                      E, D, q + (size_t) r0 * E, CUDA_R_16F, E, D, &zero, S, CUDA_R_16F,
                                                      NP, (long long) NP * rn, Hn, CUBLAS_COMPUTE_32F,
                                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                softmax_k<<<Hn * rn, 256, 0, st_>>>(S, NP);
                BLAS_CHECK(cublasGemmStridedBatchedEx(blas_, CUBLAS_OP_N, CUBLAS_OP_N, D, rn, NP, &one, v, CUDA_R_16F, E,
                                                      D, S, CUDA_R_16F, NP, (long long) NP * rn, &zero,
                                                      o + (size_t) r0 * E, CUDA_R_16F, E, D, Hn, CUBLAS_COMPUTE_32F,
                                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            gemm(H16(1), E, E, o, NP, y);
            ink_residual_ls_k<<<nblk((int64_t) NP * E, 256), 256, 0, st_>>>(x, y, F32(5), F32(12), E, (int64_t) NP * E);
            layernorm_k<<<NP, 256, 0, st_>>>(x, F32(10), F32(11), h, E, c.eps);
            gemm(H16(2), F, E, h, NP, y);
            gelu_k<false><<<nblk((int64_t) NP * F, 256), 256, 0, st_>>>(y, F32(6), h, F, (int64_t) NP * F);
            gemm(H16(3), E, F, h, NP, y);
            ink_residual_ls_k<<<nblk((int64_t) NP * E, 256), 256, 0, st_>>>(x, y, F32(7), F32(13), E, (int64_t) NP * E);
        } else {
            ink_merge_k<<<M, 256, 0, st_>>>(x, h, E, gw);
            gemm(H16(0), 4 * E, 4 * E, h, M, y);
            ink_gelu_k<<<nblk((int64_t) M * 4 * E, 256), 256, 0, st_>>>(y, h, (int64_t) M * 4 * E);
            gemm(H16(1), c.out_dim, 4 * E, h, M, y);
        }
        CUDA_CHECK(cudaEventRecord(used_[b], st_));
    }
    CUDA_CHECK(cudaMemcpyAsync(out, y, (size_t) M * c.out_dim * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaStreamSynchronize(copy_));
    release_scratch();
    ms += now_ms() - t0;
    ++images;
    tokens += M;
}

}  // namespace bnk

// ------------------------------------------------------------------------------------------------ Mistral 5 Nano
namespace bnk {
namespace {

// x = rms_norm(x) * w in place (fp32 rows of E)
__global__ void nemo_rms_inplace_k(float * x, const float * w, int E, float eps) {
    __shared__ float sh[32];
    float * xr = x + (int64_t) blockIdx.x * E;
    float s = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) s += xr[i] * xr[i];
    const float r = rsqrtf(block_red<false>(s, sh) / E + eps);
    for (int i = threadIdx.x; i < E; i += blockDim.x) xr[i] = w[i] * (xr[i] * r);
}

// GPU patch extraction & CLIP normalization directly from uploaded raw uint8 RGB: eliminates single-threaded CPU loop
// and halves H2D transfer size (H*W*3 bytes instead of FP16 patches).
__global__ void nemo_rgb_to_patches_k(const uint8_t * __restrict__ rgb, half * __restrict__ out,
                                      int H, int W, int P, int nvw, int N,
                                      float m0, float m1, float m2, float s0, float s1, float s2) {
    const int K0 = 3 * P * P;
    const int p = blockIdx.x;
    if (p >= N) return;
    const int r = p / nvw, cc = p % nvw;
    const float mean[3] = {m0, m1, m2}, inv_sd[3] = {1.f / s0, 1.f / s1, 1.f / s2};
    half * dst = out + (size_t) p * K0;
    for (int j = threadIdx.x; j < K0; j += blockDim.x) {
        const int ch = j / (P * P), rem = j % (P * P), ky = rem / P, kx = rem % P;
        const uint8_t b = rgb[((size_t) (r * P + ky) * W + cc * P + kx) * 3 + ch];
        dst[j] = __float2half_rn(sat_h_v((b * (1.f / 255.f) - mean[ch]) * inv_sd[ch]));
    }
}

// Precompute 2D RoPE (sin, cos) tables once per image: row_cs[nvh][D/4], col_cs[nvw][D/4]
__global__ void nemo_rope_table_k(float2 * __restrict__ row_cs, float2 * __restrict__ col_cs,
                                  int nvh, int nvw, int D, float theta) {
    const int quarter = D / 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_row = nvh * quarter;
    if (idx < n_row) {
        const int r = idx / quarter, i = idx % quarter;
        const float ang = (float) r * powf(theta, -4.f * i / (float) D);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        row_cs[idx] = make_float2(sn, cs);
    } else {
        const int cidx = idx - n_row;
        if (cidx < nvw * quarter) {
            const int c = cidx / quarter, i = cidx % quarter;
            const float ang = (float) c * powf(theta, -(4.f * i + 2.f) / (float) D);
            float sn, cs;
            sincosf(ang, &sn, &cs);
            col_cs[cidx] = make_float2(sn, cs);
        }
    }
}

// Fast 2D RoPE QKV split using precomputed (sin, cos) table (zero powf/sincosf in layer loop!)
__global__ void nemo_qkv_rope_lut_k(const float * __restrict__ qkv, const float2 * __restrict__ row_cs,
                                    const float2 * __restrict__ col_cs,
                                    half * __restrict__ q, half * __restrict__ k, half * __restrict__ v,
                                    int E, int H, int gw, int p0) {
    const int p = p0 + blockIdx.x, r = p / gw, c = p % gw;
    const int D = E / H, npair = D / 2, quarter = D / 4;
    const float * row = qkv + (int64_t) blockIdx.x * 3 * E;
    for (int j = threadIdx.x; j < H * npair; j += blockDim.x) {
        const int h = j / npair, i = j % npair;
        const float2 sc = i < quarter ? __ldg(row_cs + r * quarter + i) : __ldg(col_cs + c * quarter + (i - quarter));
        const float sn = sc.x, cs = sc.y;
        const int a = h * D + 2 * i;
        for (int part = 0; part < 2; ++part) {
            const float x0 = row[part * E + a], x1 = row[part * E + a + 1];
            half * o = part ? k : q;
            o[(int64_t) p * E + a] = __float2half_rn(sat_h_v(x0 * cs - x1 * sn));
            o[(int64_t) p * E + a + 1] = __float2half_rn(sat_h_v(x0 * sn + x1 * cs));
        }
    }
    for (int i = threadIdx.x; i < E; i += blockDim.x) v[(int64_t) p * E + i] = __float2half_rn(sat_h_v(row[2 * E + i]));
}

// Non-causal D = 128 FP16 Tensor-Core FlashAttention (mma884 + mma884_rr, FP32 softmax & accumulators):
// 8 warps = 256 threads/block (64 query rows/block x 1 head), 21.4 KB SMEM, zero materialized S matrix!
__global__ void __launch_bounds__(256, 2) nemo_flash_attn_d128_k(const half * __restrict__ Q, const half * __restrict__ K,
                                                                 const half * __restrict__ V, half * __restrict__ O,
                                                                 int N, int E, float scale) {
    constexpr int kD = 128, kKeys = 32, kLd = kD + 8;   // 136 halves (bank-conflict-free)
    __shared__ __align__(16) half ks[kKeys * kLd];      // 32 * 136 * 2 = 8704 B
    __shared__ __align__(16) half vs[kKeys * kLd];      // 32 * 136 * 2 = 8704 B
    __shared__ __align__(16) half ps[8][8 * kKeys];     // 8 * 256 * 2  = 4096 B (total 21.5 KB)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int h = blockIdx.y;
    const int r0 = blockIdx.x * 64 + warp * 8;
    const int my_row = min(r0 + j, N - 1);
    const int hoff = h * kD;
    const float sc2 = scale * 1.4426950408889634f;
    // Load unscaled FP16 Q fragment for row my_row, dims qp*32 .. qp*32+31 (scale applied in FP32 after QK^T!)
    uint32_t qa[16];
    {
        const uint4 * qp_in = (const uint4 *) (Q + (int64_t) my_row * E + hoff + qp * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) ((uint4 *) qa)[i] = __ldg(qp_in + i);
    }
    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.f, l1 = 0.f;
    float o[4][8];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[n][i] = 0.f;

    const int b_row = lane & 3, b_col4 = (lane >> 4) * 4;
    for (int k0 = 0; k0 < N; k0 += kKeys) {
        // Coalesced 16-byte loads of K and V (32 keys x 16 uint4s = 512 uint4s -> 2 uint4s/thread)
        for (int idx = tid; idx < kKeys * 16; idx += 256) {
            const int key = idx >> 4, c8 = (idx & 15) * 8;
            const int kk = min(k0 + key, N - 1);
            *(uint4 *) (ks + key * kLd + c8) = __ldg((const uint4 *) (K + (int64_t) kk * E + hoff + c8));
            *(uint4 *) (vs + key * kLd + c8) = __ldg((const uint4 *) (V + (int64_t) kk * E + hoff + c8));
        }
        __syncthreads();
        float s[4][8];
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) s[st][i] = 0.f;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const uint4 * kp = (const uint4 *) (ks + (st * 8 + j) * kLd + qp * 32);
            uint32_t kb[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) ((uint4 *) kb)[i] = kp[i];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                mma884(s[st], qa[2 * kk], qa[2 * kk + 1], kb[2 * kk], kb[2 * kk + 1]);
        }
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s[st][i] += __shfl_xor_sync(0xffffffffu, s[st][i], 4);
                s[st][i] += __shfl_xor_sync(0xffffffffu, s[st][i], 8);
                s[st][i] *= sc2;
            }
        if (k0 + kKeys > N) {
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key = k0 + st * 8 + (i & 4) + (lane & 2) + (i & 1);
                    if (key >= N) s[st][i] = -FLT_MAX;
                }
        }
        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i & 2) tm1 = fmaxf(tm1, s[st][i]); else tm0 = fmaxf(tm0, s[st][i]);
            }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        const float mn0 = fmaxf(m0, tm0), mn1 = fmaxf(m1, tm1);
        const float c0 = mn0 == -FLT_MAX ? 1.f : exp2f(m0 - mn0);
        const float c1 = mn1 == -FLT_MAX ? 1.f : exp2f(m1 - mn1);
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const bool r1 = (i & 2) != 0;
                const float mn = r1 ? mn1 : mn0;
                const float p = (s[st][i] == -FLT_MAX || mn == -FLT_MAX) ? 0.f : exp2f(s[st][i] - mn);
                s[st][i] = p;
                if (r1) sum1 += p; else sum0 += p;
            }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = l0 * c0 + sum0;
        l1 = l1 * c1 + sum1;
        m0 = mn0;
        m1 = mn1;
        if (!__all_sync(0xffffffffu, c0 == 1.f && c1 == 1.f)) {
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[n][i] *= (i & 2) ? c1 : c0;
        }
        if (qp == 0) {
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rr = (i & 2) ? crow1 : crow0;
                    const int key = st * 8 + (i & 4) + (lane & 2) + (i & 1);
                    ps[warp][rr * kKeys + key] = __float2half_rn(s[st][i]);
                }
        }
        __syncwarp();
        uint32_t pa[8][2];
#pragma unroll
        for (int sstep = 0; sstep < 8; ++sstep) {
            const uint2 v = *(const uint2 *) (ps[warp] + j * kKeys + sstep * 4);
            pa[sstep][0] = v.x;
            pa[sstep][1] = v.y;
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc0 = (qp + 4 * n) * 8 + b_col4;
#pragma unroll
            for (int sstep = 0; sstep < 8; ++sstep) {
                const uint2 b = *(const uint2 *) (vs + (sstep * 4 + b_row) * kLd + vc0);
                mma884_rr(o[n], pa[sstep][0], pa[sstep][1], b.x, b.y);
            }
        }
        __syncthreads();
    }
    const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f, inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) ? crow1 : crow0;
        const int row = r0 + rr;
        if (row >= N) continue;
        const float inv = (i & 2) ? inv1 : inv0;
        half * orow = O + (int64_t) row * E + hoff;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int d = (qp + 4 * n) * 8 + (i & 4) + (lane & 2) + (i & 1);
            orow[d] = __float2half_rn(sat_h_v(o[n][i] * inv));
        }
    }
}

// qkv rows [n][3E] of patches p0.. (row-major over a grid gw wide) -> q, k, v [N][E] fp16; q and k rotated on
// interleaved pairs (2i, 2i + 1): pairs i < D/4 by the patch's row at frequency theta^(-4i/D), the others by its
// column at theta^(-(4(i - D/4) + 2)/D) (pixtral.py precompute_freqs_cis_2d: freqs[::2] rows, freqs[1::2] columns)
__global__ void nemo_qkv_rope_k(const float * qkv, half * q, half * k, half * v, int E, int H, int gw, float theta, int p0) {
    const int p = p0 + blockIdx.x, r = p / gw, c = p % gw;
    const int D = E / H, npair = D / 2, quarter = D / 4;
    const float * row = qkv + (int64_t) blockIdx.x * 3 * E;
    for (int j = threadIdx.x; j < H * npair; j += blockDim.x) {
        const int h = j / npair, i = j % npair;
        const float ex = i < quarter ? -4.f * i / D : -(4.f * (i - quarter) + 2.f) / D;
        const float ang = (float) (i < quarter ? r : c) * powf(theta, ex);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const int a = h * D + 2 * i;
        for (int part = 0; part < 2; ++part) {
            const float x0 = row[part * E + a], x1 = row[part * E + a + 1];
            half * o = part ? k : q;
            o[(int64_t) p * E + a] = __float2half_rn(sat_h_v(x0 * cs - x1 * sn));
            o[(int64_t) p * E + a + 1] = __float2half_rn(sat_h_v(x0 * sn + x1 * cs));
        }
    }
    for (int i = threadIdx.x; i < E; i += blockDim.x) v[(int64_t) p * E + i] = __float2half_rn(sat_h_v(row[2 * E + i]));
}

__global__ void nemo_f2h_k(const float * y, half * o, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = __float2half_rn(sat_h_v(y[i]));
}

__global__ void nemo_gelu_tanh_k(const float * y, half * o, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = y[i];
    o[i] = __float2half_rn(sat_h_v(0.5f * x * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)))));
}

constexpr float kNemoTheta = 10000.f;

}  // namespace

void VisionEncoder::load_nemo() {
    auto & c = cfg_;
    c.kind = Projector::Nemochonk;
    c.n_embd = (int) gguf_.get_u64("clip.vision.hidden_size");
    c.n_ff = (int) gguf_.get_u64("clip.vision.intermediate_size");
    c.n_layer = (int) gguf_.get_u64("clip.vision.num_hidden_layers");
    c.n_head = (int) gguf_.get_u64("clip.vision.num_attention_heads");
    c.patch = (int) gguf_.get_u64("clip.vision.patch_size", 14);
    c.merge = (int) gguf_.get_u64("clip.vision.spatial_merge_size", 2);
    c.out_dim = (int) gguf_.get_u64("clip.vision.text_hidden_size");
    c.eps = (float) gguf_.get_f64("clip.vision.layer_norm_epsilon", 1e-5);
    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, sd[3] = {0.26862954f, 0.26130258f, 0.27577711f};   // CLIP's
    for (int i = 0; i < 3; ++i) { c.mean[i] = mean[i]; c.std[i] = sd[i]; }
    break_id = (int) gguf_.get_u64("clip.vision.image_break_token_id", 12);
    end_id = (int) gguf_.get_u64("clip.vision.image_end_token_id", 13);
    if (c.head_dim() % 4) throw std::runtime_error("vision: head dim not divisible by 4");
    const std::string V = "v.vision_encoder.";
    add_stage({{&gguf_.get(V + "patch_conv.weight"), true}, {&gguf_.get(V + "ln_pre.weight"), false}});
    for (int il = 0; il < c.n_layer; ++il) {
        const std::string b = V + "transformer.layers." + std::to_string(il) + ".";
        auto T = [&](const char * n) { return &gguf_.get(b + n); };
        // q, k, v back to back (one GEMM gives [q | k | v]); gate (w1) and up (w3) likewise
        add_stage({{T("attention.wq.weight"), true}, {T("attention.wk.weight"), true}, {T("attention.wv.weight"), true},
                   {T("attention.wo.weight"), true}, {T("feed_forward.w1.weight"), true}, {T("feed_forward.w3.weight"), true},
                   {T("feed_forward.w2.weight"), true}, {T("attention_norm.weight"), false}, {T("ffn_norm.weight"), false}});
        const auto & so = stages_.back().off;
        const size_t EE = (size_t) c.n_embd * c.n_embd * 2, FE = (size_t) c.n_ff * c.n_embd * 2;
        if (so[1] != so[0] + EE || so[2] != so[1] + EE || so[5] != so[4] + FE)
            throw std::runtime_error("vision: q / k / v or gate / up are not adjacent");
    }
    const TensorRef & mw = gguf_.get("v.patch_merger.merging_layer.weight"), & wi = gguf_.get("v.vision_language_adapter.w_in.weight"),
                    & wo = gguf_.get("v.vision_language_adapter.w_out.weight");
    if (mw.ne[0] != (int64_t) c.n_embd * c.merge * c.merge || mw.ne[1] != c.n_embd || wi.ne[0] != c.n_embd ||
        wi.ne[1] != c.out_dim || wo.ne[0] != c.out_dim || wo.ne[1] != c.out_dim)
        throw std::runtime_error("vision: merger / adapter shapes do not match");
    add_stage({{&gguf_.get("v.pre_mm_projector_norm.weight"), false}, {&mw, true}, {&wi, true}, {&wo, true}});
}

void VisionEncoder::encode_nemo(const uint8_t * rgb, int H, int W, float * out) {
    const auto & c = cfg_;
    const int u = c.unit();
    if (H % u || W % u || H <= 0 || W <= 0) throw std::runtime_error("vision: image sides must be multiples of " + std::to_string(u));
    if ((int) markers_.size() != 2 * c.out_dim) throw std::runtime_error("vision: the [IMG_BREAK] / [IMG_END] rows are not set");
    DeviceScope ds(dev_);
    const double t0 = now_ms();
    const int P = c.patch, nvh = H / P, nvw = W / P, N = nvh * nvw, m = c.merge, mm = m * m;
    int gh, gw;
    c.grid(H, W, &gh, &gw);
    const int M = gh * gw, E = c.n_embd, F = c.n_ff, D = c.head_dim(), Hn = c.n_head, K0 = 3 * P * P, O = c.out_dim;
    const int n_rb = (N + kDsRowBlock - 1) / kDsRowBlock;
    const int RB = (N + n_rb - 1) / n_rb;   // balanced split: avoids tiny tail passes (e.g. 4104 -> 3x1368 instead of 2048+2048+8)
    const int R = std::max(16, std::min(N, (int) (kDsScores / ((size_t) Hn * N * 2))));
    size_t o_[12];
    uint8_t * base = (uint8_t *) scratch(ds_carve(N, M, o_));
    wbuf_[0] = base + o_[0];
    wbuf_[1] = base + o_[1];
    float * x = (float *) (base + o_[2]), * y = (float *) (base + o_[4]);
    half * h = (half *) (base + o_[3]), * q = (half *) (base + o_[5]), * k = (half *) (base + o_[6]), * v = (half *) (base + o_[7]);
    half * o = (half *) (base + o_[8]), * S = (half *) (base + o_[9]), * uu = (half *) (base + o_[10]), * g = (half *) (base + o_[11]);

    // Start fetching stage 0 immediately so H2D weights overlap with raw uint8 RGB upload + GPU patch extraction!
    const int ns = (int) stages_.size();
    fetch(0, 0);

    // Precompute 2D RoPE (sin, cos) table once in S (only ~56 KB, unused during FlashAttention D==128!)
    const bool use_flash = (D == 128) && !(getenv("BNK_VISION_FLASH") && atoi(getenv("BNK_VISION_FLASH")) == 0);
    const int quarter = D / 4;
    const size_t rope_bytes = (size_t) (nvh + nvw) * quarter * sizeof(float2);
    float2 * row_cs = use_flash ? (float2 *) S : nullptr;
    float2 * col_cs = use_flash ? (row_cs + (size_t) nvh * quarter) : nullptr;
    if (use_flash) {
        const int tot_cs = (nvh + nvw) * quarter;
        nemo_rope_table_k<<<nblk(tot_cs, 256), 256, 0, st_>>>(row_cs, col_cs, nvh, nvw, D, kNemoTheta);
    }
    // Upload raw uint8 RGB into y (completely free until patch_conv finishes; 2x smaller than FP16 patches)
    const size_t rgb_bytes = (size_t) H * W * 3;
    uint8_t * d_rgb = (uint8_t *) y;
    CUDA_CHECK(cudaMemcpyAsync(d_rgb, rgb, rgb_bytes, cudaMemcpyHostToDevice, st_));
    nemo_rgb_to_patches_k<<<N, 256, 0, st_>>>(d_rgb, h, H, W, P, nvw, N,
                                              c.mean[0], c.mean[1], c.mean[2], c.std[0], c.std[1], c.std[2]);
    auto gemm = [&](const half * Wm, int mo, int kk, const half * X, int n, float * Y, int ldc, float beta = 0.f) {
        const float one = 1.f;
        BLAS_CHECK(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, mo, n, kk, &one, Wm, CUDA_R_16F, kk, X, CUDA_R_16F, kk,
                                &beta, Y, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    for (int s = 0; s < ns; ++s) {
        const int b = s & 1;
        if (s + 1 < ns) fetch(s + 1, b ^ 1);
        CUDA_CHECK(cudaStreamWaitEvent(st_, copied_[b], 0));
        const uint8_t * w = wbuf_[b];
        const auto & so = stages_[s].off;
        auto H16 = [&](int i) { return (const half *) (w + so[i]); };
        auto F32 = [&](int i) { return (const float *) (w + so[i]); };
        if (s == 0) {   // the patch embedding, then ln_pre (the residual starts normed)
            gemm(H16(0), E, K0, h, N, x, E);
            nemo_rms_inplace_k<<<N, 256, 0, st_>>>(x, F32(1), E, c.eps);
        } else if (s <= c.n_layer) {
            // 0 q (1 k, 2 v right after), 3 out, 4 gate (5 up right after), 6 down, 7 attention norm, 8 ffn norm
            rmsnorm_k<<<N, 256, 0, st_>>>(x, F32(7), h, E, c.eps);
            for (int r0 = 0; r0 < N; r0 += RB) {
                const int rn = std::min(RB, N - r0);
                gemm(H16(0), 3 * E, E, h + (size_t) r0 * E, rn, y, 3 * E);
                if (use_flash) nemo_qkv_rope_lut_k<<<rn, 256, 0, st_>>>(y, row_cs, col_cs, q, k, v, E, Hn, nvw, r0);
                else nemo_qkv_rope_k<<<rn, 256, 0, st_>>>(y, q, k, v, E, Hn, nvw, kNemoTheta, r0);
            }
            const float scale = 1.f / sqrtf((float) D), one = 1.f, zero = 0.f;
            if (use_flash) {
                (void) rope_bytes;
                nemo_flash_attn_d128_k<<<dim3((N + 63) / 64, Hn), 256, 0, st_>>>(q, k, v, o, N, E, scale);
            } else {
                for (int r0 = 0; r0 < N; r0 += R) {
                    const int rn = std::min(R, N - r0);
                    BLAS_CHECK(cublasGemmStridedBatchedEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, N, rn, D, &scale, k, CUDA_R_16F,
                                                          E, D, q + (size_t) r0 * E, CUDA_R_16F, E, D, &zero, S, CUDA_R_16F,
                                                          N, (long long) N * rn, Hn, CUBLAS_COMPUTE_32F,
                                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    softmax_k<<<Hn * rn, 256, 0, st_>>>(S, N);
                    BLAS_CHECK(cublasGemmStridedBatchedEx(blas_, CUBLAS_OP_N, CUBLAS_OP_N, D, rn, N, &one, v, CUDA_R_16F, E,
                                                          D, S, CUDA_R_16F, N, (long long) N * rn, &zero,
                                                          o + (size_t) r0 * E, CUDA_R_16F, E, D, Hn, CUBLAS_COMPUTE_32F,
                                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                }
            }
            // Fused residual add directly into x via cublasGemmEx beta=1.f (eliminates residual_k & y roundtrip!)
            gemm(H16(3), E, E, o, N, x, E, 1.f);
            rmsnorm_k<<<N, 256, 0, st_>>>(x, F32(8), h, E, c.eps);
            for (int r0 = 0; r0 < N; r0 += RB) {
                const int rn = std::min(RB, N - r0);
                gemm(H16(4), 2 * F, E, h + (size_t) r0 * E, rn, y, 2 * F);
                silu_mul_k<<<nblk((int64_t) rn * F, 256), 256, 0, st_>>>(y, o, F, (int64_t) rn * F);
                gemm(H16(6), E, F, o, rn, x + (size_t) r0 * E, E, 1.f);
            }
        } else {
            // 0 the pre-projector norm, 1 the merging layer [E][E mm], 2 w_in [O][E], 3 w_out [O][O]
            rmsnorm_k<<<N, 256, 0, st_>>>(x, F32(0), h, E, c.eps);
            unfold_k<<<M, 256, 0, st_>>>(h, uu, E, nvh, nvw, gw, m);
            gemm(H16(1), E, E * mm, uu, M, y, E);
            nemo_f2h_k<<<nblk((int64_t) M * E, 256), 256, 0, st_>>>(y, h, (int64_t) M * E);
            gemm(H16(2), O, E, h, M, y, O);
            nemo_gelu_tanh_k<<<nblk((int64_t) M * O, 256), 256, 0, st_>>>(y, g, (int64_t) M * O);
            gemm(H16(3), O, O, g, M, y, O);
        }
        CUDA_CHECK(cudaEventRecord(used_[b], st_));
    }
    std::vector<float> cells((size_t) M * O);
    CUDA_CHECK(cudaMemcpyAsync(cells.data(), y, cells.size() * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaStreamSynchronize(copy_));
    // the span: each row's cells, then [IMG_BREAK] ([IMG_END] after the last row)
    const float * brk = markers_.data(), * end = brk + O;
    float * dst = out;
    for (int r = 0; r < gh; ++r) {
        memcpy(dst, cells.data() + (size_t) r * gw * O, (size_t) gw * O * 4);
        dst += (size_t) gw * O;
        memcpy(dst, r + 1 < gh ? brk : end, (size_t) O * 4);
        dst += O;
    }
    release_scratch();
    ms += now_ms() - t0;
    ++images;
    tokens += c.cells(H, W);
}

}  // namespace bnk

// ------------------------------------------------------------------------------------------------ Meta Muse-Glimmer
namespace bnk {
namespace {

// Extract raw uint8 RGB directly into sparse-window-permuted patch order sp_perm[N], normalized to FP16.
__global__ void muse_rgb_to_patches_perm_k(const uint8_t * __restrict__ rgb, const int32_t * __restrict__ sp_perm,
                                           half * __restrict__ out, int H, int W, int P, int gw, int N,
                                           float m0, float m1, float m2, float s0, float s1, float s2) {
    const int p = blockIdx.x;
    if (p >= N) return;
    const int orig = sp_perm[p];
    const int gy = orig / gw, gx = orig % gw;
    const int K0 = 3 * P * P;
    const float mean[3] = {m0, m1, m2}, inv_sd[3] = {1.f / s0, 1.f / s1, 1.f / s2};
    half * dst = out + (size_t) p * K0;
    for (int j = threadIdx.x; j < K0; j += blockDim.x) {
        const int ch = j / (P * P), rem = j % (P * P), ky = rem / P, kx = rem % P;
        const uint8_t u = rgb[((size_t) (gy * P + ky) * W + gx * P + kx) * 3 + ch];
        dst[j] = __float2half_rn(sat_h_v((u * (1.f / 255.f) - mean[ch]) * inv_sd[ch]));
    }
}

// Add bilinearly resized learned position embeddings (ggml half-pixel centers) in sp_perm order, then apply v.pre_ln.
__global__ void muse_pos_embed_preln_k(const float * __restrict__ y, const int32_t * __restrict__ sp_perm,
                                       const float * __restrict__ pos_table, const float * __restrict__ ln_w,
                                       const float * __restrict__ ln_b, float * __restrict__ x,
                                       int E, int gh, int gw, int sd, bool swap_wh, float eps) {
    __shared__ float sh[32];
    const int p = blockIdx.x;
    const int orig = sp_perm[p];
    const int pos_w = swap_wh ? gh : gw;
    const int pos_h = swap_wh ? gw : gh;
    const int px = orig % pos_w;
    const int py = orig / pos_w;
    const float sx = (float) pos_w / (float) sd, sy = (float) pos_h / (float) sd;
    const float fy = ((float) py + 0.5f) / sy - 0.5f;
    const float fx = ((float) px + 0.5f) / sx - 0.5f;
    int y0 = (int) floorf(fy), y1 = y0 + 1;
    int x0 = (int) floorf(fx), x1 = x0 + 1;
    y0 = max(0, min(y0, sd - 1)); y1 = max(0, min(y1, sd - 1));
    x0 = max(0, min(x0, sd - 1)); x1 = max(0, min(x1, sd - 1));
    const float dy = fminf(fmaxf(fy - (float) y0, 0.f), 1.f);
    const float dx = fminf(fmaxf(fx - (float) x0, 0.f), 1.f);
    const float w00 = (1.f - dx) * (1.f - dy), w01 = dx * (1.f - dy), w10 = (1.f - dx) * dy, w11 = dx * dy;
    const float * t00 = pos_table + (size_t) (y0 * sd + x0) * E;
    const float * t01 = pos_table + (size_t) (y0 * sd + x1) * E;
    const float * t10 = pos_table + (size_t) (y1 * sd + x0) * E;
    const float * t11 = pos_table + (size_t) (y1 * sd + x1) * E;
    const float * yr = y + (size_t) p * E;
    float * xr = x + (size_t) p * E;

    float sum = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = yr[i] + w00 * t00[i] + w01 * t01[i] + w10 * t10[i] + w11 * t11[i];
        xr[i] = v;
        sum += v;
    }
    const float mean = block_red<false>(sum, sh) / (float) E;
    float var = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float d = xr[i] - mean;
        var += d * d;
    }
    const float rstd = rsqrtf(block_red<false>(var, sh) / (float) E + eps);
    for (int i = threadIdx.x; i < E; i += blockDim.x)
        xr[i] = (xr[i] - mean) * rstd * ln_w[i] + ln_b[i];
}

// Precompute 1-indexed 2D RoPE (sin, cos) table: cs_tab[pos * (D/4) + i] for pos in [0..max_pos], i in [0..D/4).
// Both width (first half) and height (second half) share theta^(-2i / (D/2)) (interleave_freq = false).
__global__ void muse_rope_table_k(float2 * __restrict__ cs_tab, int max_pos, int D, float theta) {
    const int quarter = D / 4;
    const int half_d = D / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (max_pos + 1) * quarter) return;
    const int pos = idx / quarter, i = idx % quarter;
    const float ang = (float) pos * powf(theta, -2.f * (float) i / (float) half_d);
    float sn, cs;
    sincosf(ang, &sn, &cs);
    cs_tab[idx] = make_float2(sn, cs);
}

// QKV split + bias + 1-indexed 2D RoPE (NORM adjacent pairs (2i, 2i+1): width on dims [0, D/2), height on [D/2, D)).
__global__ void muse_qkv_rope_k(const float * __restrict__ qkv, const float * __restrict__ bias,
                                const int32_t * __restrict__ sp_perm, const float2 * __restrict__ cs_tab,
                                half * __restrict__ q, half * __restrict__ k, half * __restrict__ v,
                                int E, int H, int gw, int p0) {
    const int p = p0 + blockIdx.x;
    const int orig = __ldg(sp_perm + p);
    const int pw = (orig % gw) + 1;
    const int ph = (orig / gw) + 1;
    const int D = E / H, npair = D / 2, quarter = D / 4;
    const float * row = qkv + (size_t) blockIdx.x * 3 * E;
    for (int j = threadIdx.x; j < H * npair; j += blockDim.x) {
        const int h = j / npair, i = j % npair;
        const float2 sc = i < quarter ? __ldg(cs_tab + pw * quarter + i)
                                      : __ldg(cs_tab + ph * quarter + (i - quarter));
        const float sn = sc.x, cs = sc.y;
        const int a = h * D + 2 * i;
        for (int part = 0; part < 2; ++part) {
            const float x0 = row[part * E + a] + bias[part * E + a];
            const float x1 = row[part * E + a + 1] + bias[part * E + a + 1];
            half * o = part ? k : q;
            o[(size_t) p * E + a] = __float2half_rn(sat_h_v(x0 * cs - x1 * sn));
            o[(size_t) p * E + a + 1] = __float2half_rn(sat_h_v(x0 * sn + x1 * cs));
        }
    }
    for (int i = threadIdx.x; i < E; i += blockDim.x)
        v[(size_t) p * E + i] = __float2half_rn(sat_h_v(row[2 * E + i] + bias[2 * E + i]));
}

// Non-causal D = 96 Volta Tensor-Core FlashAttention (mma884 + mma884_rr, FP32 softmax & accumulators):
// 8 warps = 256 threads/block (64 query rows/block x 1 head), 17.4 KiB SMEM (up to 4 CTAs/SM).
// Supports both global attention (tiles == nullptr -> [0, N)) and multi-window sparse attention
// (tiles[blockIdx.x] = {r0, k_beg, k_end}) in a single kernel launch with zero S buffer.
__global__ void __launch_bounds__(256, 3) muse_flash_attn_d96_k(
    const half * __restrict__ Q, const half * __restrict__ K, const half * __restrict__ V, half * __restrict__ O,
    const int3 * __restrict__ tiles, int N, int E, float scale) {
    constexpr int kD = 96, kKeys = 32, kLd = kD + 8;     // 104 halves (16B aligned, bank-conflict-free)
    __shared__ __align__(16) half ks[kKeys * kLd];       // 32 * 104 * 2 = 6,656 B
    __shared__ __align__(16) half vs[kKeys * kLd];       // 32 * 104 * 2 = 6,656 B
    __shared__ __align__(16) half ps[8][8 * kKeys];      // 8 * 256 * 2  = 4,096 B (total 17,408 B)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int h = blockIdx.y;
    const int3 tl = tiles ? tiles[blockIdx.x] : make_int3(blockIdx.x * 64, 0, N);
    const int r0 = tl.x + warp * 8;
    const int k_beg = tl.y, k_end = tl.z;
    const int my_row = min(r0 + j, k_end - 1);
    const int hoff = h * kD;
    const float sc2 = scale * 1.4426950408889634f;

    // 96 / 4 = 24 halves per qp = 3 uint4 loads (6 mma884 steps)
    uint32_t qa[12];
    {
        const uint4 * qp_in = (const uint4 *) (Q + (size_t) my_row * E + hoff + qp * 24);
#pragma unroll
        for (int i = 0; i < 3; ++i) ((uint4 *) qa)[i] = __ldg(qp_in + i);
    }
    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.f, l1 = 0.f;
    float o[3][8];
#pragma unroll
    for (int n = 0; n < 3; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[n][i] = 0.f;

    const int b_row = lane & 3, b_col4 = (lane >> 4) * 4;
    for (int k0 = k_beg; k0 < k_end; k0 += kKeys) {
        // 32 keys x 12 uint4s (96 halves) = 384 uint4 loads across 256 threads
        for (int idx = tid; idx < kKeys * 12; idx += 256) {
            const int key = idx / 12, c8 = (idx % 12) * 8;
            const int kk = min(k0 + key, k_end - 1);
            *(uint4 *) (ks + key * kLd + c8) = __ldg((const uint4 *) (K + (size_t) kk * E + hoff + c8));
            *(uint4 *) (vs + key * kLd + c8) = __ldg((const uint4 *) (V + (size_t) kk * E + hoff + c8));
        }
        __syncthreads();
        float s[4][8];
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) s[st][i] = 0.f;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const uint4 * kp = (const uint4 *) (ks + (st * 8 + j) * kLd + qp * 24);
            uint32_t kb[12];
#pragma unroll
            for (int i = 0; i < 3; ++i) ((uint4 *) kb)[i] = kp[i];
#pragma unroll
            for (int kk = 0; kk < 6; ++kk)
                mma884(s[st], qa[2 * kk], qa[2 * kk + 1], kb[2 * kk], kb[2 * kk + 1]);
        }
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s[st][i] += __shfl_xor_sync(0xffffffffu, s[st][i], 4);
                s[st][i] += __shfl_xor_sync(0xffffffffu, s[st][i], 8);
                s[st][i] *= sc2;
            }
        if (k0 + kKeys > k_end) {
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key = k0 + st * 8 + (i & 4) + (lane & 2) + (i & 1);
                    if (key >= k_end) s[st][i] = -FLT_MAX;
                }
        }
        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i & 2) tm1 = fmaxf(tm1, s[st][i]); else tm0 = fmaxf(tm0, s[st][i]);
            }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        const float mn0 = fmaxf(m0, tm0), mn1 = fmaxf(m1, tm1);
        const float c0 = mn0 == -FLT_MAX ? 1.f : exp2f(m0 - mn0);
        const float c1 = mn1 == -FLT_MAX ? 1.f : exp2f(m1 - mn1);
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const bool r1 = (i & 2) != 0;
                const float mn = r1 ? mn1 : mn0;
                const float p = (s[st][i] == -FLT_MAX || mn == -FLT_MAX) ? 0.f : exp2f(s[st][i] - mn);
                s[st][i] = p;
                if (r1) sum1 += p; else sum0 += p;
            }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = l0 * c0 + sum0;
        l1 = l1 * c1 + sum1;
        m0 = mn0;
        m1 = mn1;
        if (!__all_sync(0xffffffffu, c0 == 1.f && c1 == 1.f)) {
#pragma unroll
            for (int n = 0; n < 3; ++n)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[n][i] *= (i & 2) ? c1 : c0;
        }
        if (qp == 0) {
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rr = (i & 2) ? crow1 : crow0;
                    const int key = st * 8 + (i & 4) + (lane & 2) + (i & 1);
                    ps[warp][rr * kKeys + key] = __float2half_rn(s[st][i]);
                }
        }
        __syncwarp();
        uint32_t pa[8][2];
#pragma unroll
        for (int sstep = 0; sstep < 8; ++sstep) {
            const uint2 pv = *(const uint2 *) (ps[warp] + j * kKeys + sstep * 4);
            pa[sstep][0] = pv.x;
            pa[sstep][1] = pv.y;
        }
#pragma unroll
        for (int n = 0; n < 3; ++n) {
            const int vc0 = (qp + 4 * n) * 8 + b_col4;
#pragma unroll
            for (int sstep = 0; sstep < 8; ++sstep) {
                const uint2 bv = *(const uint2 *) (vs + (sstep * 4 + b_row) * kLd + vc0);
                mma884_rr(o[n], pa[sstep][0], pa[sstep][1], bv.x, bv.y);
            }
        }
        __syncthreads();
    }
    const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f, inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) ? crow1 : crow0;
        const int row = r0 + rr;
        if (row >= k_end) continue;
        const float inv = (i & 2) ? inv1 : inv0;
        half * orow = O + (size_t) row * E + hoff;
#pragma unroll
        for (int n = 0; n < 3; ++n) {
            const int d = (qp + 4 * n) * 8 + (i & 4) + (lane & 2) + (i & 1);
            orow[d] = __float2half_rn(sat_h_v(o[n][i] * inv));
        }
    }
}

// Fused inv_perm + 2x2 channel-outer pixel shuffle:
// out[o][c * 4 + s] = h[inv_perm[(2*oy + s/2)*gw + (2*ox + s%2)]][c]
__global__ void muse_pixel_shuffle_k(const half * __restrict__ h, const int32_t * __restrict__ inv_perm,
                                     half * __restrict__ out, int E, int gw, int m0) {
    const int o = m0 + blockIdx.x;
    const int mw = gw / 2;
    const int oy = o / mw, ox = o % mw;
    const int p0 = inv_perm[(oy * 2 + 0) * gw + (ox * 2 + 0)];
    const int p1 = inv_perm[(oy * 2 + 0) * gw + (ox * 2 + 1)];
    const int p2 = inv_perm[(oy * 2 + 1) * gw + (ox * 2 + 0)];
    const int p3 = inv_perm[(oy * 2 + 1) * gw + (ox * 2 + 1)];
    const half * r0 = h + (size_t) p0 * E;
    const half * r1 = h + (size_t) p1 * E;
    const half * r2 = h + (size_t) p2 * E;
    const half * r3 = h + (size_t) p3 * E;
    half * dst = out + (size_t) blockIdx.x * (4 * E);
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        half2 h01 = make_half2(r0[c], r1[c]);
        half2 h23 = make_half2(r2[c], r3[c]);
        uint2 pack;
        memcpy(&pack.x, &h01, 4);
        memcpy(&pack.y, &h23, 4);
        ((uint2 *) dst)[c] = pack;
    }
}

}  // namespace

void VisionEncoder::load_muse(bool is_1_5) {
    auto & c = cfg_;
    c.kind = Projector::MuseGlimmer;
    muse_swap_pos_wh_ = !is_1_5;
    c.n_embd = (int) gguf_.get_u64("clip.vision.embedding_length");
    c.n_ff = (int) gguf_.get_u64("clip.vision.feed_forward_length");
    c.n_layer = (int) gguf_.get_u64("clip.vision.block_count");
    c.n_head = (int) gguf_.get_u64("clip.vision.attention.head_count");
    c.patch = (int) gguf_.get_u64("clip.vision.patch_size", 14);
    c.merge = (int) gguf_.get_u64("clip.vision.spatial_merge_size", 2);
    c.out_dim = (int) gguf_.get_u64("clip.vision.projection_dim");
    c.eps = (float) gguf_.get_f64("clip.vision.attention.layer_norm_epsilon", 1e-5);
    auto mean = gguf_.get_f32_arr("clip.vision.image_mean"), sd = gguf_.get_f32_arr("clip.vision.image_std");
    for (int i = 0; i < 3 && i < (int) mean.size() && i < (int) sd.size(); ++i) { c.mean[i] = mean[i]; c.std[i] = sd[i]; }
    const TensorRef & pos = gguf_.get("v.position_embd.weight");
    c.pos_side = (int) lrint(sqrt((double) pos.ne[1]));
    if (c.pos_side * c.pos_side != pos.ne[1] || pos.ne[0] != c.n_embd || c.merge != 2 || c.head_dim() % 4)
        throw std::runtime_error("vision: unexpected muse-glimmer shapes");
    {
        std::vector<float> table = to_f32(pos);
        CUDA_CHECK(cudaMalloc(&pos_table_, table.size() * 4));
        CUDA_CHECK(cudaMemcpy(pos_table_, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
    }

    // Stage 0: patch embedding (sum temporal taps w0 + w1 for still images) + pre_ln
    {
        std::vector<float> pw = to_f32(gguf_.get("v.patch_embd.weight"));
        if (const TensorRef * w1 = gguf_.find("v.patch_embd.weight.1")) {
            std::vector<float> pw1 = to_f32(*w1);
            if (pw1.size() != pw.size()) throw std::runtime_error("vision: patch_embd.weight.1 size mismatch");
            for (size_t i = 0; i < pw.size(); ++i) pw[i] += pw1[i];
        }
        add_stage_vals({{std::move(pw), true}, {to_f32(gguf_.get("v.pre_ln.weight")), false},
                        {to_f32(gguf_.get("v.pre_ln.bias")), false}}, "v.patch_embd+pre_ln");
    }

    // Stages 1..n_layer: 50 ViT blocks (0 qkv, 1 out, 2 up, 3 down, 4-7 biases, 8/9 ln1, 10/11 ln2)
    // Convert BF16/F16/F32 directly into pinned host buffers in parallel across CPU threads (avoids 16s single-thread load)
    auto copy_tensor = [](const TensorRef & t, uint8_t * dst, bool f16) {
        const size_t n = (size_t) t.ne[0] * (size_t) t.nrows();
        if (!f16) {
            if (t.type == GGML_TYPE_F32) memcpy(dst, t.data, n * 4);
            else if (t.type == GGML_TYPE_BF16) {
                float * out = (float *) dst;
                const uint16_t * src = (const uint16_t *) t.data;
                for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
            } else if (t.type == GGML_TYPE_F16) {
                float * out = (float *) dst;
                const ggml_fp16_t * src = (const ggml_fp16_t *) t.data;
                for (size_t i = 0; i < n; ++i) out[i] = ggml_fp16_to_fp32(src[i]);
            } else throw std::runtime_error("vision: unsupported type for " + t.name);
        } else {
            half * out = (half *) dst;
            if (t.type == GGML_TYPE_F16) memcpy(out, t.data, n * 2);
            else if (t.type == GGML_TYPE_BF16) {
                const uint16_t * src = (const uint16_t *) t.data;
                for (size_t i = 0; i < n; ++i) out[i] = __float2half(bf16_to_f32(src[i]));
            } else if (t.type == GGML_TYPE_F32) {
                const float * src = (const float *) t.data;
                for (size_t i = 0; i < n; ++i) out[i] = __float2half(src[i]);
            } else throw std::runtime_error("vision: unsupported type for " + t.name);
        }
    };
    const size_t base_stage = stages_.size();
    stages_.resize(base_stage + c.n_layer + 2);

    // Pre-allocate pinned buffers on main thread (cudaHostAlloc serialized by driver anyway), then fill in parallel
    struct LayerJob {
        int sidx;
        std::vector<std::pair<std::vector<const TensorRef *>, bool>> parts;
    };
    std::vector<LayerJob> jobs;
    jobs.reserve(c.n_layer + 2);
    for (int il = 0; il < c.n_layer; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        auto T = [&](const char * n) { return &gguf_.get(b + n); };
        jobs.push_back({(int) (base_stage + il), {
            {{T("attn_q.weight"), T("attn_k.weight"), T("attn_v.weight")}, true},
            {{T("attn_out.weight")}, true},
            {{T("ffn_up.weight")}, true},
            {{T("ffn_down.weight")}, true},
            {{T("attn_q.bias"), T("attn_k.bias"), T("attn_v.bias")}, false},
            {{T("attn_out.bias")}, false},
            {{T("ffn_up.bias")}, false},
            {{T("ffn_down.bias")}, false},
            {{T("ln1.weight")}, false},
            {{T("ln1.bias")}, false},
            {{T("ln2.weight")}, false},
            {{T("ln2.bias")}, false},
        }});
    }
    const TensorRef & mm0 = gguf_.get("mm.0.weight"), & mm1 = gguf_.get("mm.1.weight"), & mm2 = gguf_.get("mm.2.weight");
    muse_mid_dim_ = (int) mm0.ne[1];
    if (mm0.ne[0] != (int64_t) c.n_embd * 4 || mm1.ne[0] != muse_mid_dim_ || mm1.ne[1] != muse_mid_dim_ ||
        mm2.ne[0] != muse_mid_dim_ || mm2.ne[1] != c.out_dim)
        throw std::runtime_error("vision: muse-glimmer projector shapes do not match");
    jobs.push_back({(int) (base_stage + c.n_layer), {
        {{&gguf_.get("v.post_ln.weight")}, false},
        {{&gguf_.get("v.post_ln.bias")}, false},
        {{&mm0}, true},
        {{&mm1}, true},
    }});
    jobs.push_back({(int) (base_stage + c.n_layer + 1), {
        {{&mm2}, true},
    }});
    for (const auto & job : jobs) {
        Stage & st = stages_[job.sidx];
        size_t off = 0;
        for (const auto & [ts, f16] : job.parts) {
            off = (off + 255) / 256 * 256;
            st.off.push_back(off);
            for (const TensorRef * t : ts) off += (size_t) t->ne[0] * (size_t) t->nrows() * (f16 ? 2 : 4);
        }
        st.bytes = (off + 255) / 256 * 256;
        CUDA_CHECK(cudaHostAlloc((void **) &st.host, st.bytes, cudaHostAllocPortable));
        stage_max_ = std::max(stage_max_, st.bytes);
    }
    const int nthr = std::max(1, std::min<int>((int) jobs.size(), (int) std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    pool.reserve(nthr);
    for (int ti = 0; ti < nthr; ++ti) {
        pool.emplace_back([&, ti]() {
            for (size_t ji = (size_t) ti; ji < jobs.size(); ji += (size_t) nthr) {
                const auto & job = jobs[ji];
                Stage & st = stages_[job.sidx];
                for (size_t pi = 0; pi < job.parts.size(); ++pi) {
                    const bool f16 = job.parts[pi].second;
                    uint8_t * dst = st.host + st.off[pi];
                    for (const TensorRef * t : job.parts[pi].first) {
                        copy_tensor(*t, dst, f16);
                        dst += (size_t) t->ne[0] * (size_t) t->nrows() * (f16 ? 2 : 4);
                    }
                }
            }
        });
    }
    for (auto & th : pool) th.join();
}

void VisionEncoder::encode_muse(const uint8_t * rgb, int H, int W, float * out) {
    const auto & c = cfg_;
    const int u = c.unit();
    if (H % u || W % u || H <= 0 || W <= 0)
        throw std::runtime_error("vision: image sides must be multiples of " + std::to_string(u));
    DeviceScope ds(dev_);
    const double t0 = now_ms();
    const int P = c.patch, gh = H / P, gw = W / P, N = gh * gw, M = N / 4;
    const int E = c.n_embd, F = c.n_ff, D = c.head_dim(), Hn = c.n_head, K0 = 3 * P * P;
    const int O = c.out_dim, MID = muse_mid_dim_;
    const int win = c.pos_side; // 32

    // Build sparse window permutation (win x win tiles), inverse permutation, and per-window tile list
    const int nwin_h = (gh + win - 1) / win, nwin_w = (gw + win - 1) / win;
    std::vector<int32_t> sp_perm, inv_perm(N);
    sp_perm.reserve(N);
    std::vector<int> sp_slens;
    for (int wy = 0; wy < nwin_h; ++wy) {
        for (int wx = 0; wx < nwin_w; ++wx) {
            int cnt = 0;
            for (int hh = 0; hh < win; ++hh) {
                for (int ww = 0; ww < win; ++ww) {
                    const int gy = wy * win + hh, gx = wx * win + ww;
                    if (gy < gh && gx < gw) {
                        sp_perm.push_back(gy * gw + gx);
                        ++cnt;
                    }
                }
            }
            if (cnt > 0) sp_slens.push_back(cnt);
        }
    }
    for (int i = 0; i < N; ++i) inv_perm[sp_perm[i]] = i;

    std::vector<int3> sparse_tiles;
    {
        int woff = 0;
        for (int slen : sp_slens) {
            for (int r = 0; r < slen; r += 64)
                sparse_tiles.push_back(make_int3(woff + r, woff, woff + slen));
            woff += slen;
        }
    }

    const bool use_flash = (D == 96) && !(getenv("BNK_VISION_FLASH") && atoi(getenv("BNK_VISION_FLASH")) == 0);
    const int RB = std::min(N, 2048);
    const int RB_M = std::min(M, 2048);
    const int max_pos = std::max(gh, gw);
    const size_t rgb_bytes = (size_t) H * W * 3;
    const size_t y_bytes = std::max({(size_t) RB * std::max(3 * E, F) * 4,
                                     (size_t) RB_M * std::max(MID, O) * 4, rgb_bytes});
    const size_t ffh_bytes = std::max((size_t) RB * F * 2, (size_t) RB_M * std::max(4 * E, MID) * 2);
    const size_t s_bytes = use_flash ? 0 : ((size_t) 64 << 20);
    const int R_cublas = use_flash ? 0 : std::max(16, std::min(N, (int) (s_bytes / ((size_t) Hn * N * 2))));

    size_t off = 0;
    auto carve = [&](size_t bytes) { off = (off + 255) / 256 * 256; const size_t o = off; off += bytes; return o; };
    const size_t o_w0 = carve(stage_max_), o_w1 = carve(stage_max_);
    const size_t o_x = carve((size_t) N * E * 4);
    const size_t o_h = carve((size_t) N * std::max(E, K0) * 2);
    const size_t o_q = carve((size_t) N * E * 2), o_k = carve((size_t) N * E * 2);
    const size_t o_v = carve((size_t) N * E * 2), o_o = carve((size_t) N * E * 2);
    const size_t o_y = carve(y_bytes);
    const size_t o_ffh = carve(ffh_bytes);
    const size_t o_s = s_bytes ? carve(s_bytes) : 0;
    const size_t o_sp = carve((size_t) N * 4);
    const size_t o_inv = carve((size_t) N * 4);
    const size_t o_cs = carve((size_t) (max_pos + 1) * (D / 4) * sizeof(float2));
    const size_t o_tl = carve(sparse_tiles.size() * sizeof(int3));

    uint8_t * base = (uint8_t *) scratch(off);
    wbuf_[0] = base + o_w0;
    wbuf_[1] = base + o_w1;
    float * x = (float *) (base + o_x), * y = (float *) (base + o_y);
    half * h = (half *) (base + o_h), * q = (half *) (base + o_q), * k = (half *) (base + o_k);
    half * v = (half *) (base + o_v), * o = (half *) (base + o_o), * ffh = (half *) (base + o_ffh);
    half * S = s_bytes ? (half *) (base + o_s) : nullptr;
    int32_t * d_sp = (int32_t *) (base + o_sp);
    int32_t * d_inv = (int32_t *) (base + o_inv);
    float2 * d_cs = (float2 *) (base + o_cs);
    int3 * d_tiles = (int3 *) (base + o_tl);

    const int ns = (int) stages_.size();
    fetch(0, 0);

    CUDA_CHECK(cudaMemcpyAsync(d_sp, sp_perm.data(), (size_t) N * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(d_inv, inv_perm.data(), (size_t) N * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(d_tiles, sparse_tiles.data(), sparse_tiles.size() * sizeof(int3), cudaMemcpyHostToDevice, st_));
    muse_rope_table_k<<<nblk((max_pos + 1) * (D / 4), 256), 256, 0, st_>>>(d_cs, max_pos, D, 10000.f);
    // Upload raw uint8 RGB into y (free until patch_embd GEMM) and extract normalized patches in sp_perm order
    CUDA_CHECK(cudaMemcpyAsync((uint8_t *) y, rgb, rgb_bytes, cudaMemcpyHostToDevice, st_));
    muse_rgb_to_patches_perm_k<<<N, 256, 0, st_>>>((const uint8_t *) y, d_sp, h, H, W, P, gw, N,
                                                   c.mean[0], c.mean[1], c.mean[2], c.std[0], c.std[1], c.std[2]);

    auto gemm = [&](const half * Wm, int mo, int kk, const half * X, int n, float * Y) {
        const float one = 1.f, zero = 0.f;
        BLAS_CHECK(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, mo, n, kk, &one, Wm, CUDA_R_16F, kk, X, CUDA_R_16F, kk,
                                &zero, Y, CUDA_R_32F, mo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };

    const float scale = 1.f / sqrtf((float) D);
    for (int s = 0; s < ns; ++s) {
        const int b = s & 1;
        if (s + 1 < ns) fetch(s + 1, b ^ 1);
        CUDA_CHECK(cudaStreamWaitEvent(st_, copied_[b], 0));
        const uint8_t * w = wbuf_[b];
        const auto & so = stages_[s].off;
        auto H16 = [&](int i) { return (const half *) (w + so[i]); };
        auto F32 = [&](int i) { return (const float *) (w + so[i]); };

        if (s == 0) {
            for (int r0 = 0; r0 < N; r0 += RB) {
                const int rn = std::min(RB, N - r0);
                gemm(H16(0), E, K0, h + (size_t) r0 * K0, rn, y);
                muse_pos_embed_preln_k<<<rn, 256, 0, st_>>>(y, d_sp + r0, pos_table_, F32(1), F32(2),
                                                            x + (size_t) r0 * E, E, gh, gw, c.pos_side,
                                                            muse_swap_pos_wh_, c.eps);
            }
        } else if (s <= c.n_layer) {
            const int il = s - 1;
            const bool is_global = (il == c.n_layer - 1) || ((il + 1) % 4 == 0);
            layernorm_k<<<N, 256, 0, st_>>>(x, F32(8), F32(9), h, E, c.eps);
            for (int r0 = 0; r0 < N; r0 += RB) {
                const int rn = std::min(RB, N - r0);
                gemm(H16(0), 3 * E, E, h + (size_t) r0 * E, rn, y);
                muse_qkv_rope_k<<<rn, 256, 0, st_>>>(y, F32(4), d_sp, d_cs, q, k, v, E, Hn, gw, r0);
            }
            if (use_flash) {
                if (is_global) {
                    muse_flash_attn_d96_k<<<dim3((N + 63) / 64, Hn), 256, 0, st_>>>(q, k, v, o, nullptr, N, E, scale);
                } else {
                    muse_flash_attn_d96_k<<<dim3((int) sparse_tiles.size(), Hn), 256, 0, st_>>>(
                        q, k, v, o, d_tiles, N, E, scale);
                }
            } else {
                const float one = 1.f, zero = 0.f;
                auto run_span = [&](int beg, int len) {
                    const int R = std::max(16, std::min(len, (int) (s_bytes / ((size_t) Hn * len * 2))));
                    for (int r0 = 0; r0 < len; r0 += R) {
                        const int rn = std::min(R, len - r0);
                        BLAS_CHECK(cublasGemmStridedBatchedEx(
                            blas_, CUBLAS_OP_T, CUBLAS_OP_N, len, rn, D, &scale, k + (size_t) beg * E, CUDA_R_16F, E, D,
                            q + (size_t) (beg + r0) * E, CUDA_R_16F, E, D, &zero, S, CUDA_R_16F, len,
                            (long long) len * rn, Hn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        softmax_k<<<Hn * rn, 256, 0, st_>>>(S, len);
                        BLAS_CHECK(cublasGemmStridedBatchedEx(
                            blas_, CUBLAS_OP_N, CUBLAS_OP_N, D, rn, len, &one, v + (size_t) beg * E, CUDA_R_16F, E, D,
                            S, CUDA_R_16F, len, (long long) len * rn, &zero, o + (size_t) (beg + r0) * E, CUDA_R_16F, E,
                            D, Hn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                };
                (void) R_cublas;
                if (is_global) {
                    run_span(0, N);
                } else {
                    int woff = 0;
                    for (int slen : sp_slens) { run_span(woff, slen); woff += slen; }
                }
            }
            for (int r0 = 0; r0 < N; r0 += RB) {
                const int rn = std::min(RB, N - r0);
                gemm(H16(1), E, E, o + (size_t) r0 * E, rn, y);
                residual_k<<<nblk((int64_t) rn * E, 256), 256, 0, st_>>>(x + (size_t) r0 * E, y, F32(5), E,
                                                                        (int64_t) rn * E);
            }
            layernorm_k<<<N, 256, 0, st_>>>(x, F32(10), F32(11), h, E, c.eps);
            for (int r0 = 0; r0 < N; r0 += RB) {
                const int rn = std::min(RB, N - r0);
                gemm(H16(2), F, E, h + (size_t) r0 * E, rn, y);
                gelu_k<false><<<nblk((int64_t) rn * F, 256), 256, 0, st_>>>(y, F32(6), ffh, F, (int64_t) rn * F);
                gemm(H16(3), E, F, ffh, rn, y);
                residual_k<<<nblk((int64_t) rn * E, 256), 256, 0, st_>>>(x + (size_t) r0 * E, y, F32(7), E,
                                                                        (int64_t) rn * E);
            }
        } else if (s == c.n_layer + 1) {
            // Post-LN + inv_perm + 2x2 channel-outer pixel shuffle + mm.0 -> erf GELU -> mm.1 -> erf GELU
            // Store mid-projector FP16 output [M, MID] into q (size N*E = 4*M*1536 = 6144*M >= 4096*M!)
            layernorm_k<<<N, 256, 0, st_>>>(x, F32(0), F32(1), h, E, c.eps);
            for (int m0 = 0; m0 < M; m0 += RB_M) {
                const int mn = std::min(RB_M, M - m0);
                muse_pixel_shuffle_k<<<mn, 256, 0, st_>>>(h, d_inv, ffh, E, gw, m0);
                gemm(H16(2), MID, 4 * E, ffh, mn, y);
                ink_gelu_k<<<nblk((int64_t) mn * MID, 256), 256, 0, st_>>>(y, ffh, (int64_t) mn * MID);
                gemm(H16(3), MID, MID, ffh, mn, y);
                ink_gelu_k<<<nblk((int64_t) mn * MID, 256), 256, 0, st_>>>(y, q + (size_t) m0 * MID, (int64_t) mn * MID);
            }
        } else {
            // Stage n_layer + 2: mm.2 [MID -> O], stream out [M, O] FP32 to host
            for (int m0 = 0; m0 < M; m0 += RB_M) {
                const int mn = std::min(RB_M, M - m0);
                gemm(H16(0), O, MID, q + (size_t) m0 * MID, mn, y);
                CUDA_CHECK(cudaMemcpyAsync(out + (size_t) m0 * O, y, (size_t) mn * O * 4, cudaMemcpyDeviceToHost, st_));
            }
        }
        CUDA_CHECK(cudaEventRecord(used_[b], st_));
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaStreamSynchronize(copy_));
    release_scratch();
    ms += now_ms() - t0;
    ++images;
    tokens += M;
}

}  // namespace bnk
