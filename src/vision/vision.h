// The vision encoders of the mmproj files. Qwen3.8 (projector qwen3vl_merger): a 27-layer ViT over
// 16x16 patches with 2D rotary positions and a learned position table resized to the image, then a merger that
// turns every 2x2 block of patches into one embedding of the language model's width. Images come in already
// resized (sides multiples of patch * merge); one encode() returns their embeddings in the model's token order
// (row-major over the merged grid).
// DeepSeek-V4.1 (projector deepseek41v, deepseek-ai/DeepSeek-V4.1-Flash-1017 inference/vision.py): a 32-layer ViT over
// 14x14 patches (RMSNorm, SwiGLU, 2D rotary positions, no position table), then the aligner: every 3x3 block of
// patches (the grid zero-padded to multiples of 3) -> Linear -> GELU -> Linear to the model's width. The language
// model reads an image as a span of cells: a start cell, then per row of the aligner's grid its cells and a newline
// cell, then an end cell (learned embeddings for the three markers); encode() returns the whole span.
// Mistral 5 Nano (projector nemochonk, Pixtral-style; the Mistral vLLM fork's pixtral.py VisionTransformer, PatchMerger,
// VisionLanguageAdapter): a 30-layer ViT over 14x14 patches (no biases, RMSNorm after the patch embedding and in the
// blocks, SwiGLU, 2D rotary positions on interleaved pairs), the output RMS-normed, every 2x2 block of patches
// merged by one matrix, then Linear -> tanh GELU -> Linear to the model's width. The language model reads an image
// as rows of cells, each row followed by [IMG_BREAK] (the last by [IMG_END]); encode() returns the whole span, the
// markers' rows being the language model's own embeddings of those tokens (set_markers).
//
// The weights stay in page-locked host memory as fp16 and stream to the GPU one layer ahead (about 0.9 GB per
// image over PCIe), so an idle encoder holds no VRAM; the activations come from the engine's VRAM budget for the
// length of the encode (borrowed from the expert cache, given back after).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/gguf_model.h"
#include "core/vmem.h"

namespace bnk {

enum class Projector { Qwen3VL, DeepSeek41V, Inkling2V, Nemochonk, MuseGlimmer };

struct VisionConfig {
    Projector kind = Projector::Qwen3VL;
    int n_embd = 0, n_ff = 0, n_layer = 0, n_head = 0, patch = 16, merge = 2, out_dim = 0, pos_side = 0;
    float eps = 1e-6f;
    float mean[3] = {0.5f, 0.5f, 0.5f}, std[3] = {0.5f, 0.5f, 0.5f};
    int head_dim() const { return n_embd / n_head; }
    // image sides are multiples of this (DeepSeek pads the patch grid to whole merge blocks itself; Inkling's
    // encoder pads any size up to it)
    int unit() const { return kind == Projector::DeepSeek41V ? patch : patch * merge; }
    bool pads() const { return kind == Projector::Inkling2V; }
    // the merged grid of an H x W image (rows, columns)
    void grid(int H, int W, int * gh, int * gw) const {
        if (pads()) {
            *gh = (H + unit() - 1) / unit();
            *gw = (W + unit() - 1) / unit();
            return;
        }
        const int m = kind == Projector::DeepSeek41V ? merge : 1;
        *gh = (H / unit() + m - 1) / m;
        *gw = (W / unit() + m - 1) / m;
    }
    // the language model's cells for it: the merged grid, or DeepSeek's span (start, rows of cells + newline, end)
    int cells(int H, int W) const {
        int gh, gw;
        grid(H, W, &gh, &gw);
        return kind == Projector::DeepSeek41V ? gh * (gw + 1) + 2 : kind == Projector::Nemochonk ? gh * (gw + 1) : gh * gw;
    }
};

class VisionEncoder {
public:
    ~VisionEncoder();
    // Opens the mmproj file and prepares the weights (host). `budget`: the engine's VRAM budget on `device`
    // (nullptr: plain allocations, for tools and tests).
    void load(const std::string & mmproj, int device, VramBudget * budget, bool verbose = true);
    bool loaded() const { return loaded_; }
    const VisionConfig & cfg() const { return cfg_; }
    // rgb: H x W x 3 bytes (row-major), H and W multiples of cfg().unit(). out: cfg().cells(H, W) rows of
    // cfg().out_dim floats (host).
    void encode(const uint8_t * rgb, int H, int W, float * out);
    // DeepSeek: a fixed scratch instead of one borrowed from the budget for each encode (the DeepSeek engine's expert
    // cache cannot give VRAM back); workspace_bytes() is what an image of up to max_cells cells needs
    size_t workspace_bytes(int max_cells) const;
    void set_workspace(void * p, size_t bytes) { fixed_ = p; fixed_bytes_ = bytes; }
    // Mistral 5 Nano: the rows of the row-end markers (the language model's embeddings of [IMG_BREAK] and
    // [IMG_END], 2 x out_dim) and their token ids (break_id / end_id from the mmproj)
    void set_markers(const std::vector<float> & break_and_end) { markers_ = break_and_end; }
    int break_id = -1, end_id = -1;
    double ms = 0;
    int64_t images = 0, tokens = 0;

private:
    struct Stage {               // one streamed unit of weights: fp16 matrices, then fp32 vectors, page-locked
        uint8_t * host = nullptr;
        size_t bytes = 0;
        std::vector<size_t> off;  // byte offset of each part
    };
    VisionConfig cfg_;
    GgufModel gguf_;
    bool loaded_ = false;
    int dev_ = 0;
    VramBudget * budget_ = nullptr;
    std::vector<Stage> stages_;  // 0: patch embedding, 1..n_layer: the blocks, then post-norm and merger (DeepSeek:
                                 // the aligner's matrices in column parts, kAlignParts1 + kAlignParts2 stages)
    std::vector<float> markers_; // DeepSeek: the start, end and newline embeddings (host, 3 x out_dim)
    void * fixed_ = nullptr;
    size_t fixed_bytes_ = 0;
    size_t stage_max_ = 0;
    float * pos_table_ = nullptr;   // device, [pos_side^2][n_embd] (fp32, kept: 10.6 MB)
    cudaStream_t st_ = nullptr, copy_ = nullptr;
    cudaEvent_t copied_[2] = {nullptr, nullptr}, used_[2] = {nullptr, nullptr};
    cublasHandle_t blas_ = nullptr;
    uint8_t * wbuf_[2] = {nullptr, nullptr};   // device stage buffers (in the scratch, like the activations)
    ElasticBuf arena_;                          // the scratch from the budget ...
    void * plain_ = nullptr;                    // ... or a plain allocation (no budget)
    size_t plain_bytes_ = 0;
    void * scratch(size_t bytes);
    void release_scratch();
    void add_stage(const std::vector<std::pair<const TensorRef *, bool>> & parts);
    void add_stage_vals(std::vector<std::pair<std::vector<float>, bool>> parts, const std::string & what);
    void fetch(int s, int buf);
    void load_ds();
    void encode_ds(const uint8_t * rgb, int H, int W, float * out);
    // Inkling 2 (inkling2v): a ViT with a CLS token, a learned position table (bilinearly resized), 2D RoPE, layer
    // scale; the patches merged 2 x 2 and projected
    std::vector<float> pos_host_, cls_;           // the table [side^2][E] and CLS + its position (host)
    void load_ink();
    void encode_ink(const uint8_t * rgb, int H, int W, float * out);
    size_t ds_carve(int N, int M, size_t * offs) const;
    void load_nemo();
    void encode_nemo(const uint8_t * rgb, int H, int W, float * out);
    // Meta Muse-Glimmer (muse-glimmer-1.5 / muse-glimmer): 50-layer ViT over 14x14 patches (temporal sum w0+w1,
    // bilinear 32x32 pos table, pre_ln, 1-indexed 2D RoPE w|h, 32x32 sparse windows + every 4th/last global, post_ln,
    // channel-outer 2x2 pixel shuffle, 3-layer erf-GELU projector)
    bool muse_swap_pos_wh_ = false;
    int muse_mid_dim_ = 0;
    void load_muse(bool is_1_5);
    void encode_muse(const uint8_t * rgb, int H, int W, float * out);
};

}  // namespace bnk
