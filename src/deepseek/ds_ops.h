// DeepSeek-V4.1 kernels: hyper-connection mixes (Sinkhorn), pair RoPE with YaRN, the window + compressed-KV
// attention with sinks, the KV compressor, the indexer (scores, candidate blocks, top-k by radix select), the
// Engram gate, sqrt-softplus routing. Activations fp32, token-major; positions come from device memory
// (`pos0`: the window's first position) so that forwards can be captured as graphs.
#pragma once

#include <cstdint>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/gemv.h"
#include "kernels/moe.h"

namespace bnk {

class Gemm;

constexpr int kDsRing = 128 + kMaxWindow;   // slots of the sliding-window ring: the window plus a decode window
constexpr int kDsMixSlots = 16;              // tokens the small-window mixes' scratch holds (ds_hc_mixes)
// the scratch of ds_hc_mixes' small-window path: kDsMixSlots x 25 dots, then kDsMixSlots counters (zero at rest)
constexpr size_t kDsMixScratch = (size_t) kDsMixSlots * 25 + kDsMixSlots;

// rotary inverse frequencies for `n_rot` dims (n_rot/2 pairs); yarn_orig > 0 applies YaRN
std::vector<float> ds_rope_inv_freq(int n_rot, float base, float factor, int yarn_orig, float beta_fast, float beta_slow);

// ---- hyper-connections
// per token: m = fn . rmsnorm(res) (res [T][hc*E] as one vector), then pre = sigmoid(m[0:hc]*s0 + b) + eps,
// post = 2 sigmoid(m[hc:2hc]*s1 + b), comb [hc][hc] = sinkhorn(softmax(m[2hc:]*s2 + b) + eps)
// scratch (optional, [T][(2+hc)*hc + 1] floats): with it, small windows run the mixer dots on separate blocks
void ds_hc_mixes(const float * res, const float * fn, const float * scale, const float * base, float * pre, float * post,
                 float * comb, int T, int hc, int E, float eps, float hc_eps, int iters, cudaStream_t s, float * scratch = nullptr);
// out[t][e] = sum_s pre[t][s] * res[t][s*E + e]
void ds_hc_pre(const float * res, const float * pre, float * out, int T, int hc, int E, cudaStream_t s);
// the same into `mixed` (may be null), then xn = rmsnorm(mixed) * w and xn quantized into q, in one launch
void ds_hc_pre_norm_q(const float * res, const float * pre, const float * w, float * mixed, float * xn, int T, int hc, int E,
                      float eps, ActQ8 & q, cudaStream_t s);
// res[t][k][e] = post[t][k] * x[t][e] + sum_j comb[t][j*hc + k] * res[t][j][e]   (in place)
void ds_hc_post(const float * x, float * res, const float * post, const float * comb, int T, int hc, int E, cudaStream_t s);
// Fused decode mHC: ds_hc_post(x, res, post, comb) + ds_hc_pre_norm_q(res, next_pre, w, mixed, xn, q) in one pass!
void ds_hc_post_pre_norm_q(const float * x, float * res, const float * post, const float * comb, const float * next_pre,
                           const float * w, float * mixed, float * xn, int T, int hc, int E, float eps, ActQ8 & q,
                           cudaStream_t s);
// Fused prefill mHC: ds_hc_post + ds_hc_pre + rmsnorm (+ optional fp16 output & optional per-token res sum-of-squares)
void ds_hc_post_pre_norm_f16(const float * x, float * res, const float * post, const float * comb, const float * next_pre,
                             const float * w, float * xn, half * x16, float * res_ss, int T, int hc, int E, float eps,
                             cudaStream_t s);
// Fused prefill mHC pre + rmsnorm (+ optional fp16 output & optional per-token res sum-of-squares)
void ds_hc_pre_norm_f16(const float * res, const float * pre, const float * w, float * xn, half * x16, float * res_ss,
                        int T, int hc, int E, float eps, cudaStream_t s);
// Prefill GEMM-backed mHC mixes: computes res @ fn^T via cuBLAS SGEMM (reads 2 MB fn once per tile instead of per token)
// + Sinkhorn finish. dots_scratch: [T][24] floats; res_ss (optional [T] floats): precomputed sum(res[t]^2).
void ds_hc_mixes_gemm(Gemm & gemm, const float * res, const float * fn, const float * scale, const float * base,
                      float * pre, float * post, float * comb, int T, int hc, int E, float eps, float hc_eps, int iters,
                      float * dots_scratch, const float * res_ss, cudaStream_t s);
// pre[t][s] = (s == 0)
void ds_onehot(float * pre, int T, int hc, cudaStream_t s);

// ---- attention
// q [T][H][D]: the last n_rot dims of every head rotated at position pos0 + t (adjacent pairs)
void ds_rope_heads(float * q, int T, int H, int D, int n_rot, const int * pos0, const float * inv_freq, cudaStream_t s);
// kv [T][D] -> rmsnorm * w, rotated at pos0 + t, stored fp16 into ring slot (pos0 + t) % kDsRing; with `origin` >= 0
// the destination is a linear buffer instead: row (pos0 + t - origin) (a prompt chunk's window buffer)
void ds_kv_prep(const float * kv, const float * w, half * ring, int T, int D, int n_rot, const int * pos0,
                const float * inv_freq, float eps, cudaStream_t s, int origin = -1);
// ds_rope_heads(q) and ds_kv_prep(kv) in one launch (a decode window)
void ds_rope_kv_prep(float * q, int H, const float * kv, const float * w, half * ring, int T, int D, int n_rot, const int * pos0,
                     const float * inv_freq, float eps, cudaStream_t s, int origin = -1);
// out[t][h][:] over the window (ring slots of positions max(0, p-W+1)..p; with origin >= 0 the rows p - origin of a
// linear buffer) and the selected compressed rows (idx[t][k] into comp [.][D], -1 = none; idx may be null: window
// only), with the per-head sink in the softmax denominator; the output's last n_rot dims get the query's rotation
// removed. H % 8 == 0, D == 512.
void ds_attention(const float * q, const half * ring, const half * comp, const int32_t * idx, int k_sel,
                  const float * sinks, float * out, int T, int H, int D, int W, int n_rot, const int * pos0,
                  const float * inv_freq, float scale, cudaStream_t s, int origin = -1,
                  float * part_o = nullptr, float * part_ml = nullptr, ActQ8 * q_out = nullptr, int q_row0 = 0,
                  int p_lo = 0);
// the DSpark drafter's block: T rows at positions pos0..pos0+T-1 whose keys are in the ring, every row attending to
// the W positions before pos0 (none below p_lo: unfed ring slots) and to all T block rows (not causal), with the sinks;
// the output de-rotated per row
// Benchmark-only compact compressed latents. Local window rows remain FP16, one scale per 512-value latent.
void ds_attention_tc_i8(const float * q, const half * ring, const int8_t * comp, const float * scales, const int32_t * idx,
                        int k_sel, const float * sinks, float * out, int T, int H, int W, int n_rot, const int * pos0,
                        const float * inv_freq, float scale, cudaStream_t s, int origin);
// bnkv (WHT-4b compressed latents in VRAM + 4-way VRAM exact-token cache + exact FP16 Pass-2 refinement from pinned RAM)
constexpr int kDsBnkvCacheSets = 2048;
constexpr int kDsBnkvCacheWays = 4;
constexpr int kDsBnkvCacheCap = kDsBnkvCacheSets * kDsBnkvCacheWays;
constexpr int kDsBnkvMissCap = 1024;
constexpr int kDsBnkvMissBitWords = 128;   // 4096-bit deduplication bloom filter for per-step cache misses
constexpr int kDsBnkvMaxSplits = 25;       // up to 17 Pass-0/1 splits + 4 Stage-2a + 4 Stage-2b splits (fills all 80 SMs)
struct DsBnkvCache {
    half * data = nullptr;        // [kDsBnkvCacheCap][512] in VRAM
    int32_t * tag = nullptr;      // [kDsBnkvCacheCap] (-1 = empty)
    uint32_t * stamp = nullptr;   // [kDsBnkvCacheCap] writeback dedup stamp
    int32_t * miss_tok = nullptr; // [kDsBnkvMissCap] per-step deduplicated missed compressed row IDs
    int32_t * miss_cnt = nullptr; // [1] missed count
    uint32_t * miss_bits = nullptr;// [kDsBnkvMissBitWords] per-step miss deduplication bitmask
    uint32_t * step_ctr = nullptr;// [1] monotonic step counter
    float * part_o = nullptr;     // [kDsBnkvMaxSplits][kMaxWindow][H][512] split-KV partial outputs (shared per stage)
    float * part_ml = nullptr;    // [kDsBnkvMaxSplits][kMaxWindow][H][2] split-KV partial (m, l)
    float * s_hist = nullptr;     // [kMaxWindow][H][512] L2-resident exact FP32 coarse logits
};
inline int ds_bnkv_zh_mode(int kv_m) { return kv_m == 5 ? 1 : kv_m == 6 ? 2 : 0; }
inline size_t ds_bnkv_qh_row_bytes(int kv_m, int D) {
    return kv_m == 5 ? ((size_t) 9 * D / 32) : kv_m == 6 ? ((size_t) 7 * D / 32) : 0;
}
void ds_bnkv_cache_reset(const DsBnkvCache & cache, cudaStream_t s);
void ds_attention_bnkv(const float * q, const half * ring, const uint8_t * ckc_q4, const half * ckc_sc,
                       const half * host_ckc, const int32_t * idx, int k_sel, const float * sinks, float * out,
                       int T, int H, int D, int W, int n_rot, const int * pos0, const float * inv_freq, float scale,
                       cudaStream_t s, int origin = -1, DsBnkvCache cache = {}, ActQ8 * q_out = nullptr, int q_row0 = 0,
                       const uint8_t * ckc_qh = nullptr, int zh_mode = 0, int p_lo = 0);
void ds_bnkv6_dequant_to_f16(const uint8_t * ckc_q4, const uint8_t * ckc_qh, const half * ckc_sc, int from_row,
                             int n_rows, half * dst_f16, cudaStream_t s, int zh_mode = 1);
void ds_attention_block(const float * q, const half * ring, const float * sinks, float * out, int T, int H, int D, int W, int n_rot,
                        const int * pos0, const float * inv_freq, float scale, cudaStream_t s, int p_lo = 0,
                        const int * d_p_lo = nullptr);
// after a prompt chunk: positions [p_from, p_to) of the linear window buffer (row p - origin) into the ring
void ds_ring_fill(const half * win, int origin, half * ring, int p_from, int p_to, int D, cudaStream_t s);
// h[n][f] = silu(min(g, limit)) * clamp(u, -limit, limit) from gu [n][2F] (gate | up); limit <= 0: no clamp
void ds_silu_mul_clamp(const float * gu, float * h, int N, int F, float limit, cudaStream_t s);

// ---- KV compression (kv-source layers)
// From the window's raw projections kv [T][D] / score [T][D] (score unused for ratio 1) and the state (the raw
// row of position pos0 - 1 when pos0 % ratio != 0): every group completing inside the window gets its latent
// (softmax-pooled, rmsnorm * w, rotated at position group * ratio) in ckc[group][D] (fp16) and its index key
// (rmsnorm(idx_k . latent) * idx_k_w, rotated likewise) in ikc[group][ID]. idx_k: fp16 [ID][D].
void ds_compress(const float * kv, const float * score, const float * st_kv, const float * st_sc, const float * w,
                 const half * idx_k, const float * idx_k_w, half * ckc, half * ikc, int T, int ratio, int D, int ID,
                 int n_rot, const int * pos0, const float * inv_freq, float eps, cudaStream_t s);
void ds_compress_bnkv(const float * kv, const float * score, const float * st_kv, const float * st_sc, const float * w,
                      const half * idx_k, const float * idx_k_w, uint8_t * ckc_q4, half * ckc_sc, half * host_ckc,
                      half * ikc, int T, int ratio, int D, int ID, int n_rot, const int * pos0, const float * inv_freq,
                      float eps, cudaStream_t s, int32_t * cache_tag = nullptr, uint8_t * ckc_qh = nullptr,
                      int zh_mode = 0);
// after a commit of c rows: the state takes row c - 1 when (pos0 + c) % ratio != 0
void ds_compress_commit(const float * kv, const float * score, float * st_kv, float * st_sc, int c, int ratio, int D,
                        const int * pos0, cudaStream_t s);

// ---- indexer (index-source layers)
// iq [T][IH][ID]: rotate the last n_rot dims at pos0 + t
// scores[t][c] = sum_h relu(iq[t][h] . ik[c]) * iw[t][h] for c < n_vis(t) = (pos0 + t + 1) / ratio, -inf beyond
// (up to n_max rows of the key cache; grid sized for n_max). Masked blocks may be left unwritten.
void ds_index_scores(const float * iq, const half * ikc, const float * iw, float * scores, int T, int IH, int ID,
                     int ratio, int n_max, int64_t lds, const int * pos0, cudaStream_t s, const uint32_t * cand = nullptr, int bs = 0);
inline constexpr int kDsIndexTcKeyTile = 4096;
// Dense eager prefill. Store only causal scores, with bounded scratch for one key tile.
void ds_index_scores_tc(Gemm & gemm, const float * iq, const half * ikc, const float * iw, float * scores,
                        int T, int IH, int ID, int ratio, int pos0, int n_max, int64_t lds, int tile,
                        half * query_half, float * dots, cudaStream_t s);
// Experimental 128-wide int8 keys with a positive scale per key. Candidate blocks, if present, have size eight.
void ds_index_scores_i8(const float * iq, const int8_t * keys, const float * scales, const float * iw, float * scores,
                        int T, int IH, int ratio, int n_max, int64_t lds, const int * pos0, const uint32_t * cand,
                        cudaStream_t s);
// Experimental 8-key block compaction. Capacity must cover all selected blocks per row.
void ds_index_scores_compact8(const float * iq, const half * ikc, const float * iw, float * scores, int T, int IH,
                              int ratio, int n_max, int64_t lds, const int * pos0, const uint32_t * cand,
                              int capacity, int * blocks, int * counts, cudaStream_t s);
// Candidate mask row stride, in 32-bit words (one bit per candidate block).
constexpr int64_t ds_candidate_words(int64_t blocks) { return (blocks + 31) / 32; }
// Top `k` eligible keys of each row, padded with -1. A zero candidate bit excludes its block.
void ds_topk_select(const float * scores, int64_t lds, int T, int ratio, int k, const int * pos0, const uint32_t * cand,
                    int bs, int32_t * idx, cudaStream_t s);
// candidate blocks: block scores (max over bs positions; the block of position n_vis - 1 pinned), the top
// `k_blocks` marked in cand[t][..] (packed bits, stride ds_candidate_words(ldb)). Scratch has
// [T][ldb] float scores where ldb = ceil(lds / bs).
void ds_cand_blocks(const float * scores, int64_t lds, int T, int ratio, int bs, int k_blocks, int n_blocks,
                    const int * pos0, float * scratch, uint32_t * cand, cudaStream_t s);
// Compact candidate-block pipeline (DeepInfer pattern): layer 20 emits compact int32[T][k_blocks] block IDs +
// cand_cnt[T]; downstream layers 24/28/32/36 score ONLY those <= k_blocks*bs keys densely into scores_compact
// [T][lds_c] (<= 16,384 wide, via Volta WMMA TC) and run radix top-k over <= 16,384 keys with fused index restore!
void ds_cand_blocks_compact(const float * scores, int64_t lds, int T, int ratio, int bs, int k_blocks, int n_blocks,
                            const int * pos0, float * scratch, int32_t * cand_ids, int32_t * cand_cnt, cudaStream_t s);
void ds_index_scores_cand_compact(const float * iq, const half * ikc, const float * iw, float * scores_compact,
                                  int64_t lds_c, int T, int IH, int ID, int ratio, int bs, int k_blocks,
                                  const int * pos0, const int32_t * cand_ids, const int32_t * cand_cnt, cudaStream_t s);
void ds_topk_select_cand_compact(const float * scores_compact, int64_t lds_c, int T, int ratio, int bs, int k_blocks,
                                 int k, const int * pos0, const int32_t * cand_ids, const int32_t * cand_cnt,
                                 int32_t * idx, cudaStream_t s);

// Update a trimmed prefill chunk's position and its index score tile positions on the same stream.
void ds_prefill_positions(int * position, int * tile_positions, int tiles, int base, int tile_rows, cudaStream_t s);

// ---- Engram
// key [T][hc][E], value [T][E] (the wkv projection's rows), w [hc][E] (q_weight * k_weight):
// gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)), dot = rmsnorm-weighted key/stream product / sqrt(E);
// res[t][s] += gate * value[t]
// skip (optional, per row): rows left alone (image cells)
void ds_engram_gate(float * res, const float * key, int64_t ldk, const float * value, int64_t ldv, const float * w, int T,
                    int hc, int E, float eps, cudaStream_t s, const uint8_t * skip = nullptr);

// ---- routing: s = sqrt(softplus(logits)); top-k of s + bias; w = s / (sum + 1e-20) * scale (norm: renormalize).
// bias_vl and vl (optional): rows with vl[t] != 0 (image cells) take bias_vl instead of bias
void ds_route(const float * logits, const float * bias, int T, int n_exp, int k, float scale, bool norm, int32_t * ids,
              float * w, cudaStream_t s, const float * bias_vl = nullptr, const uint8_t * vl = nullptr);

// ---- the PCIe lane of decode: the next layer's non-resident experts, predicted from this layer's FFN input, pulled
// from their host copies into staging slots while this layer's FFN and the next layer's attention run
// out[0..P): the experts of ids/w [T][k] (a predicted routing) that slot_of says are not resident, highest weight (the
// max over the window's tokens) first; -1 past them
// state (optional, one int per layer): 1 = a pull in flight after the pick, 2 = committed, 0 = restored
void ds_pull_pick(const int32_t * ids, const float * w, int T, int k, const int32_t * slot_of, int32_t * out, int P, cudaStream_t s,
                  int32_t * state = nullptr);
// raw + p * bytes = the blob of expert picks[p] (blob_ptr[e]: the device alias of its host copy); nothing for -1
void ds_pull_copy(const int32_t * picks, int P, const uint64_t * blob_ptr, size_t bytes, uint8_t * raw, cudaStream_t s);
// after the repack into the slots: slot_of[picks[p]] = slot0 + p, staged[p] = picks[p]
void ds_pull_commit(const int32_t * picks, int P, int32_t * slot_of, int slot0, int32_t * staged, cudaStream_t s,
                    int32_t * state = nullptr);
// after the layer: slot_of[staged[p]] = -1 again; stats[0] += experts staged, stats[1] += those the hit list used,
// stats[2] += pulls still in flight here (waited for)
void ds_pull_restore(int32_t * staged, int P, int32_t * slot_of, int slot0, const HitList * hits, uint32_t * stats, cudaStream_t s,
                     int32_t * state = nullptr);

// ---- misc
// y[t][:] = x[t][:] (n floats per row) for rows [0, T): a strided copy helper for the pipeline transfers
void ds_copy_rows(const float * x, int64_t ldx, float * y, int64_t ldy, int T, int n, cudaStream_t s);
// Transfers done by kernels rather than the copy engine, for a stream that must not queue behind the expert
// streaming (a copy engine serves its copies in order: a 2 GB prefetch ahead of a 1 KB table would stall the compute
// stream until it is through). src is the device alias of mapped pinned host memory.
void ds_copy_from_host(const void * src, void * dst, size_t bytes, cudaStream_t s);
// dst[t][:] = map[t] >= 0 ? src[t][:] : 0 for t < N (src, map: mapped host; the CPU experts' rows for the tokens that had CPU tasks)
// dst[t][:] = map[t] >= 0 ? src[map[t]][:] : 0 (src: the CPU's answer rows, host-mapped; map: a token's row in it)
void ds_rows_from_host(const float * src, const int32_t * map, float * dst, int N, int E, cudaStream_t s);
// xc[m][:] = x[tok[m]][:] for m < M (tok: host-mapped): the rows the CPU needs, compact, before their copy out
void ds_rows_gather(const float * x, const int32_t * tok, float * xc, int M, int E, cudaStream_t s);
// DSpark fused Markov greedy argmax (logits[v] + optional bias[v] -> out_tok & next_id in one pass),
// fused stochastic top-K softmax sampler (sorted top-K with optional top_k/top_p/min_p + per-step inv_temp ->
// exact double-precision dist + draw -> out_tok & next_id on GPU), ring gather for CUDA-graphed feed(), and GPU
// confidence head.
struct DsSparkSampleCfg {
    int32_t top_k = 0;      // 0 = all K candidates
    float top_p = 1.f;      // 1.0 = no nucleus truncation
    float min_p = 0.f;      // 0.0 = no min-p truncation
};
void ds_spark_markov_argmax(const float * logits, const float * bias, int V, int32_t * out_tok, int32_t * next_id,
                            float * part_val, int32_t * part_idx, cudaStream_t s);
void ds_spark_markov_sample(const int32_t * ids, const float * vals, int K, const float * inv_temp, const float * u,
                            const DsSparkSampleCfg * cfg, int32_t * out_tok, int32_t * next_id,
                            int32_t * out_ids, float * out_probs, int32_t * out_cnt, cudaStream_t s);
void ds_spark_gather_ring(const float * ring, const int32_t * pos0, int nslots, int m, int64_t cols, float * out,
                          cudaStream_t s);
void ds_spark_conf(const float * mixed_row, const float * w1_row, const float * conf_w, int E, int RK,
                   float * out_conf, cudaStream_t s, float inv_temp = 1.f);

void ds_zero_half(half * p, size_t n, cudaStream_t s);
// y[i] = a[i] + b[i]
void ds_add(const float * a, const float * b, float * y, size_t n, cudaStream_t s);
// y[t][:] += w[t] * x[t][:] for T rows of E (w on the device; a row with w = 0 is skipped)
void ds_add_scaled_rows(const float * x, const float * w, float * y, int T, int E, cudaStream_t s);
// out[t][e] = mean over s of res[t][s*E + e] (row stride ldo): the hyper-connection copies collapsed by averaging, what
// the DSpark drafter reads at its target layers' attention input
void ds_hc_mean(const float * res, float * out, int64_t ldo, int T, int hc, int E, cudaStream_t s);
// the same into slot (pos0 + t) % nslots of a position-indexed ring (rows of stride ldo; pos0 on the device)
void ds_hc_mean_ring(const float * res, float * ring, int64_t ldo, int T, int hc, int E, const int * pos0, int nslots, cudaStream_t s);
// kwin[p - origin][:] = ring[p % kDsRing][:] for p in [p_from, p_to): a chunk's window rows before it, out of the ring
void ds_ring_read(const half * ring, int origin, half * kwin, int p_from, int p_to, int D, cudaStream_t s);

// Multi-stage remote compressed-KV mirroring (decode, CUDA-graph-safe): packs/unpacks the compressed rows written
// by a decode window (pos0..pos0+T-1, identical group rule to ds_compress) into/from a compact staging buffer so
// a downstream stage whose kv_src[il] < l0_ keeps a local mirror of ckc/ikc (and BNKV buffers).
struct DsKvXferLayout {
    size_t off_ikc = 0, ikc_bytes = 0;
    size_t off_ckc = 0, ckc_bytes = 0;
    size_t off_q4 = 0, q4_bytes = 0;
    size_t off_qh = 0, qh_bytes = 0;
    size_t off_sc = 0, sc_bytes = 0;
    size_t off_host = 0, host_bytes = 0;
    size_t row_bytes = 0;
};
DsKvXferLayout ds_kv_xfer_layout(int D, int ID, int kv_mode);
void ds_kv_xfer_pack(uint8_t * stage, const DsKvXferLayout & lay, int slot_base, const half * ikc, const half * ckc,
                     const uint8_t * ckc_q4, const uint8_t * ckc_qh, const half * ckc_sc, const half * host_ckc,
                     int T, int ratio, const int * pos0, cudaStream_t s);
void ds_kv_xfer_unpack(const uint8_t * stage, const DsKvXferLayout & lay, int slot_base, half * ikc, half * ckc,
                       uint8_t * ckc_q4, uint8_t * ckc_qh, half * ckc_sc, half * host_ckc, int32_t * cache_tag,
                       int T, int ratio, const int * pos0, cudaStream_t s);

}  // namespace bnk
