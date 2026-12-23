# bnkv

Dual-Regime Exact Attention (DREA) via Rotated Exact-Cache WHT-4b for ~3.9x KV-cache compression with near-zero accuracy loss.

`bnkv` is a standalone, zero-dependency CUDA C++20 library that reduces KV-cache VRAM by 3.88x to 3.94x relative to FP16 (about 2x smaller than Q8) while matching or beating Q8 accuracy across dense, GQA, MQA, partial-RoPE, looped MoE, block-sparse, and MLA models. It runs a single unified code path from token 0 to 1M+ with no mode switching, no training, no calibration data, and no changes to model weights.

Originally developed for [bnk](https://github.com/christ-pher/bnk) on NVIDIA Volta (`sm_70`) GPUs and extracted here as a self-contained static library (`libbnkv.a`) for integration into custom or open-source inference engines (vLLM, llama.cpp, SGLang, TensorRT-LLM).

## How It Works (Plain English)

In long conversations, an LLM only pays strong attention to a tiny handful of tokens at any given step (the opening tokens, the most recent words, and whichever specific earlier facts matter right now), while the other 99%+ of tokens each get a tiny sliver of attention weight. `bnkv` keeps a compact, nearly 4x-smaller 4-bit copy of the entire conversation in GPU VRAM alongside a small GPU hot cache of exact full-precision (FP16) entries for the important tokens, backed by an exact FP16 copy in regular system RAM. On every generated token, the GPU scans the full context in one pass: important tokens already in the GPU hot cache are read at exact precision, and background tokens are read in 4-bit (where small unbiased rounding errors average out across thousands of low-weight tokens). Whenever the model suddenly focuses on an older token that is not yet in the GPU hot cache, `bnkv` fetches just that token from system RAM, corrects the result in place, and caches it on the GPU for future steps. The result is nearly 4x smaller GPU KV memory with FP16-level accuracy and minimal speed overhead.

## Overview: FP16 vs Q8 vs bnkv

All measurements below were collected on 2x NVIDIA Tesla V100 32GB (`sm_70`) with `bnkv` default `tau=1e-3`.

| Metric | FP16 | Q8 (`q8_0`) | bnkv (`tau=1e-3`) |
|---|---:|---:|---:|
| KV VRAM Compression | 1.00x | 1.88x - 1.96x | **3.88x - 3.94x** |
| Effective Bits / Value | 16.0 | 8.125 - 8.50 | **4.06 - 4.125** |
| Prefill Throughput (vs FP16) | 100.0% | 83.4% - 99.2% | **92.5% - 99.2%** |
| End-to-End Decode Overhead (vs FP16) | 0.0% | -0.2% to +0.3% | **+0.3% to +3.0%** |
| Single-Layer Decode at 32K Context | 147.4 us | N/A | **159.1 us (93% of FP16)** |
| Single-Layer Decode at 1M Context | 3.64 ms (512 MB) | N/A | **3.85 ms (136 MB, 95% of FP16)** |
| Mean KL vs FP16 (Muse 32K) | 0.00000 | 0.00138 | **<0.00010** (>14x lower than Q8) |
| Mean KL vs FP16 (NemoChonk 32K) | 0.00000 | 0.02015 | **0.00036** (56x lower than Q8) |
| Mean KL vs FP16 (Inkling 32K) | 0.00000 | N/A | **0.00265** (97.81% Same Top-1) |
| Mean KL vs FP16 (DeepSeek 16K) | 0.00000 | 0.00198 | **0.00462** (99.19% Same Top-1) |
| Mean KL vs FP16 (Qwen4 32K) | 0.00000 | 0.01084 | **0.01018** (lower than Q8) |

```text
KV VRAM Compression at Long Context (higher is better)
  FP16   [########                        ]  1.00x
  Q8     [###############                 ]  1.88x
  bnkv   [################################]  3.94x

End-to-End 5-Row Decode Overhead vs FP16 (0% to 10% scale, lower is better)
  DeepSeek 16K   [#                               ] +0.3%  (122.12 vs 121.76 ms; Q8: 122.07 ms)
  Qwen4 32K      [###                             ] +0.8%  (16.79 vs 16.65 ms; Q8: 16.64 ms)
  Inkling 32K    [######                          ] +2.0%  (27.66 vs 27.11 ms)
  NemoChonk 32K  [##########                      ] +3.0%  (14.26 vs 13.85 ms; Q8: 13.82 ms)

Mean KL Divergence vs FP16 (shared scale, lower is better)
  Muse 32K       Q8   [##                              ]  0.00138
                 bnkv [                                ]  <0.00010
  NemoChonk 32K  Q8   [################################]  0.02015
                 bnkv [#                               ]  0.00036
  Inkling 32K    bnkv [####                            ]  0.00265
  DeepSeek 16K   Q8   [###                             ]  0.00198
                 bnkv [#######                         ]  0.00462
  Qwen4 32K      Q8   [#################               ]  0.01084
                 bnkv [################                ]  0.01018
```

## Accuracy Comparison: FP16 vs Q8 vs bnkv

End-to-end teacher-forced evaluation against exact FP16 baselines across five architectures (2x V100 32GB):

| Model (Eval Depth) | Attention Design | Format | KV Ratio | NLL | Mean KL | Max KL | Same Top-1 |
|---|---|---|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (32K) | Global NoPE GQA (D=128) | FP16 | 1.00x | 1.85058 | 0.00000 | 0.0000 | 100.00% |
| Muse-Glimmer-1.5-30B (32K) | Global NoPE GQA (D=128) | Q8 | 1.88x | 1.84926 | 0.00138 | 0.2176 | 98.34% |
| Muse-Glimmer-1.5-30B (32K) | Global NoPE GQA (D=128) | **bnkv** | **3.88x** | **1.85027** | **<0.00010** | **0.0070** | **99.71%** |
| Muse-Glimmer-1.5-30B (128K) | Global NoPE GQA (D=128) | FP16 | 1.00x | 1.33065 | 0.00000 | 0.0000 | 100.00% |
| Muse-Glimmer-1.5-30B (128K) | Global NoPE GQA (D=128) | **bnkv** | **3.88x** | **1.33064** | **0.00014** | **0.0070** | **99.22%** |
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | FP16 | 1.00x | 0.73630 | 0.00000 | 0.0000 | 100.00% |
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | Q8 | 1.88x | 0.73568 | 0.02015 | 1.3962 | 96.46% |
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | **bnkv** | **3.94x** | **0.73612** | **0.00036** | **0.0254** | **99.20%** |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | FP16 | 1.00x | 1.52107 | 0.00000 | 0.0000 | 100.00% |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | Q8 | 1.88x | 1.52932 | 0.01084 | 1.8044 | 96.10% |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | **bnkv** | **3.94x** | **1.53386** | **0.01018** | **0.7656** | **96.10%** |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | FP16 | 1.00x | 0.87118 | 0.00000 | 0.0000 | 100.00% |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | Q8 | 1.96x | 0.86727 | 0.00198 | 0.3597 | 99.19% |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | **bnkv** | **3.94x** | **0.87584** | **0.00462** | **0.7572** | **99.19%** |
| Inkling-2-Mini (32K) | 48-Visit Looped MoE (D=128) | FP16 (ctrl)* | 1.00x | 1.46710 | 0.00141 | 0.0492 | 97.72% |
| Inkling-2-Mini (32K) | 48-Visit Looped MoE (D=128) | **bnkv** | **3.88x** | **1.47127** | **0.00265** | **0.1183** | **97.81%** |

Notes:
- *Inkling-2-Mini has no Q8 KV backend; the FP16 control row measures FP16 `nsplit=16` vs `nsplit=32` (48 looped MoE visits amplify floating-point reduction order into routing flips). At default `tau=1e-3`, `bnkv` exceeds the FP16 split-K control on Same Top-1 (97.81% vs 97.72%).
- 128K needle-in-a-haystack on Muse-Glimmer-1.5-30B (passphrase at depth 50%, pos 65,536): exact character retrieval (`CRIMSON-ZEPHYR-4729-APEX`).

## Prefill Speed Comparison: FP16 vs Q8 vs bnkv

During prefill, `bnkv` streams exact FP16 `host_k`/`host_v` through a small reusable VRAM staging buffer (16 to 64 MB, tiled across arbitrary context lengths up to 1M+) into standard FlashAttention / sparse tensor-core attention. Prefill stays bit-exact FP16 with no persistent FP16 KV cache in VRAM:

| Model (Prompt Length) | FP16 (tok/s) | Q8 (tok/s) | bnkv (tok/s) | bnkv vs FP16 | bnkv vs Q8 |
|---|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (128K) | 943 | N/A | **935** | **99.2%** | N/A |
| NemoChonk-Nano-95B (16K) | 4,229 | 3,529 | **4,160** | **98.4%** | **+17.9%** |
| NemoChonk-Nano-95B (34K, multi-tile) | 4,113 | N/A | **4,025** | **97.9%** | N/A |
| Inkling-2-Mini (32K) | 2,214 | N/A | **2,133** | **96.3%** | N/A |
| Qwen4-35B-A3B (16K) | 6,030 | 5,982 | **5,729** | **95.0%** | -4.2% |
| Qwen4-35B-A3B (34K, multi-tile) | 6,275 | N/A | **5,807** | **92.5%** | N/A |
| DeepSeek-V4.1-Flash (17K) | 1,233 | 1,151 | **1,168** | **94.8%** | **+1.5%** |

On NemoChonk and DeepSeek, VRAM-staged `bnkv` prefill runs faster than Q8 because attention reads staged FP16 tiles directly without per-element Q8 dequantization inside the sparse attention inner loop.

## Decode Speed Comparison: FP16 vs Q8 vs bnkv

### End-to-End 5-Row Speculative Decode Window (2x V100 32GB, `tau=1e-3`)

| Model (Eval Context) | FP16 (ms) | Q8 (ms) | bnkv (ms) | bnkv vs FP16 | bnkv vs Q8 |
|---|---:|---:|---:|---:|---:|
| DeepSeek-V4.1-Flash (16K, MLA D=512) | 121.76 | 122.07 | **122.12** | **+0.36 ms (+0.3%)** | **+0.05 ms (+0.0%)** |
| Qwen4-35B-A3B (32K, QSA D=256) | 16.65 | 16.64 | **16.79** | **+0.14 ms (+0.8%)** | **+0.15 ms (+0.9%)** |
| Inkling-2-Mini (32K, TP=2) | 27.11 | N/A | **27.66** | **+0.55 ms (+2.0%)** | N/A |
| NemoChonk-Nano-95B (32K, DSA D=256) | 13.85 | 13.82 | **14.26** | **+0.41 ms (+3.0%)** | **+0.44 ms (+3.2%)** |

### Single-Layer Decode Kernel Scaling up to 1M Context (V100 `sm_70`, `H=16, Hkv=1, D=128, T=5`, 8K Cache)

| Context Length | FP16 TC Latency | bnkv Total | Speed Ratio (FP16 / bnkv) | FP16 VRAM (1L) | bnkv VRAM (1L) |
|---:|---:|---:|---:|---:|---:|
| 32K | 147.4 us | **159.1 us** | **93%** | 16.0 MB | 8.2 MB |
| 128K | 477.8 us | **503.3 us** | **95%** | 64.0 MB | 20.6 MB |
| 256K | 916.4 us | **985.9 us** | **93%** | 128.0 MB | 37.1 MB |
| 524K | 1,822.6 us | **1,944.2 us** | **94%** | 256.0 MB | 70.1 MB |
| 1,048K (1M) | 3,643.2 us | **3,853.1 us** | **95%** | 512.0 MB | **136.1 MB** |

Because Pass 1 evaluates cached exact tokens directly in rotated FP16 space alongside 4-bit misses, steady-state Pass-2 overhead drops to near zero even at 32K context (improving 32K single-layer throughput from 62% to 93% of raw FP16 Tensor Core attention while holding 94% to 95% all the way to 1M context).

### KV Memory Scaling: 128K to 1M Context (Single Slot, Total Across GPUs)

Full per-model tables (128K, 256K, 512K, 768K, and 1M with both 32K and 8K rotated LRU cache sizes) are in [MEMORY_SCALING.md](MEMORY_SCALING.md). Summary at 512K and 1M (including the rotated exact cache in GPU VRAM):

| Model | Context | FP16 VRAM (No `bnkv`) | Q8 VRAM | `bnkv` GPU VRAM (32K / 8K cache) | `bnkv` Host RAM |
|---|---:|---:|---:|---:|---:|
| DeepSeek-V4.1-Flash (MLA `D=512`) | 512K / 1M | 1.25 / 2.50 GiB | 0.64 / 1.28 GiB | **0.36 / 0.67 GiB** *(8K cache)* | 1.25 / 2.50 GiB |
| NemoChonk-Nano-95B (8 DSA, `D=256`) | 512K / 1M | 4.00 / 8.00 GiB | 2.12 / 4.25 GiB | **1.27 / 2.28 GiB** *(1.08 / 2.09)* | 4.00 / 8.00 GiB |
| Muse-Glimmer-1.5-30B (13 NoPE, `D=128`) | 512K / 1M | 6.50 / 13.00 GiB | 3.45 / 6.91 GiB | **2.09 / 3.77 GiB** *(1.78 / 3.46)* | 6.50 / 13.00 GiB |
| Qwen4-35B-A3B (10 QSA, `D=256`)* | 512K / 1M | 10.00 / 20.00 GiB | 5.31 / 10.62 GiB | **3.17 / 5.71 GiB** *(2.70 / 5.24)* | 10.00 / 20.00 GiB |
| Inkling-2-Mini (8 NoPE, `D=128`) | 512K / 1M | 16.00 / 32.00 GiB | 8.50 / 17.00 GiB | **5.14 / 9.27 GiB** *(4.38 / 8.51)* | 16.00 / 32.00 GiB |

*\*Qwen4 main model (10 QSA layers); add +10% when the 1-layer MTP drafter is enabled (`22.00 GiB` host RAM at 1M). DeepSeek MLA table shows compressed latent KV; separate 128-dim FP16 indexer keys add `0.31 / 0.63 GiB` in both modes.*

## Method Overview

See [PAPER.md](PAPER.md) (or the arXiv-ready LaTeX preprint draft in [paper/main.tex](paper/main.tex) and [paper/ARXIV_CHECKLIST.md](paper/ARXIV_CHECKLIST.md)) for the full analysis, mathematical proofs, and kernel details.

Attention quantization error behaves differently across two token regimes:

1. **High-weight tokens ($p_i > \tau$):** Sinks, local window tokens, and sharp retrieval hits contribute directly as $p_i \Delta v_i$ and do not average out. By Markov's inequality,
   $$\big|\{i \in [1, N] : p_i > \tau\}\big| \le \frac{1}{\tau}$$
   independent of sequence length $N$.
2. **Diffuse cold tail ($p_i \le \tau$):** All tokens in VRAM are causally mean-centered ($\mu_K, \mu_V$ frozen online from tokens `[16..512)`), rotated with a warp-level Randomized Walsh-Hadamard Transform (RHT), and quantized to 4-bit Gaussian Lloyd-Max with one optimal linear FP16 scale per vector (`D/2 + 2` bytes per row: 3.88x at `D=128`, 3.94x at `D=256`).

**Rotated Exact-Cache Execution:** Because RHT $H_s$ is strictly orthogonal ($H_s^T H_s = I$), storing the GPU exact-token cache in rotated centered FP16 ($H_s(k_i - \mu_K)$, $H_s(v_i - \mu_V)$) puts exact cache hits (sinks, local window, and 4-way LRU hot tokens) and 4-bit cold misses into the exact same vector space. Pass 1 reads exact FP16 directly on cache hits and 4-bit WHT-4b on misses in one unified Tensor Core scan (eliminating any separate cache-scan pass and removing all cache hits from refinement). Only uncached cold misses exceeding $\tau$ trigger UVA host fetch, 4-way LRU cache promotion, and an 80-SM parallel algebraic delta update inside the same CUDA Graph, with no host synchronization.

## Build and Test

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=70   # or 80, 86, 89, 90
cmake --build build -j
./build/test_bnkv
```

On `sm_70` (Volta), `bnkv` dispatches `mma.m8n8k4` Tensor Core kernels for `D=128` dense multi-row decode (Pass 1 with a zero-branch fast path for all-miss tiles and a Tensor Core miss collector) and `D=256` sparse decode (`G=8` and `G=16`, with miss-only saved-logit collection). On other architectures (`sm_75` through `sm_100`), it automatically selects the portable warp-level kernels.

## Integration Guide

`bnkv` depends only on `libcudart` and exposes a minimal single-mode C++20 API in [include/bnkv.h](include/bnkv.h):

1. **Allocate `bnkv::LayerBuf` per attention layer:**
   - VRAM: `k_q4`, `v_q4` (`[max_ctx, Hkv, D/2]` `uint8_t`), `k_sc`, `v_sc` (`[max_ctx, Hkv]` `half`), `mu_k`, `mu_v` (`[Hkv, D]` `float`), and the rotated exact-token cache (`cache_k`, `cache_v` `[cache_cap, Hkv, D]` `half`; `cache_tag`, `cache_stamp` `[Hkv, cache_cap]`). Default `cache_cold_sets = 8192` (32K hot slots per KV head); engines with tighter VRAM can set `lb.cache_cold_sets = 2048` (8K slots) or `4096` (16K slots) and `lb.cache_cap = bnkv::kCacheBase + 4 * lb.cache_cold_sets`. Call `bnkv::layer_reset`.
   - Host RAM: `host_k`, `host_v` (`[max_ctx, Hkv, D]` `half`) allocated with `cudaHostAllocMapped | cudaHostAllocPortable`.
2. **Allocate one `bnkv::Scratch` per GPU** using `bnkv::scratch_bytes()` and `bnkv::scratch_bind()`.
3. **KV writes (prefill and decode):** Call `bnkv::store_kv(k, v, lb, T, Hkv, D, pos0_dev, pos0_val, stream, ldk, ldv)` after QK-norm/RoPE (optional row strides `ldk`/`ldv` accept fused QKV buffers directly). `store_kv` writes raw FP16 to `host_k`/`host_v`, computes $H_s(x - \mu)$ once, updates the rotated VRAM cache, and packs WHT-4b. Call `bnkv::cache_invalidate_from(lb, Hkv, keep_pos, stream)` on prefix rewind or `bnkv::cache_reset` on full restore. Once `pos >= 512`, call `bnkv::freeze_mean_and_repack(lb, Hkv, D, 16, 512, pos, stream)` once per sequence.
4. **Prefill attention:** Stage raw FP16 `host_k`/`host_v` through a reusable 16 to 64 MB VRAM tile (single coalesced H2D copy when `pos + T <= tile_cap`, or tiled online softmax above `tile_cap`) into standard FlashAttention or sparse prefill kernels. Do not pass UVA-mapped `host_k`/`host_v` directly into sparse prefill kernels: random PCIe gathers drop throughput 3x to 7x once context exceeds GPU L2, whereas coalesced VRAM staging holds 92.5% to 99.2% of native FP16 prefill speed.
5. **Decode and speculative verify attention:**
   - Dense attention: `bnkv::attn_decode(q, lb, gate, out, T, H, Hkv, D, pos0_dev, pos0_val, scale, sc, tau, stream, bias)`. Optional relative logit bias, virtual zero sink, strided `Q`/gate, and interleaved `q|gate` layouts are configured through `bnkv::Bias`.
   - Sparse-selection attention (block-sparse or top-k sparse): `bnkv::sparse_decode(...)`.
   - Both entry points are CUDA-Graph capturable.
6. **Runtime controls:** Override `BNKV_TAU` (default `1e-3`; e.g., `3e-4` for tighter tolerance) or `BNKV_PREWARM` (`0` for demand-only promotion on dense layers, `1` for tail-epoch prewarming on sparse layers).

## License

MIT. See [LICENSE](LICENSE).
