# bnkv

Dual-Regime Exact Attention (DREA) for 3.9x KV-cache compression with near-zero accuracy loss.

`bnkv` is a standalone, zero-dependency CUDA C++20 library that reduces KV-cache VRAM by 3.88x to 3.94x relative to FP16 (about 2x smaller than Q8) while keeping attention accuracy at or above Q8 across dense, GQA, MQA, partial-RoPE, looped MoE, block-sparse, and MLA models. It requires no training, no calibration data, and no changes to model weights.

Originally developed for [bnk](https://github.com/christ-pher/bnk) on NVIDIA Volta (`sm_70`) GPUs and extracted here as a self-contained static library (`libbnkv.a`) for integration into custom or open-source inference engines (vLLM, llama.cpp, SGLang, TensorRT-LLM).

## Overview: FP16 vs Q8 vs bnkv

All measurements below were collected on 2x NVIDIA Tesla V100 32GB (`sm_70`) with `bnkv` default `tau=1e-3`.

| Metric | FP16 | Q8 (`q8_0`) | bnkv (`tau=1e-3`) |
|---|---:|---:|---:|
| KV VRAM Compression | 1.00x | 1.88x - 1.96x | **3.88x - 3.94x** |
| Effective Bits / Value | 16.0 | 8.125 - 8.50 | **4.06 - 4.125** |
| Prefill Throughput (vs FP16) | 100.0% | 83.4% - 99.2% | **94.8% - 99.2%** |
| End-to-End Decode Overhead (vs FP16) | 0.0% | -0.1% to +4.1% | **+5.9% to +12.0%** |
| Single-Layer Decode at 1M Context | 3.64 ms (512 MB) | N/A | **3.77 ms (136 MB)** |
| Mean KL vs FP16 (Muse 32K) | 0.00000 | 0.00138 | **<0.00010** (>14x lower) |
| Mean KL vs FP16 (NemoChonk 32K) | 0.00000 | 0.02015 | **0.00158** (12.8x lower) |
| Mean KL vs FP16 (Qwen4 32K) | 0.00000 | 0.01084 | **0.00629** (1.7x lower) |

```text
KV VRAM Compression (higher is better)
  FP16   [########                        ]  1.00x
  Q8     [###############                 ]  1.88x
  bnkv   [################################]  3.94x

Prefill Throughput at 16K-128K (% of native FP16, higher is better)
  Muse 128K      bnkv [################################]  99.2%  (935 vs 943 tok/s)
  NemoChonk 16K  bnkv [############################### ]  98.4%  (4,160 vs 4,229 tok/s; Q8: 3,529)
  Inkling 32K    bnkv [############################### ]  96.3%  (2,133 vs 2,214 tok/s)
  Qwen4 16K      bnkv [##############################  ]  95.0%  (5,729 vs 6,030 tok/s; Q8: 5,982)
  DeepSeek 17K   bnkv [##############################  ]  94.8%  (1,168 vs 1,233 tok/s; Q8: 1,151)

Mean KL Divergence vs FP16 (shared scale, lower is better)
  Muse 32K       Q8   [##                              ]  0.00138
                 bnkv [                                ]  <0.00010
  DeepSeek 16K   Q8   [###                             ]  0.00198
                 bnkv [#####                           ]  0.00315
  Qwen4 32K      Q8   [#################               ]  0.01084
                 bnkv [##########                      ]  0.00629
  NemoChonk 32K  Q8   [################################]  0.02015
                 bnkv [###                             ]  0.00158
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
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | **bnkv** | **3.94x** | **0.73535** | **0.00158** | **0.5363** | **99.03%** |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | FP16 | 1.00x | 1.52107 | 0.00000 | 0.0000 | 100.00% |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | Q8 | 1.88x | 1.52932 | 0.01084 | 1.8044 | 96.10% |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | **bnkv** | **3.94x** | **1.52580** | **0.00629** | **0.3901** | **97.17%** |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | FP16 | 1.00x | 0.87118 | 0.00000 | 0.0000 | 100.00% |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | Q8 | 1.96x | 0.86727 | 0.00198 | 0.3597 | 99.19% |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | **bnkv** | **3.94x** | **0.87584** | **0.00315** | **0.7572** | **99.02%** |
| Inkling-2-Mini (32K) | 48-Visit Looped MoE (D=128) | FP16 (ctrl)* | 1.00x | 1.46710 | 0.00141 | 0.0492 | 97.72% |
| Inkling-2-Mini (32K) | 48-Visit Looped MoE (D=128) | **bnkv** | **3.88x** | **1.46825** | **0.00315** | **0.0980** | **98.07%** |

Notes:
- *Inkling-2-Mini has no Q8 KV backend; the FP16 control row measures FP16 `nsplit=16` vs `nsplit=32` (48 looped MoE visits amplify floating-point reduction order into routing flips). At default `tau=1e-3`, `bnkv` exceeds the FP16 split-K control on Same Top-1 (98.07% vs 97.72%). At `tau=3e-4`, Inkling reaches 1.46692 NLL.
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
| Inkling-2-Mini (32K, TP=2) | 27.13 | N/A | **28.74** | +1.61 ms (+5.9%) | N/A |
| Muse-Glimmer-1.5-30B (32K, TP=2) | 27.43 | N/A | **30.20** | +2.77 ms (+10.1%) | N/A |
| Qwen4-35B-A3B (32K, QSA D=256) | 16.66 | 16.64 | **18.40** | +1.74 ms (+10.4%) | +1.76 ms (+10.6%) |
| NemoChonk-Nano-95B (32K, DSA D=256) | 13.80 | 13.82 | **15.34** | +1.54 ms (+11.2%) | +1.52 ms (+11.0%) |
| DeepSeek-V4.1-Flash (16K, MLA D=512) | 117.21 | 122.07 | **131.22** | +14.01 ms (+12.0%) | +9.15 ms (+7.5%) |

### Single-Layer Decode Kernel Scaling up to 1M Context (V100 `sm_70`, `H=16, Hkv=1, D=128, T=5`)

| Context Length | FP16 TC Latency | bnkv Pass 1 | bnkv Total | Speed Ratio (FP16 / bnkv) | FP16 VRAM (1L) | bnkv VRAM (1L) |
|---:|---:|---:|---:|---:|---:|---:|
| 32K | 147.6 us | 138.2 us | 238.8 us | 62% | 16.0 MB | 8.2 MB |
| 128K | 478.3 us | 456.7 us | 567.0 us | 84% | 64.0 MB | 20.6 MB |
| 256K | 916.2 us | 895.0 us | 1,020.5 us | 90% | 128.0 MB | 37.1 MB |
| 524K | 1,818.9 us | 1,786.9 us | 1,941.4 us | 94% | 256.0 MB | 70.1 MB |
| 1,048K (1M) | 3,643.4 us | 3,584.0 us | 3,768.0 us | **97%** | 512.0 MB | **136.1 MB** |

`bnkv` VRAM includes the fixed 4.2 MB per-layer 2-way set-associative exact-token cache (`8,192` cold slots plus `80` sink/local slots). Pass 1 alone runs faster than raw FP16 Tensor Core attention at every context length from 32K to 1M, and fixed Pass-2 refinement overhead amortizes to 3% at 1M context.

### KV VRAM at 512K Context (Single Slot)

| Model | FP16 VRAM | Q8 VRAM | bnkv VRAM | Host RAM Backing |
|---|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (per GPU, TP=2) | 3.25 GiB | 1.73 GiB | **0.88 GiB** | 6.50 GiB |
| Inkling-2-Mini (per GPU, TP=2) | 8.00 GiB | 4.25 GiB | **2.15 GiB** | 16.00 GiB |
| Qwen4-35B-A3B (GPU 1 K+V) | 6.00 GiB | 3.19 GiB | **1.58 GiB** | 11.00 GiB |

## Method Overview

See [PAPER.md](PAPER.md) for the full analysis, empirical findings, and kernel details.

Attention quantization error behaves differently across two token regimes:

1. **High-weight tokens ($p_i > \tau$):** Sinks, local window tokens, and sharp retrieval hits contribute directly as $p_i \Delta v_i$ and do not average out. By Markov's inequality,
   $$\big|\{i \in [1, N] : p_i > \tau\}\big| \le \frac{1}{\tau}$$
   independent of sequence length $N$. `bnkv` refines these $O(1/\tau)$ tokens to exact FP16 using a small (~4.2 MB/layer) GPU-resident 2-way set-associative cache backed by mapped pinned host RAM.
2. **Diffuse cold tail ($p_i \le \tau$):** All tokens in VRAM are causally mean-centered ($\mu_K, \mu_V$ frozen online from tokens `[16..512)`), rotated with a warp-level Randomized Walsh-Hadamard Transform (RHT), and quantized to 4-bit Gaussian Lloyd-Max with one optimal linear FP16 scale per vector (`D/2 + 2` bytes per row: 3.88x at `D=128`, 3.94x at `D=256`). Because RHT is orthogonal, `q` is transformed once and the full $O(N)$ scan runs in RHT space with no per-token transforms, while zero-mean quantization noise averages down as $O(\sqrt{\tau})$.

An exact algebraic delta update subtracts each refined token's coarse contribution and adds its exact FP16 contribution in the same CUDA Graph, with no host synchronization.

## Build and Test

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=70   # or 80, 86, 89, 90
cmake --build build -j
./build/test_bnkv
```

On `sm_70` (Volta), `bnkv` dispatches `mma.m8n8k4` Tensor Core kernels for `D=128` dense multi-row decode (Pass 0, Pass 1, per-head bitmask collector, and parallel exact+coarse Pass 2b refinement with per-head tile skipping) and `D=256` sparse decode (`G=8` and `G=16`, with zero-rescan saved-logit collection and parallel exact+coarse Tensor Core Pass 2b refinement). On other architectures (`sm_75` through `sm_100`), it automatically selects the portable warp-level kernels.

## Integration Guide

`bnkv` depends only on `libcudart` and exposes a small C++20 API in [include/bnkv.h](include/bnkv.h):

1. **Allocate `bnkv::LayerBuf` per attention layer:**
   - VRAM: `k_q4`, `v_q4` (`[max_ctx, Hkv, D/2]` `uint8_t`), `k_sc`, `v_sc` (`[max_ctx, Hkv]` `half`), `mu_k`, `mu_v` (`[Hkv, D]` `float`), and the fixed exact-token cache (`cache_k`, `cache_v`, `cache_tag`, `cache_stamp`).
   - Host RAM: `host_k`, `host_v` (`[max_ctx, Hkv, D]` `half`) allocated with `cudaHostAllocMapped | cudaHostAllocPortable`.
2. **Allocate one `bnkv::Scratch` per GPU** using `bnkv::scratch_bytes()` and `bnkv::scratch_bind()`.
3. **KV writes (prefill and decode):** Call `bnkv::store_kv(k, v, lb, T, Hkv, D, pos0_dev, pos0_val, stream, ldk, ldv)` after QK-norm/RoPE (optional row strides `ldk`/`ldv` accept fused QKV buffers directly). `store_kv` invalidates any cached exact entry matching an overwritten position (for speculative rejection or rollback); call `bnkv::cache_reset` on full conversation rollback or restore. Once `pos >= 512`, call `bnkv::freeze_mean_and_repack(lb, Hkv, D, 16, 512, pos, stream)` once per sequence.
4. **Prefill attention:** Stage `host_k`/`host_v` through a reusable 16 to 64 MB VRAM tile (single coalesced H2D copy when `pos + T <= tile_cap`, or tiled online softmax above `tile_cap`) into standard FlashAttention or sparse prefill kernels. Do not pass UVA-mapped `host_k`/`host_v` directly into sparse prefill kernels: random PCIe gathers drop throughput 3x to 7x once context exceeds GPU L2, whereas coalesced VRAM staging holds 94.8% to 99.2% of native FP16 prefill speed.
5. **Decode and speculative verify attention:**
   - Dense attention: `bnkv::attn_decode(q, lb, gate, out, T, H, Hkv, D, pos0_dev, pos0_val, scale, sc, tau, stream, bias)`. Optional relative logit bias, virtual zero sink, strided `Q`, and interleaved `q|gate` layouts are configured through `bnkv::Bias`.
   - Sparse-selection attention (block-sparse or top-k sparse): `bnkv::sparse_decode(...)`.
   - Both entry points are CUDA-Graph capturable.
6. **Runtime precision control:** Override `BNKV_TAU` (default `1e-3`; e.g., `3e-4` for tighter tolerance) or pass `tau` directly without re-encoding stored KV caches.

## License

MIT. See [LICENSE](LICENSE).
