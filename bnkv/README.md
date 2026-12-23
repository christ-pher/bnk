# bnkv

Dual-Regime Exact Attention (DREA) for training-free KV-cache compression with near-zero accuracy loss across dense, GQA, MQA, NoPE, partial-RoPE, looped MoE, block-sparse, and MLA models.

`bnkv` is a standalone, zero-dependency CUDA C++20 static library (`libbnkv.a`) providing two production compression modes under one unified API:

- **`bnkv` (`FMT_Q4_HOST`, default):** Rotated Exact-Cache WHT-4b with pinned FP16 host backing. Compresses KV VRAM by **3.88x to 3.94x** (about 2x smaller than Q8) while keeping high-weight tokens exact via an on-GPU 4-way LRU rotated FP16 cache and rare UVA refinement (`p_coarse > tau`). Best when system RAM is plentiful and maximum VRAM compression is required.
- **`bnkv6` (`FMT_Q6_ZERO_HOST`):** Zero-Host Pure-VRAM WHT-6/6 with 80 exact rotated FP16 sink+local slots (`16` sinks + `64` local ring). Compresses KV VRAM by **2.61x to 2.64x** with **0 bytes of pinned host RAM**, **0 Pass-2 refinement**, and **0 PCIe traffic**. Ideal for RAM-constrained systems (such as servers keeping large MoE weights resident in system RAM) and often faster than native FP16 decode.

Neither mode requires training, calibration datasets, or changes to model weights. Originally developed for [bnk](https://github.com/christ-pher/bnk) on NVIDIA Volta (`sm_70`) GPUs and extracted here for integration into custom or open-source inference engines (vLLM, llama.cpp, SGLang, TensorRT-LLM).

## Overview: FP16 vs Q8 vs bnkv vs bnkv6

All measurements below were collected on 2x NVIDIA Tesla V100 32GB (`sm_70`).

| Metric | FP16 | Q8 (`q8_0`) | bnkv (`FMT_Q4_HOST`) | bnkv6 (`FMT_Q6_ZERO_HOST`) |
|---|---:|---:|---:|---:|
| KV VRAM Compression | 1.00x | 1.88x - 1.96x | **3.88x - 3.94x** | **2.61x - 2.64x** |
| Effective Bits / Value | 16.0 | 8.125 - 8.50 | **4.06 - 4.125** | **6.06 - 6.125** |
| Pinned Host RAM for KV | 0 B | 0 B | 1x FP16 KV | **0 B** |
| End-to-End Decode vs FP16 | 0.0% | -0.2% to +0.3% | +0.3% to +3.0% | **-1.3% to +1.9%** |
| Single-Layer Decode at 32K | 147.6 us | N/A | 160.8 us (92%) | **148.5 us (99%)** |
| Single-Layer Decode at 1M | 3.64 ms (512 MB) | N/A | 3.84 ms (148 MB, 95%) | **3.75 ms (196 MB, 97%)** |
| Mean KL vs FP16 (Muse 32K) | 0.00000 | 0.00138 | **<0.00010** | **0.00157** (Max KL 2.6x < Q8) |
| Mean KL vs FP16 (NemoChonk 32K) | 0.00000 | 0.02015 | **0.00036** | **0.00230** (8.8x < Q8) |
| Mean KL vs FP16 (Inkling 32K) | 0.00000 | N/A | **0.00265** (97.81% Top-1) | **0.00560** (97.55% Top-1) |
| Mean KL vs FP16 (DeepSeek 16K) | 0.00000 | 0.00198 | **0.00380** (99.02% Top-1) | **0.00418** (98.54% Top-1) |
| Mean KL vs FP16 (Qwen4 32K) | 0.00000 | 0.01084 | **0.01018** | **0.01101** (Max KL 5x < Q8) |

```text
KV VRAM Compression at Long Context (higher is better)
  FP16   [########                        ]  1.00x
  Q8     [###############                 ]  1.88x
  bnkv6  [#####################           ]  2.64x  (0 B host RAM)
  bnkv   [################################]  3.94x  (host FP16 backup)

End-to-End 5-Row Decode Latency vs FP16 (2x V100 32GB)
  Qwen4 32K      FP16: 16.65 ms | bnkv: 16.79 ms (+0.8%) | bnkv6: 16.44 ms (-1.3%, faster than FP16)
  Inkling 32K    FP16: 27.11 ms | bnkv: 27.66 ms (+2.0%) | bnkv6: 26.84 ms (-1.0%, faster than FP16)
  NemoChonk 32K  FP16: 13.85 ms | bnkv: 14.26 ms (+3.0%) | bnkv6: 14.11 ms (+1.9%)
  DeepSeek 16K   bnkv: 96.34 ms                          | bnkv6: 95.66 ms (-0.7% vs bnkv)
```

## Accuracy Comparison: FP16 vs Q8 vs bnkv vs bnkv6

End-to-end teacher-forced evaluation against exact FP16 baselines across five architectures (2x V100 32GB):

| Model (Eval Depth) | Attention Design | Format | KV Ratio | Host KV | NLL | Mean KL | Max KL | Same Top-1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (32K) | Global NoPE GQA (D=128) | FP16 | 1.00x | 0 B | 1.85058 | 0.00000 | 0.0000 | 100.00% |
| Muse-Glimmer-1.5-30B (32K) | Global NoPE GQA (D=128) | Q8 | 1.88x | 0 B | 1.84926 | 0.00138 | 0.2176 | 98.34% |
| Muse-Glimmer-1.5-30B (32K) | Global NoPE GQA (D=128) | **bnkv** | **3.88x** | 1x FP16 | **1.85027** | **<0.00010** | **0.0070** | **99.71%** |
| Muse-Glimmer-1.5-30B (32K) | Global NoPE GQA (D=128) | **bnkv6** | **2.61x** | **0 B** | **1.85243** | **0.00157** | **0.0822** | **98.14%** |
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | FP16 | 1.00x | 0 B | 0.73630 | 0.00000 | 0.0000 | 100.00% |
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | Q8 | 1.88x | 0 B | 0.73568 | 0.02015 | 1.3962 | 96.46% |
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | **bnkv** | **3.94x** | 1x FP16 | **0.73612** | **0.00036** | **0.0254** | **99.20%** |
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | **bnkv6** | **2.64x** | **0 B** | **0.73556** | **0.00230** | **0.4936** | **98.67%** |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | FP16 | 1.00x | 0 B | 1.52107 | 0.00000 | 0.0000 | 100.00% |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | Q8 | 1.88x | 0 B | 1.52932 | 0.01084 | 1.8044 | 96.10% |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | **bnkv** | **3.94x** | 1x FP16 | **1.53386** | **0.01018** | **0.7656** | **96.10%** |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | **bnkv6** | **2.64x** | **0 B** | **1.52592** | **0.01101** | **0.3652** | **95.39%** |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | FP16 | 1.00x | 0 B | 0.87118 | 0.00000 | 0.0000 | 100.00% |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | Q8 | 1.96x | 0 B | 0.86727 | 0.00198 | 0.3597 | 99.19% |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | **bnkv** | **3.94x** | 1x FP16 | **0.86959** | **0.00380** | **0.7406** | **99.02%** |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | **bnkv6** | **2.64x** | **0 B** | **0.87600** | **0.00418** | **0.6213** | **98.54%** |
| Inkling-2-Mini (32K) | 48-Visit Looped MoE (D=128) | FP16 (ctrl)* | 1.00x | 0 B | 1.46710 | 0.00141 | 0.0492 | 97.72% |
| Inkling-2-Mini (32K) | 48-Visit Looped MoE (D=128) | **bnkv** | **3.88x** | 1x FP16 | **1.47127** | **0.00265** | **0.1183** | **97.81%** |
| Inkling-2-Mini (32K) | 48-Visit Looped MoE (D=128) | **bnkv6** | **2.61x** | **0 B** | **1.46660** | **0.00560** | **0.3384** | **97.55%** |

Notes:
- *Inkling-2-Mini has no Q8 KV backend; the FP16 control row measures FP16 `nsplit=16` vs `nsplit=32` (48 looped MoE visits amplify floating-point reduction order into routing flips).
- 128K needle-in-a-haystack on Muse-Glimmer-1.5-30B (passphrase at depth 50%, pos 65,536): both `bnkv` and zero-host `bnkv6` produce a 32/32 token-for-token exact match (`CRIMSON-ZEPHYR-4729-APEX`), with `bnkv6` running across 8 pure-VRAM 16K prefill tiles on a single 32GB V100 GPU using 0.64 GiB global KV VRAM and 0 bytes of host RAM.

## Single-Layer Decode Kernel Scaling up to 1M Context

Measured on Tesla V100 (`sm_70`), `H=16, Hkv=1, D=128, T=5`, CUDA Graph replay:

| Context Length | FP16 VRAM | bnkv VRAM | bnkv6 VRAM | FP16 (us) | bnkv (us) | bnkv6 (us) | bnkv6 vs FP16 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | 16.0 MB | 20.4 MB | **6.2 MB** | 147.6 | 160.8 | **148.5** | **0.99x** |
| 128K | 64.0 MB | 32.8 MB | **24.5 MB** | 478.1 | 505.2 | **475.0** | **1.01x** |
| 256K | 128.0 MB | 49.3 MB | **49.0 MB** | 919.0 | 988.5 | **938.2** | **0.98x** |
| 524K | 256.0 MB | **82.3 MB** | 98.0 MB | 1,838.5 | 1,944.3 | **1,869.3** | **0.98x** |
| 1,048K (1M) | 512.0 MB | **148.3 MB** | 196.0 MB | 3,635.6 | 3,838.5 | **3,748.0** | **0.97x** |

Notice that `bnkv6` uses less VRAM than `bnkv` up to 256K (because it keeps only 80 exact sink+local slots instead of a 32K-slot LRU cache), uses 0 bytes of pinned host RAM at every context length, and runs at 97% to 101% of native FP16 Tensor Core speed all the way to 1M tokens.

## Method Overview

See [PAPER.md](PAPER.md), [paper/main.tex](paper/main.tex), and [research/ZERO_HOST_REPORT.md](research/ZERO_HOST_REPORT.md) for the full analysis, mathematical proofs, and ablations.

Attention quantization error behaves differently across two token regimes:

1. **High-weight tokens ($p_i > \tau$):** Sinks, local window tokens, and sharp retrieval hits contribute directly as $p_i \Delta v_i$ and do not average out. By Markov's inequality,
   $$\big|\{i \in [1, N] : p_i > \tau\}\big| \le \frac{1}{\tau}$$
   independent of sequence length $N$.
2. **Diffuse cold tail ($p_i \le \tau$):** All tokens in VRAM are causally mean-centered ($\mu_K, \mu_V$ frozen online from tokens `[16..512)`), rotated with a warp-level orthonormal Randomized Walsh-Hadamard Transform (RHT), and quantized using Gaussian Lloyd-Max centroids with one optimal linear FP16 scale per vector:
   - **`FMT_Q4_HOST` (`bnkv`):** 4-bit (16-level Lloyd-Max, `D/2 + 2` B/row) + 4-way LRU rotated exact FP16 cache + UVA pinned host FP16 refinement for rare cold misses exceeding $\tau$.
   - **`FMT_Q6_ZERO_HOST` (`bnkv6`):** 6-bit (64-level Lloyd-Max, MSE = `0.000673`, `3*D/4 + 2` B/row split into `q4` + `qh`) + 80 exact rotated FP16 sink+local slots (`16` sinks + `64` local ring). The 14.3x lower quantization variance of centered RHT 6-bit Lloyd-Max eliminates Pass-2 refinement and host RAM completely.

## Build and Test

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=70   # or 80, 86, 89, 90
cmake --build build -j
./build/test_bnkv
```

On `sm_70` (Volta), `bnkv` dispatches `mma.m8n8k4` Tensor Core kernels for `D=128` dense multi-row decode and `D=256` sparse decode (`G=8` and `G=16`). On other architectures (`sm_75` through `sm_100`), it selects the portable warp-level kernels automatically.

## Integration Guide

`bnkv` depends only on `libcudart` and exposes a minimal C++20 API in [include/bnkv.h](include/bnkv.h):

1. **Choose a mode and allocate `bnkv::LayerBuf` per attention layer:**
   - **`FMT_Q4_HOST` (`bnkv`):** Allocate `k_q4`/`v_q4` (`[max_ctx, Hkv, D/2]`), `k_sc`/`v_sc` (`[max_ctx, Hkv]`), `mu_k`/`mu_v` (`[Hkv, D]`), rotated exact cache (`cache_cap = kCacheBase + 4 * cache_cold_sets`), and mapped pinned `host_k`/`host_v` (`[max_ctx, Hkv, D]` `half`).
   - **`FMT_Q6_ZERO_HOST` (`bnkv6`):** Set `lb.format = bnkv::FMT_Q6_ZERO_HOST`, `lb.cache_cap = bnkv::kCacheZeroHostCap` (80), `lb.cache_cold_sets = 0`, `lb.host_k = nullptr`, `lb.host_v = nullptr`. Allocate `k_q4`/`v_q4` (`D/2` B), `k_qh`/`v_qh` (`D/4` B), `k_sc`/`v_sc`, `mu_k`/`mu_v`, and the 80-slot `cache_k`/`cache_v`/`cache_tag`/`cache_stamp`. Call `bnkv::layer_reset`.
2. **Allocate one `bnkv::Scratch` per GPU** using `bnkv::scratch_bytes(..., zero_host)` and `bnkv::scratch_bind(..., zero_host)` (`zero_host = true` shrinks scratch by ~70%).
3. **KV writes (prefill and decode):** Call `bnkv::store_kv(k, v, lb, T, Hkv, D, pos0_dev, pos0_val, stream, ldk, ldv)` after QK-norm/RoPE. Once `pos >= 512`, call `bnkv::freeze_mean_and_repack(lb, Hkv, D, 16, 512, pos, stream)` once per sequence (purely in VRAM for `FMT_Q6_ZERO_HOST`).
4. **Prefill attention:** Stage FP16 KV tiles into a small reusable VRAM buffer (16 to 64 MB) for FlashAttention or sparse prefill kernels:
   - In `FMT_Q4_HOST`, stream coalesced H2D tiles from `host_k`/`host_v`.
   - In `FMT_Q6_ZERO_HOST`, call `bnkv::dequant_to_f16(lb, Hkv, D, k0, kn, stage_k, stage_v, stream)` to reconstruct FP16 tiles directly in VRAM at HBM bandwidth.
5. **Decode and speculative verify attention:**
   - Dense attention: `bnkv::attn_decode(q, lb, gate, out, T, H, Hkv, D, pos0_dev, pos0_val, scale, sc, tau, stream, bias)`.
   - Sparse-selection attention: `bnkv::sparse_decode(...)`.
   - Both entry points are CUDA-Graph capturable in both modes.

## License

MIT. See [LICENSE](LICENSE).
