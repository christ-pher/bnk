# bnkv

Dual-Regime Exact Attention (DREA) and Direct $E_8$ Lattice + Sparse Outlier Overflow (E8-DSO) for training-free KV-cache compression across dense, GQA, MQA, NoPE, partial-RoPE, looped MoE, block-sparse, and MLA models.

`bnkv` is a standalone, zero-dependency CUDA C++20 static library (`libbnkv.a`) providing three production compression modes under one unified API:

- **`bnkv` (`FMT_Q4_HOST`, default):** Host-backed Dual-Regime Exact Attention (WHT-4/4 + 4-way rotated FP16 LRU GPU cache + mapped pinned FP16 host archive). Compresses KV VRAM by **3.88x to 3.94x** (about 2x smaller than Q8) while keeping high-weight tokens exact via an on-GPU rotated FP16 cache and rare UVA refinement (`p_coarse > tau`). Best when system RAM is plentiful and maximum VRAM compression is required.
- **`bnkv6` (`FMT_E8_64`):** High-Precision Zero-Host **E8-DSO 6+4** (symmetric `K64(4)/V64(4)`, 35.03 dB SNR on both K and V, RoPE-safe Cauchy-Schwarz `DiagBW`, 80 exact rotated FP16 sink+local slots). Compresses KV VRAM by **2.51x to 2.53x** with **0 bytes of pinned host RAM**, **0 Pass-2 refinement**, and **0 PCIe traffic**. Achieves 4.1x lower MSE than scalar 6-bit Lloyd-Max and beats Q8 by up to 10.2x on Mean KL.
- **`bnkv5` (`FMT_E8_4532`):** High-Compression Zero-Host **E8-DSO 45/32** (asymmetric `K45(4)` 31.95 dB mixed-radix base-45 + `V32(4)` 28.98 dB 5-bit direct $E_8$, RoPE-safe `DiagBW`, 80 exact sink+local slots). Compresses KV VRAM by **2.84x to 2.88x** (2.75x on DeepSeek MLA `E8-45`) with **0 bytes of pinned host RAM**, **0 Pass-2 refinement**, and **0 PCIe traffic**. Cuts KV VRAM by 33% to 35% versus Q8 while beating Q8 on Max KL across all tested models.

None of the three modes requires training, calibration datasets, or changes to model weights. Originally developed for [bnk](https://github.com/christ-pher/bnk) on NVIDIA Volta (`sm_70`) GPUs and extracted here for integration into custom or open-source inference engines (vLLM, llama.cpp, SGLang, TensorRT-LLM).

## Overview: FP16 vs Q8 vs bnkv vs bnkv6 vs bnkv5

All measurements below were collected on 2x NVIDIA Tesla V100 32GB (`sm_70`).

| Metric | FP16 | Q8 (`q8_0`) | bnkv (`FMT_Q4_HOST`) | bnkv6 (`FMT_E8_64`) | bnkv5 (`FMT_E8_4532`) |
|---|---:|---:|---:|---:|---:|
| KV VRAM Compression | 1.00x | 1.88x - 1.96x | **3.88x - 3.94x** | **2.51x - 2.53x** | **2.75x - 2.88x** |
| Effective Bits / Value | 16.0 | 8.125 - 8.50 | **4.06 - 4.125** | **6.31 - 6.375** | **5.56 - 5.81** |
| Pinned Host RAM for KV | 0 B | 0 B | 1x FP16 KV | **0 B** | **0 B** |
| End-to-End Decode vs FP16 | 0.0% | -0.2% to +0.3% | +0.3% to +3.2% | +1.6% to +6.1% | +1.7% to +6.4% |
| Mean KL vs FP16 (Muse 32K) | 0.00000 | 0.00138 | **<0.00010** | **0.00060** (2.3x < Q8) | **0.00109** (1.3x < Q8) |
| Mean KL vs FP16 (NemoChonk 32K) | 0.00000 | 0.02015 | **0.00103** | **0.00197** (10.2x < Q8) | **0.00283** (7.1x < Q8) |
| Mean KL vs FP16 (Inkling 32K) | 0.00000 | N/A | **0.00235** (97.63% Top-1) | **0.00370** (Max KL < bnkv) | **0.00425** (Max KL < bnkv) |
| Mean KL vs FP16 (Qwen4 32K) | 0.00000 | 0.01084 | **0.00602** | **0.00960** (BW=0) / 0.01161 | **0.01128** (Max KL 8.6x < Q8) |
| Mean KL vs FP16 (DeepSeek 16K) | 0.00000 | 0.00198 | **0.00349** (99.02% Top-1) | **0.00482** (99.02% Top-1) | **0.00361** (99.19% Top-1) |

```text
KV VRAM Compression at Long Context (higher is better)
  FP16   [########                        ]  1.00x
  Q8     [###############                 ]  1.88x
  bnkv6  [####################            ]  2.53x  (0 B host RAM, 35.03 dB E8-64/64)
  bnkv5  [#######################         ]  2.88x  (0 B host RAM, E8-45/32)
  bnkv   [################################]  3.94x  (host FP16 backup + 4-way LRU)

End-to-End 5-Row Decode Latency (2x V100 32GB)
  Qwen4 32K      FP16: 16.65 ms | bnkv: 16.70 ms (+0.3%) | bnkv6: 16.91 ms (+1.6%) | bnkv5: 16.93 ms (+1.7%)
  Inkling 32K    FP16: 27.11 ms | bnkv: 27.70 ms (+2.2%) | bnkv6: 28.70 ms (+5.9%) | bnkv5: 28.70 ms (+5.9%)
  NemoChonk 32K  FP16: 13.85 ms | bnkv: 14.30 ms (+3.2%) | bnkv6: 14.70 ms (+6.1%) | bnkv5: 14.60 ms (+5.4%)
  DeepSeek 16K   FP16: 116.8 ms | bnkv: 127.0 ms         | bnkv6: 97.0 ms          | bnkv5: 124.2 ms
```

## Accuracy Comparison: FP16 vs Q8 vs bnkv vs bnkv6 vs bnkv5

End-to-end teacher-forced evaluation against exact FP16 baselines across five architectures (2x V100 32GB):

| Model (Eval Depth) | Attention Design | Format | KV Ratio | Host KV | Mean KL | Max KL | Same Top-1 |
|---|---|---|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (32K) | Global NoPE GQA (D=128) | FP16 | 1.00x | 0 B | 0.00000 | 0.0000 | 100.00% |
| Muse-Glimmer-1.5-30B (32K) | Global NoPE GQA (D=128) | Q8 | 1.88x | 0 B | 0.00138 | 0.2176 | 98.34% |
| Muse-Glimmer-1.5-30B (32K) | Global NoPE GQA (D=128) | **bnkv** | **3.88x** | 1x FP16 | **<0.00010** | **0.0070** | **99.71%** |
| Muse-Glimmer-1.5-30B (32K) | Global NoPE GQA (D=128) | **bnkv6** | **2.51x** | **0 B** | **0.00060** | **0.0460** | **99.41%** |
| Muse-Glimmer-1.5-30B (32K) | Global NoPE GQA (D=128) | **bnkv5** | **2.84x** | **0 B** | **0.00109** | **0.0710** | **98.63%** |
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | FP16 | 1.00x | 0 B | 0.00000 | 0.0000 | 100.00% |
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | Q8 | 1.88x | 0 B | 0.02015 | 1.3962 | 96.46% |
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | **bnkv** | **3.94x** | 1x FP16 | **0.00103** | **0.5450** | **99.56%** |
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | **bnkv6** | **2.53x** | **0 B** | **0.00197** | **0.9460** | **98.85%** |
| NemoChonk-Nano-95B (32K) | Hybrid GDP + MQA DSA (D=256) | **bnkv5** | **2.88x** | **0 B** | **0.00283** | **1.0170** | **98.94%** |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | FP16 | 1.00x | 0 B | 0.00000 | 0.0000 | 100.00% |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | Q8 | 1.88x | 0 B | 0.01084 | 1.8044 | 96.10% |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | **bnkv** | **3.94x** | 1x FP16 | **0.00602** | **0.2100** | **97.79%** |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | **bnkv6** | **2.53x** | **0 B** | **0.00960*** | **0.2880*** | **96.55%** |
| Qwen4-35B-A3B (32K) | Hybrid DeltaNet + QSA (D=256) | **bnkv5** | **2.88x** | **0 B** | **0.01128** | **0.2099** | **95.93%** |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | FP16 | 1.00x | 0 B | 0.00000 | 0.0000 | 100.00% |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | Q8 | 1.96x | 0 B | 0.00198 | 0.3597 | 99.19% |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | **bnkv** | **3.94x** | 1x FP16 | **0.00349** | **0.5519** | **99.02%** |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | **bnkv6** | **2.53x** | **0 B** | **0.00482** | **1.2656** | **99.02%** |
| DeepSeek-V4.1-Flash (16K) | MLA Compressed Latent (D=512) | **bnkv5** | **2.75x** | **0 B** | **0.00361** | **0.3091** | **99.19%** |
| Inkling-2-Mini (32K) | 48-Visit Looped MoE (D=128) | FP16 (ctrl)** | 1.00x | 0 B | 0.00141 | 0.0492 | 97.72% |
| Inkling-2-Mini (32K) | 48-Visit Looped MoE (D=128) | **bnkv** | **3.88x** | 1x FP16 | **0.00235** | **0.1420** | **97.63%** |
| Inkling-2-Mini (32K) | 48-Visit Looped MoE (D=128) | **bnkv6** | **2.51x** | **0 B** | **0.00370** | **0.1150** | **97.46%** |
| Inkling-2-Mini (32K) | 48-Visit Looped MoE (D=128) | **bnkv5** | **2.84x** | **0 B** | **0.00425** | **0.1330** | **97.55%** |

Notes:
- *Qwen4 `bnkv6`: `0.00960` Mean KL / `0.288` Max KL (`96.10%` Top-1) with uniform weighting (`BNKV_BW_MODE=0`), and `0.01161` Mean KL / `96.55%` Top-1 with RoPE-safe `DiagBW` (`BNKV_BW_MODE=3`, 1 MoE router-flip outlier).
- **Inkling-2-Mini has no Q8 KV backend; the FP16 control row measures FP16 `nsplit=16` vs `nsplit=32` (48 looped MoE visits amplify floating-point reduction order into routing flips).
- 128K unpinned cold needle-in-a-haystack on Muse-Glimmer-1.5-30B (passphrase at depth 50%, pos 65,536, `cache_cold_sets = 0`, 0 B host RAM): `bnkv`, `bnkv6`, and `bnkv5` all produce a 32/32 token-for-token exact match (`CRIMSON-ZEPHYR-4729-APEX`).

## Single-Layer Decode Kernel Scaling up to 1M Context

Measured on Tesla V100 (`sm_70`), `H=16, Hkv=1, D=128, T=5`, CUDA Graph replay:

| Context Length | FP16 VRAM | bnkv VRAM | bnkv6 VRAM | bnkv5 VRAM | FP16 (us) | bnkv (us) | bnkv6 (us) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | 16.0 MB | 20.4 MB | **6.4 MB** | **5.6 MB** | 155.4 | 168.8 | 210.9 |
| 128K | 64.0 MB | 32.8 MB | **25.5 MB** | **22.5 MB** | 492.6 | 514.5 | 682.7 |
| 256K | 128.0 MB | 49.3 MB | **51.0 MB** | **45.0 MB** | 925.9 | 980.5 | 1,338.2 |
| 524K | 256.0 MB | **82.3 MB** | 102.0 MB | 90.0 MB | 1,815.4 | 1,949.9 | 2,649.4 |
| 1,048K (1M) | 512.0 MB | **148.3 MB** | 204.0 MB | 180.0 MB | 3,625.5 | 3,871.4 | 5,246.4 |

Notice that zero-host `bnkv5` uses less VRAM than `bnkv` up to 256K (because it keeps only 80 exact sink+local slots instead of a 32K-slot LRU cache) and uses 0 bytes of pinned host RAM at every context length. In full end-to-end models, MLP and MoE compute dominate decode latency, so the extra ALU cost of branchless $E_8$ unpacking adds only +1.6% to +6.1% end-to-end versus FP16.

## Method Overview

See [PAPER.md](PAPER.md) and [paper/main.tex](paper/main.tex) for the full analysis, mathematical proofs, and ablations.

Attention quantization error behaves differently across two token regimes:

1. **High-weight tokens ($p_i > \tau$):** Sinks, local window tokens, and sharp retrieval hits contribute directly as $p_i \Delta v_i$ and do not average out. By Markov's inequality,
   $$\big|\{i \in [1, N] : p_i > \tau\}\big| \le \frac{1}{\tau}$$
   independent of sequence length $N$.
2. **Diffuse cold tail ($p_i \le \tau$):** All tokens in VRAM are causally mean-centered ($\mu_K, \mu_V$ frozen online from tokens `[16..512)`), optionally weighted by RoPE-safe Cauchy-Schwarz `DiagBW` in zero-host modes, rotated with a warp-level orthonormal Randomized Walsh-Hadamard Transform (RHT), and quantized in RHT space:
   - **`FMT_Q4_HOST` (`bnkv`):** 4-bit (16-level Gaussian Lloyd-Max, `D/2 + 2` B/row) + 4-way LRU rotated exact FP16 cache + UVA pinned host FP16 refinement for rare cold misses exceeding $\tau$.
   - **`FMT_E8_64` (`bnkv6`, E8-DSO 6+4):** 8-dimensional $E_8$ lattice quantization (`D8` union `D8 + 1/2`) with coset parity folded into `u[7]` LSB at zero bit cost, 6-bit direct code + 4 sparse outlier overflow indices per 128 values (`9*D/32` B in `qh`), and 80 exact rotated FP16 sink+local slots. Achieves **35.03 dB SNR** (4.1x lower MSE than scalar 6-bit Lloyd-Max) with zero LUTs, zero shared-memory tables, and single-instruction `__vcmpeq4` overflow fast-skip.
   - **`FMT_E8_4532` (`bnkv5`, E8-DSO 45/32):** Asymmetric high-compression profile pairing `E8-45(4)` on keys (`31.95 dB` via mixed-radix base-45 packing of 4 coordinates into 22 bits, `7*D/32` B in `qh`, decoded with one 64-bit reciprocal multiply `0x05b05b06ull`) with `E8-32(4)` on values (`28.98 dB`, 5-bit direct + 4 sparse overflows, `5*D/32` B in `qh`), plus 80 exact sink+local slots.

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
   - **`FMT_E8_64` (`bnkv6`) or `FMT_E8_4532` (`bnkv5`):** Set `lb.format = bnkv::FMT_E8_64` (or `bnkv::FMT_E8_4532`), `lb.cache_cap = bnkv::kCacheZeroHostCap` (80), `lb.cache_cold_sets = 0`, `lb.host_k = nullptr`, `lb.host_v = nullptr`. Allocate `k_q4`/`v_q4` (`D/2` B), `k_qh` (`e8_mode_qh_bytes(k_mode, D)` B), `v_qh` (`e8_mode_qh_bytes(v_mode, D)` B), `k_sc`/`v_sc`, `mu_k`/`mu_v`, optional `bw_k`/`bw_v` (`[Hkv, D]` float), and the 80-slot `cache_k`/`cache_v`/`cache_tag`/`cache_stamp`. Call `bnkv::layer_reset`.
2. **Allocate one `bnkv::Scratch` per GPU** using `bnkv::scratch_bytes(..., zero_host)` and `bnkv::scratch_bind(..., zero_host)` (`zero_host = true` shrinks scratch by ~70%).
3. **Online calibration and KV writes:**
   - For zero-host modes on chunk 0 (`pos0 == 0` and `n_tok >= 512`), call `bnkv::freeze_from_f32(q, k, v, lb, H, Hkv, D, 16, 512, stream, ldq, ldk, ldv, n_rot)` *before* `bnkv::store_kv` to calibrate exact FP32 means and RoPE-safe `DiagBW` without double-quantizing chunk 0.
   - Call `bnkv::store_kv(k, v, lb, T, Hkv, D, pos0_dev, pos0_val, stream, ldk, ldv)` after QK-norm/RoPE. If chunk 0 was shorter than 512 tokens, call `bnkv::freeze_mean_and_repack(lb, Hkv, D, 16, 512, pos, stream)` once `pos >= 512`.
4. **Prefill attention:** Stage FP16 KV tiles into a small reusable VRAM buffer (16 to 64 MB) for FlashAttention or sparse prefill kernels:
   - In `FMT_Q4_HOST`, stream coalesced H2D tiles from `host_k`/`host_v`.
   - In zero-host modes (`FMT_E8_64`, `FMT_E8_4532`), set `lb.pf_k/pf_v/pf_pos0/pf_n` for exact current-chunk bypass and call `bnkv::dequant_to_f16(lb, Hkv, D, k0, kn, stage_k, stage_v, stream)` to reconstruct past FP16 tiles directly in VRAM at HBM bandwidth.
5. **Decode and speculative verify attention:**
   - Dense attention: `bnkv::attn_decode(q, lb, gate, out, T, H, Hkv, D, pos0_dev, pos0_val, scale, sc, tau, stream, bias)`.
   - Sparse-selection attention: `bnkv::sparse_decode(...)`.
   - Both entry points are CUDA-Graph capturable in all three modes.

## License

MIT. See [LICENSE](LICENSE).
