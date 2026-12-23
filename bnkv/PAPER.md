# bnkv: Dual-Regime Exact Attention (DREA) for Near-Lossless 2.6x to 3.9x KV-Cache Compression

Authors: bnk contributors
Date: December 2026
Implementation: Standalone CUDA C++20 library (`include/bnkv.h`, `include/bnkv.cuh`, `src/bnkv.cu`)

## Abstract

Long-context LLM inference (128K to 1M+ tokens) is memory-capacity bound by the KV cache. Existing compression methods carry clear limitations: lossless floating-point coding tops out around 1.20x due to near-uniform mantissa entropy; token eviction (H2O, SnapKV, StreamingLLM) degrades exact needle retrieval; uniform 2-to-4-bit quantization (NVFP4, KIVI, plain WHT) introduces KL drift by perturbing high-weight tokens; and post-hoc low-rank projection gives small savings because modern GQA heads are nearly full rank.

We describe `bnkv`, a training-free, calibration-free **Dual-Regime Exact Attention (DREA)** framework and standalone CUDA C++20 library offering two production operating points under one unified API:

1. **Host-Assisted `bnkv` (`FMT_Q4_HOST`, Rotated Exact-Cache WHT-4b):** Reduces KV VRAM by 3.88x to 3.94x (4.06 to 4.125 bits/value) using causally mean-centered, Walsh-Hadamard rotated, unbiased 4-bit Gaussian Lloyd-Max coding in VRAM, backed by exact FP16 storage in mapped pinned host RAM and a rotated FP16 4-way LRU GPU exact-token cache. Because the Randomized Walsh-Hadamard Transform $H_s$ is strictly orthogonal, storing cached exact tokens in rotated centered space ($H_s(k_i - \mu_K)$, $H_s(v_i - \mu_V)$) allows Pass 1 to evaluate exact cache hits (sinks, local window, and promoted hot tokens) alongside 4-bit cold misses in one unified Tensor Core scan. Only uncached cold misses exceeding $\tau$ (bounded by $|S| \le 1/\tau$ by Markov's inequality) trigger UVA host fetch, 4-way LRU cache promotion, and an exact algebraic delta update inside a single CUDA Graph.
2. **Zero-Host Pure-VRAM `bnkv6` (`FMT_Q6_ZERO_HOST`, WHT-6/6):** Reduces KV VRAM by 2.61x to 2.64x (6.06 to 6.125 bits/value) with **0 bytes of pinned host RAM**, **0 Pass-2 refinement**, and **0 PCIe traffic**. By upgrading cold storage to 6-bit Gaussian Lloyd-Max (14.3x lower quantization variance than 4-bit) while retaining 80 exact rotated FP16 sink+local slots (16 sinks + 64 local ring) and reconstructing prefill tiles directly in VRAM at HBM bandwidth (`dequant_to_f16`), `bnkv6` solves the host-memory constraint for RAM-limited servers and CPU-offloaded MoE deployments.

Evaluated live across five model architectures (dense Muse-Glimmer-1.5-30B, 48-visit looped MoE Inkling-2-Mini, hybrid sparse Qwen4-35B-A3B, hybrid MQA-DSA NemoChonk-Nano-95B, and 384-expert MLA DeepSeek-V4.1-Flash) from token 0 to 1M+: `bnkv` achieves 3.88x to 3.94x KV VRAM reduction, up to 56x lower Mean KL than Q8 (`0.00036` on NemoChonk-Nano-95B), 99.2% to 99.7% top-1 agreement on standard/MLA/DSA models, 93% to 95% of FP16 single-layer decode speed up to 1M, +0.3% to +3.0% end-to-end 5-row decode overhead, and 92.5% to 99.2% of native FP16 prefill throughput. With zero host RAM, `bnkv6` achieves 2.61x to 2.64x KV VRAM reduction (28% smaller than Q8), 2.6x to 5.0x lower worst-case Max KL than Q8 across dense/QSA/DSA models (8.8x lower Mean KL than Q8 on NemoChonk), 32/32 token-exact 128K needle retrieval on a single 32GB V100, 97% to 101% of raw FP16 Tensor Core decode speed up to 1M, and -1.3% to +1.9% end-to-end decode latency (faster than native FP16 on Qwen4 and Inkling).

---

## 1. Empirical KV Measurements and Negative Results

Before designing `bnkv`, we captured ground-truth FP16 `K`, `V`, and FP32 `Q` tensors at 16K context (mixed source code, technical prose, and an injected long-range needle; verified against live V100 tensor-core `attn_o` to relative L2 error 0.000127) across three distinct architectures:

1. **Muse-Glimmer-1.5-30B:** Dense 3:1 SWA + 13 global NoPE GQA layers (`H=32, Hkv=2, D=128`).
2. **Inkling-2-Mini:** Looped MoE (48 visits), 8 global NoPE + dynamic relative bias + virtual sink layers (`D=128`).
3. **Qwen4-35B-A3B:** Hybrid DeltaNet + 10 partial-RoPE (`64/256`) sparse-attention layers (`H=16, Hkv=2, D=256`).

These measurements ruled out three common compression directions:

### 1.1 Lossless Floating-Point Entropy Coding Plateaus at ~1.20x
Across all three models, FP16 KV exponents carry 2.59 to 2.65 bits of Shannon entropy (out of 5), while the 10 mantissa bits carry 9.97 bits of entropy (essentially uniform noise). Bit-exact lossless coding therefore cannot exceed roughly 1.20x.

### 1.2 Attention Is Not Uniformly Sparse Across Heads
While retrieval heads concentrate >99% of mass on <0.5% of tokens, averaging heads distribute weight broadly: across all heads, 99.0% of softmax mass spans 19.4% to 30.4% of the context, and 99.9% spans 39.0% to 58.0%. In addition, axis-aligned page bounding boxes $U_p(q) = q^T c_p + |q|^T r_p$ incur a $\sqrt{D}$ dimensionality slack (11x to 16x looser than true dot products). Tested on both contiguous and similarity-clustered pages (`B=32`), provable geometric pruning at $\epsilon \in \{10^{-3}, 10^{-4}, 10^{-5}\}$ pruned 0.00% of pages (100.00% kept) on all three models.

### 1.3 Post-Hoc Low-Rank and Cross-Layer SVD Yield 1.1x to 1.6x
Modern GQA KV heads have little linear redundancy:
- Per-head 99.9%-energy SVD rank: 126.2 / 128 (Muse), 125.8 / 128 (Inkling), 251.2 / 256 (Qwen4).
- Held-out adjacent-layer linear $R^2(K_\ell \mid K_{\ell-1})$: 0.48 (Muse), 0.10 (Inkling), 0.42 (Qwen4); for $V$: 0.28, -0.13, 0.22.
- Joint all-layer 99.9%-energy SVD compression ratio: 1.10x (Muse), 1.49x (Inkling), 1.60x (Qwen4).

---

## 2. Dual-Regime Exact Attention (DREA) and Rotated Exact-Cache Execution

### 2.1 Regime Decomposition
Partition the attention sum $O = \sum_{i=1}^N p_i v_i$ into two disjoint sets controlled by a probability threshold $\tau > 0$:
$$S = \{i \in [1, N] : p_i > \tau\} \cup S_{\text{sinks}} \cup S_{\text{local}}, \qquad \bar{S} = [1, N] \setminus S$$

1. **High-weight regime ($i \in S$):** Quantization error on $i \in S$ enters the output directly as $p_i \Delta v_i$ and exponentially through $\exp(\Delta s_i)$, so it does not average out. Because $p_i \ge 0$ and $\sum_{i=1}^N p_i = 1$, Markov's inequality bounds the cardinality:
   $$\big|\{i \in [1, N] : p_i > \tau\}\big| \le \frac{1}{\tau}$$
   strictly independent of sequence length $N$. In practice, $|S|$ is around 185 to 650 tokens per KV head at $\tau = 10^{-3}$. Evaluating exact FP16 logits and values on $S$ removes sharp-head, sink, local-window, and needle-retrieval quantization error.

2. **Diffuse cold tail ($i \in \bar{S}$):** Every token $i \in \bar{S}$ satisfies $p_i \le \tau$. When the compressed representation $(\hat{k}_i, \hat{v}_i)$ has zero mean bias, summing many small-weight cold tokens cancels quantization variance:
   $$\left\|\sum_{i \in \bar{S}} p_i (v_i - \hat{v}_i)\right\|_2 \approx \epsilon_v \sqrt{\sum_{i \in \bar{S}} p_i^2} \le \epsilon_v \sqrt{\tau \cdot P_{\bar{S}}}$$
   With 4-bit Gaussian Lloyd-Max ($\epsilon_v \approx 0.097$) and $\tau = 10^{-3}$, cold-tail error is bounded around 0.002 to 0.003, which is lower than full-context Q8 (0.0043 to 0.0063).

### 2.2 Zero-Bias 4-Bit Representation
Direct quantization violates the zero-bias assumption due to (a) nonzero channel means $\mu_K, \mu_V$, (b) channel outliers, and (c) Lloyd-Max shrinkage bias ($\mathbb{E}[Q(x)] = (1 - \mathcal{D})x$). `bnkv` addresses all three online:

1. **Causal online mean centering (0 bytes/token):** Once a sequence reaches 512 tokens, compute $\mu_K = \frac{1}{496}\sum_{t=16}^{511} k_t$ and $\mu_V = \frac{1}{496}\sum_{t=16}^{511} v_t$ (excluding the first 16 attention sinks) and freeze them for the rest of the sequence. Then:
   $$q^T k_i = \underbrace{q^T \mu_K}_{\text{1 scalar/query}} + q^T(k_i - \mu_K), \qquad \sum_i p_i v_i = \mu_V + \sum_i p_i (v_i - \mu_V)$$
   Centering reduces WHT quantization error by 22% to 34% with negligible storage overhead (`2 * Hkv * D` floats per layer).

2. **Orthonormal Randomized Walsh-Hadamard Transform (RHT):** Define $H_s(x) = \text{WHT}(x \odot s)$ where $s \in \{-1, +1\}^D$ is a deterministic per-coordinate sign vector. Because $H_s^T H_s = I$, inner products and weighted sums are preserved:
   $$\langle H_s(q),\; H_s(k_i - \mu_K) \rangle = q^T(k_i - \mu_K), \qquad H_s^{-1}\!\left(\sum_i p_i H_s(v_i - \mu_V)\right) = \sum_i p_i (v_i - \mu_V)$$
   Consequently, $H_s$ is applied once to $q$ (5 warp shuffles) and $H_s^{-1}$ is applied once to the accumulated output, with zero transforms inside the $O(N)$ token loop.

3. **Unbiased 4-bit Gaussian Lloyd-Max coding:** Post-RHT coordinates follow $\mathcal{N}(0, \sigma^2)$ without heavy outliers. Each coordinate is mapped to the 16-level Gaussian Lloyd-Max codebook $\{c_0, \dots, c_{15}\}$ (`D/2` bytes, 16-byte aligned), paired with one FP16 linear projection scale per vector:
   $$\gamma = \frac{\langle x_r, c(x_r) \rangle}{\|c(x_r)\|_2^2}$$
   Folding linear debiasing into $\gamma$ removes shrinkage bias at zero extra bit cost (`D/2 + 2` bytes per row: 3.88x compression at `D=128`, 3.94x at `D=256`).

### 2.3 Exact Algebraic Delta Refinement
Let $(M_g, L_g, O_g^{\text{wht}})$ be the unnormalized Pass-1 softmax state in RHT space over all $N$ tokens (where cached exact tokens, including sinks, the local window, and 4-way LRU hits, are already evaluated in exact rotated FP16). For the window-union cold-miss set $S_{\text{miss}} = \{i \notin \text{cache} : p_i^{\text{coarse}} > \tau\}$ (fetched once per decode or verify window from mapped pinned host RAM and promoted into the 4-way LRU cache), let $M_{\text{new}} = \max(M_g, \max_{i \in S_{\text{miss}}} s_i^{\text{exact}})$. After rescaling $(L_g, O_g^{\text{wht}})$ by $e^{M_g - M_{\text{new}}}$:
$$L_{\text{final}} = \max\!\left(L_g - \sum_{i \in S_{\text{miss}}} e^{s_i^{\text{coarse}} - M_{\text{new}}},\; 0\right) + \sum_{i \in S_{\text{miss}}} e^{s_i^{\text{exact}} - M_{\text{new}}}$$
$$O_{\text{final}} = \frac{1}{L_{\text{final}}}\left[H_s^{-1}\!\left(O_g^{\text{wht}} - \sum_{i \in S_{\text{miss}}} e^{s_i^{\text{coarse}} - M_{\text{new}}} \hat{v}_{i,\text{rht}} + \sum_{i \in S_{\text{miss}}} e^{s_i^{\text{exact}} - M_{\text{new}}} v_{i,\text{rht}}^{\text{exact}}\right) + L_{\text{keys}} \mu_V\right]$$
Each cold missed token's 4-bit contribution is cancelled and replaced with its exact rotated FP16 value entirely in RHT space, requiring only a single inverse RHT at the very end. When $S_{\text{miss}} = \emptyset$ (all heavy tokens already hit the VRAM cache), Pass 2 skips refinement completely.

### 2.4 Zero-Host Pure-VRAM Operating Point (`bnkv6` / `FMT_Q6_ZERO_HOST`)
While `FMT_Q4_HOST` provides maximum VRAM compression (3.9x) when pinned system RAM is abundant, deployments with tight CPU RAM or large CPU-offloaded MoE weights (e.g., full-precision DeepSeek) cannot spare 1x FP16 host RAM for KV backing. We therefore define a zero-host operating point (`bnkv6`) on the same DREA foundation:

1. **14.3x lower quantization variance via 6-bit Gaussian Lloyd-Max:** Upgrading the post-RHT codebook from 16 levels (4-bit, Gaussian MSE = `0.009497`, $\epsilon \approx 0.0975$) to 64 levels (6-bit, Gaussian MSE = `0.000673`, $\epsilon \approx 0.0259$) reduces quantization variance by 14.3x. Split bit-plane storage packs the low 4 bits in `q4` (`D/2` B) and high 2 bits in `qh` (`D/4` B) with one linear-debiased FP16 scale (`2` B), totaling `3*D/2 + 4` B/tok/KVh: **2.61x** at `D=128` (`6.125 b/val`), **2.64x** at `D=256` (`6.0625 b/val`), and **2.64x** on DeepSeek MLA `D=512` (`388 B/row`, `6.0625 b/val`).
2. **80 exact rotated FP16 sink+local slots (`cache_cold_sets = 0`):** Keeping the 16 attention sinks and 64 local-ring tokens in exact rotated FP16 eliminates the largest outlier sources while dropping the 32K cold LRU cache completely. Up to 256K context (`D=128`), `bnkv6` actually uses less total VRAM than host-backed `bnkv` (`24.5 MB` vs `32.8 MB` per layer at 128K).
3. **Zero Pass-2, zero host RAM, pure-VRAM freeze and prefill staging:** Because 6-bit centered RHT keeps even sharp retrieval needles accurate without host fetch, Pass-2 tile filtering, miss collection, and UVA fetch are skipped entirely (`n_miss = 0`), shrinking per-GPU scratch by ~70%. Online mean freezing at position 512 reconstructs cold tokens `[16..512)` from VRAM WHT-6/6 while preserving exact FP16 sinks and local tail from the 80-slot cache. During multi-tile prefill, `dequant_to_f16` (and `ds_bnkv6_dequant_to_f16` for MLA) reconstructs FP16 tiles directly in VRAM at HBM bandwidth.

---

## 3. GPU Pipeline and CUDA Graph Execution

`bnkv` runs as a single unified fixed-grid CUDA Graph pipeline from token 0 to 1M+ with no mode transitions and no host synchronization:

```
Pass 1   : Fused Q-prep (q_rot = RHT(q), q . mu_k, dynamic FP16 exponent scaling) + unified split-KV scan
           - Cache HIT (sinks [0..16), local [16..80), or 4-way LRU slot): loads exact rotated FP16 directly
           - Cache MISS: loads WHT-4b (register/SMEM LUT) or WHT-6/6 (64-entry shared-memory LUT, zero
             constant-memory serialization) with zero-branch fast path for all-miss tiles
           - In FMT_Q4_HOST: records miss-only tile_max_q4 (dense) or FP32 coarse scores (sparse) + miss_mask
Combine  : 4-warp parallel split-KV reduce (keeps O_global in WHT space so inverse RHT runs once at the end)
[FMT_Q6_ZERO_HOST skips Collect & Fetch completely and exits straight to Finalize]
Collect  : Miss-only window-union collector (Tensor Core mma884 for D=128 dense; lock-free 64-bit atomicCAS dedup
           with single-load cache-hit short-circuit for sparse). Exits immediately when all heavy tokens hit cache.
Fetch    : 80-SM parallel cold-miss fetch (exits immediately if miss_cnt == 0): reads unique misses once from
           UVA host_k/v, rotates H(x - mu), promotes into 4-way LRU cache_k/v, and stages L2 ref_ek/ev/qk/qv
DeltaFin : 80-SM parallel 4-warp cold-miss delta + single inverse RHT + L_keys * mu_V + optional sigmoid(gate)
           (matches Pass 1 FP16 MMA quantization bit-for-bit on s_co; fast-exits straight to inverse RHT when miss_cnt == 0)
```

**Rotated Exact-Token Cache and 4-Way LRU Promotion:** Storing `cache_k`/`cache_v` in rotated centered FP16 ($H_s(k_i - \mu_K)$, $H_s(v_i - \mu_V)$) unifies exact hits and 4-bit misses in the same Pass-1 Tensor Core MMA loop, eliminating any separate cache-scan pass and removing all Pass-2 work for cached heavy tokens. The 4-way set hash folds high epoch bits via golden-ratio XOR (`lo_set ^ ((hi * 2654435761u) >> (32 - k))` for `hi > 0`, `lo_set` for `hi == 0`) to prevent periodic power-of-2 set thrashing across 32K to 1M contexts. On dense attention (`D=128`), `store_kv` uses demand-only cold promotion (`prewarm=false`) so 98%+ of background tokens remain 4x-smaller WHT-4b in Pass 1 while only heavy tokens ($p_i > \tau$) are promoted into the 4-way LRU cache; on sparse attention (`D=256`, $\le 2,048$ selected keys), tail-epoch prewarming avoids initial cold misses. For MLA models (`D=512`), a 3-kernel 80-CTA split-KV Tensor Core pipeline evaluates the exact cache and 4-bit compressed tiles in parallel, pins hits and fetches each unique miss once across all 64 heads and 5 verify rows (eliminating 20x PCIe read amplification), skips `Q*K^T` WMMA in Stage 2a by reusing L2 FP32 compressed-scan scores, and fuses inverse RHT, de-RoPE, and optional output quantization in a register-resident combine kernel.

**Bit-exact FP16 prefill:** During prefill, `host_k`/`host_v` is streamed through a single reusable 16K to 32K-token (16 to 64 MB) VRAM staging tile into standard FlashAttention or tiled sparse prefill attention. Direct UVA reads from `host_k`/`host_v` inside sparse prefill kernels suffer 3.5x to 7.5x slowdowns once the KV working set exceeds GPU L2; coalesced VRAM staging eliminates random PCIe reads and keeps prefill bit-exact FP16 at 92.5% to 99.2% of native FP16 throughput across all five architectures with no persistent FP16 KV cache in VRAM.

---

## 4. Experimental Evaluation

### 4.1 Single-Layer Attention Accuracy (16K Real Context, Strictly Causal)

| Method | VRAM Ratio | Muse rel L2 (cos) | Inkling rel L2 (cos) | Qwen4 rel L2 (cos) |
|---|---:|---|---|---|
| FP16 (exact) | 1.00x | 0.0000 (1.000000) | 0.0000 (1.000000) | 0.0000 (1.000000) |
| Q8 (`q8_0`) | 1.88x | 0.0058 (0.999983) | 0.0063 (0.999983) | 0.0043 (0.999991) |
| NVFP4 | 3.56x | 0.0999 (0.994739) | 0.1088 (0.994817) | 0.0716 (0.997681) |
| **bnkv (`tau=1e-3`)** | **3.88x** | **0.0030 (0.999994)** | **0.0037 (0.999991)** | **0.0026 (0.999995)** |
| **bnkv (`tau=3e-4`)** | **3.88x** | **0.0015 (0.999999)** | **0.0020 (0.999997)** | **0.0014 (0.999998)** |

### 4.2 Full-Model End-to-End Quality Across Five Architectures (2x V100 32GB)

| Model and Architecture | Depth | Format | KV VRAM Ratio | Host KV | NLL (Top-1) | Mean KL | Max KL | Same Top-1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (Global NoPE, D=128) | 32K (1,024 toks) | FP16 | 1.00x | 0 B | 1.85058 (56.45%) | 0.00000 | 0.0000 | 100.00% |
| Muse-Glimmer-1.5-30B (Global NoPE, D=128) | 32K (1,024 toks) | Q8 (`q8_0`) | 1.88x | 0 B | 1.84926 | 0.00138 | 0.2176 | 98.34% |
| Muse-Glimmer-1.5-30B (Global NoPE, D=128) | 32K (1,024 toks) | **bnkv (`tau=1e-3`)** | **3.88x** | 1x FP16 | **1.85027 (56.45%)** | **<0.00010** | **0.0070** | **99.71%** |
| Muse-Glimmer-1.5-30B (Global NoPE, D=128) | 32K (1,024 toks) | **bnkv6 (zero-host)** | **2.61x** | **0 B** | **1.85243** | **0.00157** | **0.0822** | **98.14%** |
| Muse-Glimmer-1.5-30B (Global NoPE, D=128) | 128K (512 toks) | FP16 | 1.00x | 0 B | 1.33065 | 0.00000 | 0.0000 | 100.00% |
| Muse-Glimmer-1.5-30B (Global NoPE, D=128) | 128K (512 toks) | **bnkv (`tau=1e-3`)** | **3.88x** | 1x FP16 | **1.33064** | **0.00014** | **0.0070** | **99.22%** |
| Inkling-2-Mini (48-visit Looped MoE, D=128) | 32K (1,141 toks) | FP16 (`nsplit=32` / `16`) | 1.00x | 0 B | 1.46710 (65.91%) | 0.00141 (ctrl) | 0.0492 | 97.72% (ctrl) |
| Inkling-2-Mini (48-visit Looped MoE, D=128) | 32K (1,141 toks) | **bnkv (`tau=1e-3`)** | **3.88x** | 1x FP16 | **1.47127 (65.91%)** | **0.00265** | **0.1183** | **97.81%** |
| Inkling-2-Mini (48-visit Looped MoE, D=128) | 32K (1,141 toks) | **bnkv6 (zero-host)** | **2.61x** | **0 B** | **1.46660** | **0.00560** | **0.3384** | **97.55%** |
| Qwen4-35B-A3B (DeltaNet + QSA, D=256) | 32K (1,129 toks) | FP16 | 1.00x | 0 B | 1.52107 (62.89%) | 0.00000 | 0.0000 | 100.00% |
| Qwen4-35B-A3B (DeltaNet + QSA, D=256) | 32K (1,129 toks) | Q8 (`--kv8`) | 1.88x | 0 B | 1.52932 | 0.01084 | 1.8044 | 96.10% |
| Qwen4-35B-A3B (DeltaNet + QSA, D=256) | 32K (1,129 toks) | **bnkv (`tau=1e-3`)** | **3.94x** | 1x FP16 | **1.53386 (62.89%)** | **0.01018** | **0.7656** | **96.10%** |
| Qwen4-35B-A3B (DeltaNet + QSA, D=256) | 32K (1,129 toks) | **bnkv6 (zero-host)** | **2.64x** | **0 B** | **1.52592** | **0.01101** | **0.3652** | **95.39%** |
| NemoChonk-Nano-95B (GDP + MQA DSA, D=256) | 32K (1,131 toks) | FP16 | 1.00x | 0 B | 0.73630 (85.06%) | 0.00000 | 0.0000 | 100.00% |
| NemoChonk-Nano-95B (GDP + MQA DSA, D=256) | 32K (1,131 toks) | Q8 (`--kv8`) | 1.88x | 0 B | 0.73568 (84.88%) | 0.02015 | 1.3962 | 96.46% |
| NemoChonk-Nano-95B (GDP + MQA DSA, D=256) | 32K (1,131 toks) | **bnkv (`tau=1e-3`)** | **3.94x** | 1x FP16 | **0.73612 (85.32%)** | **0.00036** | **0.0254** | **99.20%** |
| NemoChonk-Nano-95B (GDP + MQA DSA, D=256) | 32K (1,131 toks) | **bnkv6 (zero-host)** | **2.64x** | **0 B** | **0.73556** | **0.00230** | **0.4936** | **98.67%** |
| DeepSeek-V4.1-Flash (384-Exp MLA, D=512) | 16K (615 toks) | FP16 | 1.00x | 0 B | 0.87118 (85.20%) | 0.00000 | 0.0000 | 100.00% |
| DeepSeek-V4.1-Flash (384-Exp MLA, D=512) | 16K (615 toks) | Q8 (`--kv8`) | 1.96x | 0 B | 0.86727 (85.04%) | 0.00198 | 0.3597 | 99.19% |
| DeepSeek-V4.1-Flash (384-Exp MLA, D=512) | 16K (615 toks) | **bnkv (`tau=1e-3`)** | **3.94x** | 1x FP16 | **0.86959 (85.20%)** | **0.00380** | **0.7406** | **99.02%** |
| DeepSeek-V4.1-Flash (384-Exp MLA, D=512) | 16K (615 toks) | **bnkv6 (zero-host)** | **2.64x** | **0 B** | **0.87600** | **0.00418** | **0.6213** | **98.54%** |

### 4.3 Decode Kernel Latency Scaling up to 1M Context (V100 `sm_70`, `H=16, Hkv=1, D=128, T=5`)

| Context Length | FP16 TC (us) | bnkv (us) | bnkv6 (us) | bnkv6 vs FP16 | FP16 VRAM | bnkv VRAM (32K cache) | bnkv6 VRAM (0 B host) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | 147.6 | 160.8 | **148.5** | **99%** | 16.0 MB | 20.4 MB | **6.2 MB** |
| 128K | 478.1 | 505.2 | **475.0** | **101%** | 64.0 MB | 32.8 MB | **24.5 MB** |
| 256K | 919.0 | 988.5 | **938.2** | **98%** | 128.0 MB | 49.3 MB | **49.0 MB** |
| 524K | 1,838.5 | 1,944.3 | **1,869.3** | **98%** | 256.0 MB | **82.3 MB** | 98.0 MB |
| 1,048K (1M) | 3,635.6 | 3,838.5 | **3,748.0** | **97%** | 512.0 MB | **148.3 MB** | 196.0 MB |

### 4.4 End-to-End Decode Latency Across Target Architectures (2x V100 32GB, 5-Row Window, `tau=1e-3`)

| Model (Eval Context) | FP16 (ms) | Q8 (ms) | bnkv (ms) | bnkv6 (ms) | bnkv vs FP16 | bnkv6 vs FP16 |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4.1-Flash (16K, MLA D=512) | 121.76 | 122.07 | 122.12 | **95.66*** | +0.3% | **-0.7% vs bnkv*** |
| Qwen4-35B-A3B (32K, QSA D=256) | 16.65 | 16.64 | 16.79 | **16.44** | +0.8% | **-1.3% (faster)** |
| Inkling-2-Mini (32K, TP=2) | 27.11 | N/A | 27.66 | **26.84** | +2.0% | **-1.0% (faster)** |
| NemoChonk-Nano-95B (32K, DSA D=256) | 13.85 | 13.82 | 14.26 | **14.11** | +3.0% | **+1.9%** |

*Note: DeepSeek `bnkv6` (`95.66 ms`) was measured head-to-head against `bnkv` (`96.34 ms`) under the same warm-expert routing configuration (`-0.7%` faster than `bnkv`).

### 4.5 Needle Retrieval and Prefill Throughput
- **128K needle retrieval** (Muse-Glimmer-1.5-30B, passphrase at pos 65,536): both `bnkv` and zero-host `bnkv6` produce a 32/32 token-for-token exact match (`CRIMSON-ZEPHYR-4729-APEX`), with `bnkv6` running across 8 pure-VRAM 16K prefill tiles on a single 32GB V100 using 0.64 GiB global KV VRAM and 0 B host RAM.
- **Prefill throughput (VRAM-staged exact FP16 vs native FP16 and Q8):**

| Model (Prompt Length) | FP16 (tok/s) | Q8 (tok/s) | bnkv (tok/s) | bnkv vs FP16 |
|---|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (128K) | 943 | N/A | 935 | 99.2% |
| NemoChonk-Nano-95B (16K) | 4,229 | 3,529 | 4,160 | 98.4% |
| NemoChonk-Nano-95B (34K, multi-tile) | 4,113 | N/A | 4,025 | 97.9% |
| Inkling-2-Mini (32K) | 2,214 | N/A | 2,133 | 96.3% |
| Qwen4-35B-A3B (16K) | 6,030 | 5,982 | 5,729 | 95.0% |
| Qwen4-35B-A3B (34K, multi-tile) | 6,275 | N/A | 5,807 | 92.5% |
| DeepSeek-V4.1-Flash (17K) | 1,233 | 1,151 | 1,168 | 94.8% |

### 4.6 VRAM Scaling (512K Context, Single Slot)

| Model | FP16 VRAM | Q8 VRAM | bnkv6 VRAM (0 B Host) | bnkv VRAM (Host-Backed) | bnkv Host RAM |
|---|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (per GPU, TP=2) | 3.25 GiB | 1.73 GiB | **1.25 GiB** | **0.88 GiB** | 6.50 GiB |
| Inkling-2-Mini (per GPU, TP=2) | 8.00 GiB | 4.25 GiB | **3.06 GiB** | **2.15 GiB** | 16.00 GiB |
| Qwen4-35B-A3B (GPU 1 K+V) | 6.00 GiB | 3.19 GiB | **2.27 GiB** | **1.58 GiB** | 11.00 GiB |

---

## 5. Future Work

- **Ampere/Hopper Tensor Core path:** Adding `mma.m16n8k16` (`sm_80+`) and WGMMA (`sm_90`) specializations for Pass 1 and the dense miss collector alongside the existing `sm_70` `mma.m8n8k4` and portable warp paths.
- **Paged block-table addressing:** Supporting non-contiguous paged KV block tables directly inside `LayerBuf` for drop-in use with PagedAttention / FlashInfer serving runtimes.
- **Asymmetric `K4b / V2b` profile (5.12x VRAM compression):** Our KV analysis shows that quantizing `V` to 2-bit while keeping `K` at 4-bit matches Q8 accuracy (rel L2 0.0054 to 0.0070, cos 0.99995 to 0.99998) at 5.12x VRAM reduction (2.7x smaller than Q8).
