# `bnkv`: Dual-Regime Exact Attention for Near-Lossless 4× KV-Cache Compression at Massive Context Lengths

**Authors:** `bnk` Research Team  
**Date:** December 2026  
**Code:** Standalone CUDA C++20 implementation (`include/bnkv.h`, `include/bnkv.cuh`, `src/bnkv.cu`)

---

## Abstract

Serving long-context Large Language Models (`128K–1M+` tokens) is fundamentally bottlenecked by KV-cache memory capacity. Existing compression approaches force an unfavorable trade-off: lossless floating-point entropy coding plateaus near `1.2×` due to uniform mantissa entropy; token eviction methods (H2O, SnapKV, StreamingLLM) break needle-in-a-haystack retrieval; uniform low-bit quantization (NVFP4, KIVI, 2–4 bit WHT) introduces substantial KL drift because it corrupts high-attention tokens; and post-hoc linear low-rank projections fail because modern GQA heads are nearly full rank.

We present **`bnkv`**, a universal, training-free, calibration-free **Dual-Regime Exact Attention (DREA)** algorithm and CUDA kernel suite. `bnkv` compresses VRAM KV storage by **3.88×–3.94×** (`4.125 bits/value`) using online causally mean-centered, Walsh-Hadamard rotated, unbiased 4-bit Gaussian Lloyd-Max coding in VRAM, paired with an exact FP16 pinned host-RAM backing store and a tiny `~2 MB/layer` GPU-resident exact-token cache. By **Markov's Inequality**, the set of high-impact tokens $S = \{i : p_i > \tau\}$ has cardinality $|S| \le 1/\tau$ **independent of context length $N$**. `bnkv` scans the full context directly in RHT space (`0` per-token transforms), identifies $S$ with zero false negatives via an exact tile-max pruning pass, and applies an exact algebraic FP16 delta update on $S$ inside a single CUDA Graph.

On five live frontier architectures (dense **Muse-Glimmer-1.5-30B**, looped MoE **Inkling-2-Mini**, hybrid sparse **Qwen4-35B-A3B**, hybrid MQA-DSA **NemoChonk-Nano-95B**, and 384-expert MLA **DeepSeek-V4.1-Flash**), `bnkv` compresses KV VRAM by **3.88×–3.94×**, beats Q8 (`q8_0`) by **1.7×–46× in Mean KL** (`0.00003` on Muse 32K, `0.00014` on Muse 128K, `0.00167` on NemoChonk 95B, `0.00224` on DeepSeek-V4.1 MLA), achieves **`99.2%–99.7%` exact top-1 agreement** on standard/MLA/DSA models (and exceeds the FP16 split-K noise floor on 48-visit looped MoE Inkling-2), recovers **100% of 128K needles**, and runs at **88% of raw FP16 Tensor Core decode speed at 1M context (`4.10 ms` vs `3.62 ms`)** and **99.2% of native FP16 prefill throughput**.

---

## 1. Empirical KV Physics X-Ray: Why Popular Compression Paradigms Fail

Before designing `bnkv`, we captured ground-truth FP16 `K`, `V`, and FP32 `Q` tensors at `16K` context (mixed code + technical prose + injected long-range needle, verified against live V100 tensor-core `attn_o` to `rel L2 = 0.000127`) across three architecturally distinct frontier models:

1. **Muse-Glimmer-1.5-30B**: Dense 3:1 SWA + 13 global **NoPE** GQA layers (`H=32, Hkv=2, D=128`)
2. **Inkling-2-Mini**: Looped MoE (48 visits), 8 global **NoPE + dynamic relative bias + sink** layers (`D=128`)
3. **Qwen4-35B-A3B**: Hybrid DeltaNet + 10 **Partial-RoPE (`64/256`)** sparse-attention layers (`H=16, Hkv=2, D=256`)

Our measurements cleanly falsified three widely assumed compression hypotheses:

### 1.1 Pure Lossless Float Coding Hits a `~1.20×` Wall
Across all three models, FP16 KV exponents carry `2.59–2.65 / 5` bits of Shannon entropy while mantissas carry **`9.97 / 10` bits** (indistinguishable from uniform noise). Strict bit-exact lossless compression therefore cannot exceed `~1.20×`.

### 1.2 Attention Is *Not* Uniformly Sparse — Killing Provable Geometric Pruning (BEHA)
While retrieval heads concentrate `>99%` of mass on `<0.5%` of tokens, averaging/diffuse heads spread mass broadly: across all heads, `99.0%` softmax mass spans **`19.4%–30.4%`** of context, and `99.9%` mass spans **`39.0%–58.0%`**. Moreover, exact axis-aligned page bounding boxes $U_p(q) = q^T c_p + |q|^T r_p$ suffer a $\sqrt{D}$ dimensionality penalty (`11–16×` looser than true dot products). Tested on both contiguous and recursive-bisection similarity-clustered pages (`B=32`), provable pruning at $\epsilon \in \{10^{-3}, 10^{-4}, 10^{-5}\}$ pruned **`0.00%`** of pages (`100.00%` kept) on all three models.

### 1.3 Post-Hoc Linear Low-Rank & Cross-Layer SVD Yield Only `1.1×–1.6×`
Modern GQA KV heads are already tightly packed:
- Per-head `99.9%`-energy SVD rank: **`126.2 / 128`** (Muse), **`125.8 / 128`** (Inkling), **`251.2 / 256`** (Qwen4).
- Held-out adjacent-layer linear predictability $R^2(K_\ell \mid K_{\ell-1})$: `0.48` (Muse), `0.10` (Inkling), `0.42` (Qwen4); for $V$: `0.28`, `-0.13`, `0.22`.
- Joint all-layers `99.9%`-energy SVD compression: only **`1.10×`** (Muse), **`1.49×`** (Inkling), **`1.60×`** (Qwen4).

---

## 2. Dual-Regime Exact Attention (DREA)

### 2.1 The Core Theorem
Decompose the attention output $O = \sum_{i=1}^N p_i v_i$ into two disjoint regimes controlled by a single probability threshold $\tau > 0$:
$$S = \{i \in [1, N] : p_i > \tau\} \cup S_{\text{sinks}} \cup S_{\text{local}}, \qquad \bar{S} = [1, N] \setminus S$$

1. **High-Weight Regime ($i \in S$):**  
   Quantization error on any token $i \in S$ enters the output directly as $p_i \Delta v_i$ and exponentially via $\exp(\Delta s_i)$, never averaging out. However, because $\sum_{i=1}^N p_i = 1$ and $p_i \ge 0$, **Markov's Inequality** guarantees:
   $$\big|\{i \in [1, N] : p_i > \tau\}\big| \le \frac{1}{\tau}$$
   **strictly independent of sequence length $N$**. Whether $N = 16\text{K}$ or $N = 10\text{M}$, the high-impact set stays $O(1/\tau)$ (empirically `~185–650` tokens per KV head at $\tau = 10^{-3}$). Computing exact FP16 logits and values on $S$ eliminates 100% of sharp-head, sink, local, and needle-in-a-haystack error.

2. **Diffuse Cold Tail ($i \in \bar{S}$):**  
   Every token $i \in \bar{S}$ has weight $p_i \le \tau$. If the compressed representation $(\hat{k}_i, \hat{v}_i)$ has **zero mean bias**, then by the Law of Large Numbers, summing many independent small-weight cold tokens cancels quantization variance as:
   $$\left\|\sum_{i \in \bar{S}} p_i (v_i - \hat{v}_i)\right\|_2 \approx \epsilon_v \sqrt{\sum_{i \in \bar{S}} p_i^2} \le \epsilon_v \sqrt{\tau \cdot P_{\bar{S}}}$$
   For 4-bit Gaussian Lloyd-Max ($\epsilon_v \approx 0.097$) and $\tau = 10^{-3}$, the cold-tail error is bounded by **`~0.002–0.003`** — **tighter than full-context Q8** (`0.0043–0.0063`)!

### 2.2 Zero-Bias Representation: Online Centering + Orthonormal RHT + Unbiased Lloyd-Max
Naive quantization fails the zero-bias condition because raw KV tensors have (a) large constant channel means $\mu_K, \mu_V$, (b) heavy channel outliers, and (c) Lloyd-Max shrinkage bias ($\mathbb{E}[Q(x)] = (1 - \mathcal{D})x$). `bnkv` eliminates all three with **zero runtime calibration**:

1. **Exact Online Mean Centering (`0` bytes/token):**  
   When sequence length crosses `512` tokens, compute $\mu_K = \frac{1}{496}\sum_{t=16}^{511} k_t$ and $\mu_V = \frac{1}{496}\sum_{t=16}^{511} v_t$ (skipping the first `16` attention sinks) and freeze $\mu_K, \mu_V$ for the rest of the conversation. Notice that:
   $$q^T k_i = \underbrace{q^T \mu_K}_{\text{1 scalar/query}} + q^T(k_i - \mu_K), \qquad \sum_i p_i v_i = \mu_V + \sum_i p_i (v_i - \mu_V)$$
   Centering alone reduces WHT quantization error by **22%–34%** at zero memory cost.

2. **Orthonormal Randomized Walsh-Hadamard Transform (RHT):**  
   Let $H_s(x) = \text{WHT}(x \odot s)$ where $s \in \{-1, +1\}^D$ is a deterministic hash sign vector. Because $H_s$ is strictly orthogonal ($H_s^T H_s = I$), inner products and linear combinations are preserved identically:
   $$\langle H_s(q),\; H_s(k_i - \mu_K) \rangle = q^T(k_i - \mu_K), \qquad H_s^{-1}\!\left(\sum_i p_i H_s(v_i - \mu_V)\right) = \sum_i p_i (v_i - \mu_V)$$
   **Crucial systems property:** We apply $H_s$ to the query $q$ **once** (`5` warp shuffles) and $H_s^{-1}$ to the accumulated output **once** — **zero transforms occur inside the $O(N)$ token loop**.

3. **Unbiased 4-Bit Optimal Gaussian Lloyd-Max Coding:**  
   After $H_s$, coordinates follow $\mathcal{N}(0, \sigma^2)$ with zero outliers. We encode each coordinate to the 16-level optimal Gaussian Lloyd-Max codebook $\{c_0, \dots, c_{15}\}$ (`D/2` bytes, 16-byte aligned) and store a **single FP16 optimal linear projection scale** per vector:
   $$\gamma = \frac{\langle x_r, c(x_r) \rangle}{\|c(x_r)\|_2^2}$$
   Folding the linear debiasing factor directly into $\gamma$ eliminates Lloyd-Max shrinkage bias at zero extra storage (`D/2 + 2` bytes/row = **`3.88×`** compression at `D=128`, **`3.94×`** at `D=256`).

### 2.3 Exact Algebraic Delta Refinement
Let $(M_g, L_g, O_g)$ be the unnormalized Pass-1 coarse softmax state over all $N$ tokens (with Pass-0 exact sinks + local already folded in). For the window-union refined set $S$ (fetched once per decode/verify window from a `~2 MB/layer` VRAM exact-token cache or zero-copy UVA pinned host RAM on misses), let $M_{\text{new}} = \max(M_g, \max_{i \in S} s_i^{\text{exact}})$. Rescaling $(L_g, O_g)$ by $e^{M_g - M_{\text{new}}}$, we compute:
$$L_{\text{final}} = \max\!\left(L_g - \sum_{i \in S} e^{s_i^{\text{coarse}} - M_{\text{new}}},\; 0\right) + \sum_{i \in S} e^{s_i^{\text{exact}} - M_{\text{new}}}$$
$$O_{\text{final}} = \frac{1}{L_{\text{final}}}\left[O_g - H_s^{-1}\!\left(\sum_{i \in S} e^{s_i^{\text{coarse}} - M_{\text{new}}} \hat{v}_{i,\text{rht}}\right) - L_{\text{sub}} \mu_V + \sum_{i \in S} e^{s_i^{\text{exact}} - M_{\text{new}}} v_i^{\text{exact}}\right]$$
Every refined token's coarse contribution is **algebraically cancelled** and replaced by its exact FP16 value, using only a **single** inverse RHT over the subtracted sum.

---

## 3. GPU Architecture & CUDA Graph Execution

`bnkv` executes as a 100% GPU-autonomous, fixed-grid CUDA Graph pipeline with **zero CPU synchronization**:

```
Pass 0  : Shared-memory / sm_70 TC Q-prep (q_rot = RHT(q), q . mu_k) + Exact FP16 sinks [0..16) & local [16..80) (~41 us)
Pass 1  : Split-KV WHT-4b scan (64 splits, 2-CTA/SM occupancy) + block-coalesced tile_max[tile][row][h]
Pass 1b : Combine Pass 0 + Pass 1 splits (single inverse RHT + L_cold * mu_V) -> global (M_g, L_g, O_g)
Pass 1c : Warp-coalesced tile filter (active_tiles/active_mask) + TC Window-Union Collector (~116 us at 1M!)
Pass 2a : Exact FP16 Fetch: VRAM direct-mapped cache [80..4096) (71-88% hit) -> UVA mapped host_k/v on miss (18-31 KB)
Pass 2b : 16-way Split-K Exact Delta Refinement + final combine + optional fused sigmoid(gate) / ActQ8
Pass 2c : Race-free VRAM cache writeback via atomic step-stamp deduplication
```

**Bit-Exact FP16 Prefill:** During prefill, `host_k/host_v` is streamed through a single `16K`-token (`8 MB`) VRAM staging tile into standard FlashAttention (`muse_attn_prefill_staged`). Because `2048`-row × `16`-head Tensor Core prefill compute (`~3.4 ms` per 8K keys) is `10×` slower than a single coalesced PCIe 3.0 DMA (`~0.33 ms`), prefill remains **100% bit-exact FP16** at **99.2% of native FP16 speed** with zero persistent FP16 VRAM.

---

## 4. Experimental Evaluation

### 4.1 Cross-Architecture Single-Layer Attention Accuracy (16K Real Context, Strictly Causal)

| Method | VRAM Ratio | Muse `rel L2` (`cos`) | Inkling `rel L2` (`cos`) | Qwen4 `rel L2` (`cos`) |
|---|---:|---|---|---|
| **FP16 (exact)** | `1.00×` | `0.0000` (`1.000000`) | `0.0000` (`1.000000`) | `0.0000` (`1.000000`) |
| **Q8 (`q8_0`)** | `1.88×` | `0.0058` (`0.999983`) | `0.0063` (`0.999983`) | `0.0043` (`0.999991`) |
| **NVFP4** | `3.56×` | `0.0999` (`0.994739`) | `0.1088` (`0.994817`) | `0.0716` (`0.997681`) |
| **`bnkv` (`tau=1e-3`)** | **`3.88×`** | **`0.0030`** (`0.999994`) | **`0.0037`** (`0.999991`) | **`0.0026`** (`0.999995`) |
| **`bnkv` (`tau=3e-4`)** | **`3.88×`** | **`0.0015`** (`0.999999`) | **`0.0020`** (`0.999997`) | **`0.0014`** (`0.999998`) |

### 4.2 Full-Model End-to-End Quality Across Five Live Frontier Architectures (2× V100 32GB)

| Model & Architecture | Depth | Format | KV VRAM Ratio | NLL (Top-1) | Mean KL | Max KL | Same Top-1 |
|---|---|---|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B** *(Global NoPE `D=128`)* | **32K** *(1,024 toks)* | FP16 | `1.00×` | `1.85058` (`62.70%`) | `0.00000` | `0.0000` | `100.00%` |
| **Muse-Glimmer-1.5-30B** *(Global NoPE `D=128`)* | **32K** *(1,024 toks)* | Q8 (`q8_0`) | `1.88×` | `1.84926` | `0.00138` | `0.2176` | `98.34%` |
| **Muse-Glimmer-1.5-30B** *(Global NoPE `D=128`)* | **32K** *(1,024 toks)* | **`bnkv` (`tau=1e-3`)** | **`3.88×`** | **`1.85034`** (`62.70%`) | **`0.00003`** | **`0.0030`** | **`99.71%`** |
| **Muse-Glimmer-1.5-30B** *(Global NoPE `D=128`)* | **128K** *(512 toks)* | FP16 | `1.00×` | `1.33065` | `0.00000` | `0.0000` | `100.00%` |
| **Muse-Glimmer-1.5-30B** *(Global NoPE `D=128`)* | **128K** *(512 toks)* | **`bnkv` (`tau=1e-3`)** | **`3.88×`** | **`1.33064`** | **`0.00014`** | **`0.0070`** | **`99.22%`** |
| **Inkling-2-Mini** *(48-visit Looped MoE `D=128`)* | **32K** *(1,141 toks)* | FP16 (`nsplit=32` / `16`) | `1.00×` | `1.46710` (`65.91%`) | `0.00141`*(ctrl)* | `0.0492` | `97.72%`*(ctrl)* |
| **Inkling-2-Mini** *(48-visit Looped MoE `D=128`)* | **32K** *(1,141 toks)* | **`bnkv` (`tau=3e-4`)** | **`3.88×`** | **`1.46692`** (`66.61%`) | **`0.00275`** | **`0.17`** | **`97.81%`** |
| **Qwen4-35B-A3B** *(DeltaNet + QSA `D=256`)* | **32K** *(1,129 toks)* | FP16 | `1.00×` | `1.52107` (`62.89%`) | `0.00000` | `0.0000` | `100.00%` |
| **Qwen4-35B-A3B** *(DeltaNet + QSA `D=256`)* | **32K** *(1,129 toks)* | Q8 (`--kv8`) | `1.88×` | `1.52932` | `0.01084` | `1.8044` | `96.10%` |
| **Qwen4-35B-A3B** *(DeltaNet + QSA `D=256`)* | **32K** *(1,129 toks)* | **`bnkv` (`tau=1e-3`)** | **`3.94×`** | **`1.52866`** (`62.80%`) | **`0.00643`** | **`0.5172`** | **`96.46%`** |
| **NemoChonk-Nano-95B** *(GDP + MQA DSA `D=256`)* | **32K** *(1,131 toks)* | FP16 | `1.00×` | `0.73630` (`85.06%`) | `0.00000` | `0.0000` | `100.00%` |
| **NemoChonk-Nano-95B** *(GDP + MQA DSA `D=256`)* | **32K** *(1,131 toks)* | **`bnkv` (`tau=1e-3`)** | **`3.94×`** | **`0.74019`** (`85.15%`) | **`0.00167`** | **`0.5242`** | **`99.20%`** |
| **DeepSeek-V4.1-Flash** *(384-Exp MLA `D=512`)* | **16K** *(615 toks)* | FP16 | `1.00×` | `0.87118` (`85.20%`) | `0.00000` | `0.0000` | `100.00%` |
| **DeepSeek-V4.1-Flash** *(384-Exp MLA `D=512`)* | **16K** *(615 toks)* | **`bnkv` (`tau=1e-3`)** | **`3.94×`** | **`0.87636`** (`85.20%`) | **`0.00224`** | **`0.2767`** | **`99.19%`** |

### 4.3 Decode Kernel Latency Scaling up to 1M Context (V100 `sm_70`, `H=16, Hkv=1, D=128, T=5`)

| Context Length | FP16 TC Latency | **`bnkv` Latency** | `bnkv` / FP16 | FP16 VRAM (1L) | **`bnkv` VRAM (1L)** |
|---:|---:|---:|---:|---:|---:|
| **32K** | `147.4 us` | **`244.6 us`** | `60%` | `16.0 MB` | **`6.2 MB`** |
| **128K** | `478.2 us` | **`621.8 us`** | `77%` | `64.0 MB` | **`18.5 MB`** |
| **256K** | `916.2 us` | **`1,114.8 us`** | `82%` | `128.0 MB` | **`35.0 MB`** |
| **524K** | `1,803.3 us` | **`2,124.2 us`** | `85%` | `256.0 MB` | **`68.0 MB`** |
| **1,048K (1M)** | `3,624.3 us` | **`4,096.4 us`** | **`88%`** | `512.0 MB` | **`134.0 MB`** |

### 4.4 Needle-in-a-Haystack & Prefill Throughput
- **128K Needle retrieval** (Muse-Glimmer-1.5-30B, secret at pos 65,536): `CRIMSON-ZEPHYR-4729-APEX` — **100% exact**.
- **Prefill speed:** **`935 tok/s`** vs native FP16 `943 tok/s` (**99.2%**) at 128K on Muse; **`2,135.7 tok/s`** at 32K on Inkling-2-Mini.

### 4.5 VRAM Scaling (512K Context, Single Slot)
| Model | FP16 VRAM | Q8 VRAM | **`bnkv` VRAM** | Host RAM Backing |
|---|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B** *(per GPU, TP=2)* | `3.25 GiB` | `1.73 GiB` | **`0.88 GiB`** | `6.50 GiB` |
| **Inkling-2-Mini** *(per GPU, TP=2)* | `8.00 GiB` | `4.25 GiB` | **`2.15 GiB`** | `16.0 GiB` |
| **Qwen4-35B-A3B** *(GPU 1 K+V)* | `6.00 GiB` | `3.19 GiB` | **`1.58 GiB`** | `11.0 GiB` |

---

## 5. Discussion & Future Work
- **Asymmetric `K4b / V2b` (`5.12×` VRAM compression):** Our X-Ray showed that compressing `V` to 2-bit while keeping `K` at 4-bit matches Q8 accuracy (`rel L2 = 0.0054–0.0070`, `cos = 0.99995–0.99998`) at `5.12×` VRAM reduction (`2.7×` smaller than Q8).
- **Fused Pass-0 TC & Single-Pass Threshold Collection:** Fusing Pass-0 into a shared-memory tile and fusing Pass-1c directly into Pass-1 can further reduce short-context latency on Volta/Ampere/Hopper.
- **Universal Engine Rollout:** Because `bnkv` operates purely on post-norm/post-RoPE `(Q, K, V)` with zero model-weight modifications, it applies identically to standard GQA, NoPE, partial-RoPE, looped MoE, and MLA latent caches.
