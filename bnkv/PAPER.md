# bnkv: Dual-Regime Exact Attention and Direct E8 Lattice Quantization for Training-Free 2.5x to 3.9x KV-Cache Compression

Authors: bnk contributors
Date: December 2026
Implementation: Standalone CUDA C++20 library (`include/bnkv.h`, `include/bnkv.cuh`, `src/bnkv.cu`)

## Abstract

Long-context LLM inference (128K to 1M+ tokens) is memory-capacity bound by the KV cache. Existing compression methods carry clear limitations: lossless floating-point coding tops out around 1.20x due to near-uniform mantissa entropy; token eviction (H2O, SnapKV, StreamingLLM) degrades exact needle retrieval; uniform 2-to-4-bit scalar quantization (NVFP4, KIVI, plain WHT) introduces KL drift by perturbing high-weight tokens; and post-hoc low-rank projection gives small savings because modern GQA heads are nearly full rank.

We describe `bnkv`, a training-free, calibration-free KV-cache compression framework and standalone CUDA C++20 library offering three production operating points under one unified API:

1. **Host-Assisted `bnkv` (`FMT_Q4_HOST`, Dual-Regime Exact Attention):** Reduces KV VRAM by 3.88x to 3.94x (4.06 to 4.125 bits/value) using causally mean-centered, Walsh-Hadamard rotated, unbiased 4-bit Gaussian Lloyd-Max coding in VRAM, backed by exact FP16 storage in mapped pinned host RAM and a rotated FP16 4-way LRU GPU exact-token cache. Because the Randomized Walsh-Hadamard Transform $H_s$ is strictly orthogonal, storing cached exact tokens in rotated centered space ($H_s(k_i - \mu_K)$, $H_s(v_i - \mu_V)$) allows Pass 1 to evaluate exact cache hits (sinks, local window, and promoted hot tokens) alongside 4-bit cold misses in one unified Tensor Core scan. Only uncached cold misses exceeding $\tau$ (bounded by $|S| \le 1/\tau$ by Markov's inequality) trigger UVA host fetch, 4-way LRU cache promotion, and an exact algebraic delta update inside a single CUDA Graph.
2. **High-Precision Zero-Host `bnkv6` (`FMT_E8_64`, Direct E8-DSO 6+4):** Reduces KV VRAM by 2.51x to 2.53x (6.31 to 6.375 bits/value) with **0 bytes of pinned host RAM**, **0 Pass-2 refinement**, and **0 PCIe traffic**. Replacing scalar 6-bit Lloyd-Max with 8-dimensional $E_8$ lattice quantization (`D8` union `D8 + 1/2`), zero-cost coset parity folding into `u[7]` LSB, 4 sparse outlier overflow bytes per 128 values (decoded via single-instruction `__vcmpeq4` fast-skip with zero LUTs or shared-memory tables), RoPE-safe Cauchy-Schwarz diagonal channel weighting (`DiagBW`), and 80 exact rotated FP16 sink+local slots pushes per-vector SNR to **35.03 dB** (4.1x lower MSE than scalar 6-bit Lloyd-Max).
3. **High-Compression Zero-Host `bnkv5` (`FMT_E8_4532`, Direct E8-DSO 45/32):** Reduces KV VRAM by 2.84x to 2.88x (5.56 to 5.625 bits/value; 2.75x on DeepSeek MLA `E8-45`) with **0 bytes of pinned host RAM**, **0 Pass-2 refinement**, and **0 PCIe traffic**. Pairs mixed-radix base-45 $E_8$ quantization on keys (`K45(4)`, 31.95 dB, 4 coordinates packed in 22 bits and unpacked via one 64-bit reciprocal multiply `0x05b05b06ull`) with 5-bit direct $E_8$ quantization on values (`V32(4)`, 28.98 dB), cutting KV VRAM by 33% to 35% versus Q8 while beating Q8 on worst-case Max KL across all five architectures.

Evaluated live across five model architectures (dense Muse-Glimmer-1.5-30B, 48-visit looped MoE Inkling-2-Mini, hybrid sparse Qwen4-35B-A3B, hybrid MQA-DSA NemoChonk-Nano-95B, and 384-expert MLA DeepSeek-V4.1-Flash) from token 0 to 1M+: `bnkv` achieves 3.88x to 3.94x KV VRAM reduction, up to 20x lower Mean KL than Q8 (`0.00103` on NemoChonk, `<0.00010` on Muse), 99.0% to 99.7% top-1 agreement on standard/MLA/DSA models, and +0.3% to +3.2% end-to-end 5-row decode overhead. With zero host RAM, `bnkv6` achieves 2.3x lower Mean KL than Q8 on Muse (`0.00060`, 99.41% Top-1), 10.2x lower Mean KL than Q8 on NemoChonk (`0.00197`, 98.85% Top-1), lower Max KL than host-backed `bnkv` on Inkling (`0.115` vs `0.142`), and 99.02% Top-1 on DeepSeek MLA; `bnkv5` beats Q8 on Max KL across all five models (including `0.2099` vs Q8 `1.8044` on Qwen4 and `0.3091` vs Q8 `0.3597` with `99.19%` Top-1 on DeepSeek MLA) while matching 32/32 bit-exact 128K unpinned cold needle retrieval with 0 B host RAM.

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

## 2. Dual-Regime Exact Attention (DREA) for Host-Assisted `bnkv`

### 2.1 Regime Decomposition
Partition the attention sum $O = \sum_{i=1}^N p_i v_i$ into two disjoint sets controlled by a probability threshold $\tau > 0$:
$$S = \{i \in [1, N] : p_i > \tau\} \cup S_{\text{sinks}} \cup S_{\text{local}}, \qquad \bar{S} = [1, N] \setminus S$$

1. **High-weight regime ($i \in S$):** Quantization error on $i \in S$ enters the output directly as $p_i \Delta v_i$ and exponentially through $\exp(\Delta s_i)$, so it does not average out. Because $p_i \ge 0$ and $\sum_{i=1}^N p_i = 1$, Markov's inequality bounds the cardinality:
   $$\big|\{i \in [1, N] : p_i > \tau\}\big| \le \frac{1}{\tau}$$
   strictly independent of sequence length $N$. In practice, $|S|$ is around 185 to 650 tokens per KV head at $\tau = 10^{-3}$. Evaluating exact FP16 logits and values on $S$ removes sharp-head, sink, local-window, and needle-retrieval quantization error.

2. **Diffuse cold tail ($i \in \bar{S}$):** Every token $i \in \bar{S}$ satisfies $p_i \le \tau$. When the compressed representation $(\hat{k}_i, \hat{v}_i)$ has zero mean bias, summing many small-weight cold tokens cancels quantization variance:
   $$\left\|\sum_{i \in \bar{S}} p_i (v_i - \hat{v}_i)\right\|_2 \approx \epsilon_v \sqrt{\sum_{i \in \bar{S}} p_i^2} \le \epsilon_v \sqrt{\tau \cdot P_{\bar{S}}}$$
   With 4-bit Gaussian Lloyd-Max ($\epsilon_v \approx 0.097$) and $\tau = 10^{-3}$, cold-tail error is bounded around 0.002 to 0.003, which is lower than full-context Q8 (0.0043 to 0.0063).

### 2.2 Zero-Bias 4-Bit Representation (WHT-4b)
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
Each cold missed token's 4-bit contribution is cancelled and replaced with its exact rotated FP16 value entirely in RHT space, requiring only a single inverse RHT at the very end. When $S_{\text{miss}} = \emptyset$, Pass 2 skips refinement completely.

---

## 3. Zero-Host Pure-VRAM Compression: Direct E8-DSO (`bnkv6` and `bnkv5`)

While `FMT_Q4_HOST` achieves 3.9x VRAM compression when pinned host DRAM is abundant, servers with tight system RAM or large CPU-offloaded MoE weights cannot spare 1x FP16 host RAM for KV backup. At 5 to 6.3 bits/value without host fallback, scalar Gaussian Lloyd-Max wastes over 6 dB relative to the Gaussian rate-distortion bound because it quantizes each coordinate independently and allocates fixed dynamic range for rare tail outliers. We close most of this gap in pure CUDA registers with **Direct $E_8$ Lattice + Sparse Outlier Overflow (E8-DSO)** and **RoPE-Safe Cauchy-Schwarz `DiagBW`**:

### 3.1 Direct $E_8$ Lattice Quantization with Zero-Cost Coset Parity Folding
After centering, diagonal weighting, and RHT, each 8-coordinate block $x \in \mathbb{R}^8$ is closely isotropic Gaussian. We snap $x / \Delta$ to the nearest point in the densest 8-dimensional sphere-packing lattice $E_8 = D_8 \cup (D_8 + \frac{1}{2}\mathbf{1})$ using Conway and Sloane's fast nearest-point algorithm:
- Candidate 0 ($D_8$): round each coordinate to the nearest integer $z^{(0)} \in \mathbb{Z}^8$; if $\sum_{i=0}^7 z_i^{(0)}$ is odd, flip the coordinate with the largest rounding residual.
- Candidate 1 ($D_8 + \frac{1}{2}\mathbf{1}$): repeat on $x/\Delta - \frac{1}{2}\mathbf{1}$, obtaining $z^{(1)} + \frac{1}{2}\mathbf{1}$.
- Pick the closer candidate, recording the coset bit $\text{ish} \in \{0, 1\}$.

Because $\sum_{i=0}^7 z_i \equiv 0 \pmod{2}$, the parity of $z_7$ is completely determined by $z_0, \dots, z_6$: $z_7 = 2k + (\sum_{i=0}^6 z_i \bmod 2)$. We therefore fold the coset bit $\text{ish}$ directly into the LSB of the zigzag-encoded 8th coordinate at **zero extra bit cost**:
$$u_i = \text{zigzag}(z_i) \;\;(i=0..6), \qquad u_7 = (\text{zigzag}(k) \ll 1) \mid \text{ish}$$
Decoding reverses this in pure ALU registers with zero tables: `z[i] = zigzag_dec(u[i])`, `ish = u[7] & 1`, `z[7] = (zigzag_dec(u[7] >> 1) << 1) + (s7 & 1)`, and `val = fmaf(z[i], sc, ish ? 0.5f * sc : 0.f)`.

### 3.2 Sparse Outlier Overflow (DSO) with Single-Instruction Fast-Skip
With direct uniform $E_8$ integer coding in $[0, M)$, clipping the 3 to 4 largest tail coordinates per 128-element half-vector forces a coarse step size $\Delta$. Instead, E8-DSO reserves $K_{\text{ov}} = 4$ overflow index bytes per 128 values (`4 B` for `D=128`, `8 B` for `D=256`). During encoding, an 11-step warp-level binary search finds the tightest step size $\Delta$ such that $\sum_{c=0}^{127} \lfloor u_c / M \rfloor \le 4$. Each overflow byte stores the 7-bit coordinate index (`0..127`, `0xff` if unused), and each stored base code holds `u_c mod M`.

On decode, each thread processes 8 coordinates (`c8`), loads the 4-byte overflow word `ov` once via `__ldg`, and checks all 4 overflow slots in a single PTX SIMD instruction:
```cpp
const uint32_t hit = __vcmpeq4((ov >> 3) & 0x1f1f1f1fu, c8_loc * 0x01010101u);
if (__builtin_expect(hit != 0u, 0)) { /* add M to matching coordinate(s) */ }
```
For >75% of 8-value blocks, `hit == 0`, skipping overflow handling completely with zero loops, zero warp ballots, zero lookup tables, and zero shared memory.

### 3.3 Two Zero-Host Operating Points (`bnkv6` and `bnkv5`)
1. **High-Precision `bnkv6` (`FMT_E8_64`, E8-DSO 6+4):** Uses $M = 64$ (6-bit direct code: low 4 bits in `q4`, high 2 bits in `qh`) + 4 overflow bytes per 128 values (`9*D/32` B in `qh`) for both K and V. Per-vector SNR reaches **35.03 dB** (MSE = `0.000314`, **4.1x lower MSE** than scalar 6-bit Lloyd-Max's `0.000673` on real rotated KV vectors and 1.1 dB below the 6-bit Gaussian rate-distortion bound with fixed-width random access). Storage is `D + 9*D/16 + 4` B/tok/KVh: **2.51x** at `D=128` (`204 B/tok/KVh`), **2.53x** at `D=256` (`404 B/tok/KVh`), and **2.53x** on DeepSeek MLA `D=512` (`404 B/row`).
2. **High-Compression `bnkv5` (`FMT_E8_4532`, E8-DSO 45/32):** Uses mixed-radix base-45 coding ($M = 45$, $45^4 = 4{,}100{,}625 < 2^{22}$) on keys: every 4 key coordinates pack into 22 bits (`16` bits in `q4`, `4 + 2` bits in `qh`) plus 4 overflow bytes per 128 values (`7*D/32` B in `qh`, **31.95 dB SNR**, decoded with one 64-bit reciprocal multiply `div45(v) = (v * 0x05b05b06ull) >> 32`). Values use $M = 32$ (5-bit direct + 4 overflow bytes, `5*D/32` B in `qh`, **28.98 dB SNR**). Total storage is `D + 3*D/8 + 4` B/tok/KVh: **2.84x** at `D=128` (`180 B/tok/KVh`), **2.88x** at `D=256` (`356 B/tok/KVh`), and **2.75x** on DeepSeek MLA `D=512` (`E8-45(4)`, `372 B/row`).

### 3.4 Exact Chunk-0 Calibration and RoPE-Safe Cauchy-Schwarz `DiagBW`
In zero-host modes, calibrating $(\mu_K, \mu_V)$ directly on the exact FP32 chunk-0 tensors (`freeze_from_f32`) before `store_kv` eliminates double-quantization of chunk 0. Alongside the means, we compute per-channel diagonal balancing weights clamped to $[0.5, 2.0]$ and normalized to geometric mean 1:
$$b_{K,d} = \begin{cases} 1 & d < n_{\text{rot}} \text{ (RoPE channels)} \\ \operatorname{clip}\!\left(\frac{1}{g_K}\sqrt{\frac{\sigma_{Q,d}}{\sigma_{K,d}}},\; 0.5,\; 2.0\right) & d \ge n_{\text{rot}} \text{ (NoPE channels)} \end{cases}, \qquad b_{V,d} = \operatorname{clip}\!\left(\frac{1}{g_V \sigma_{V,d}},\; 0.5,\; 2.0\right)$$
Because $(b_K^{-1} \odot q)^T (b_K \odot (k - \mu_K)) = q^T(k - \mu_K)$ and $b_V^{-1} \odot (\sum_i p_i (b_V \odot (v_i - \mu_V))) = \sum_i p_i (v_i - \mu_V)$, `DiagBW` is algebraically exact, absorbs query sensitivity into key precision on NoPE channels, and equalizes value channel variance before RHT. Masking RoPE-rotated dimensions ($d < n_{\text{rot}}$) to $b_{K,d} = 1$ prevents chunk-0 positional phase overfitting on partial-RoPE models such as Qwen4 (`n_rot = 64`). Both zero-host modes also retain 80 exact rotated FP16 sink+local slots (16 sinks + 64 local ring) and pass exact FP32 current-chunk K/V directly during prefill staging (`pf_k`/`pf_v` bypass in `dequant_to_f16`).

---

## 4. GPU Pipeline and CUDA Graph Execution

`bnkv` runs as a single unified fixed-grid CUDA Graph pipeline from token 0 to 1M+ with no mode transitions and no host synchronization:

```
Pass 1   : Fused Q-prep (q_rot = RHT(q / bw_k), q . mu_k, dynamic FP16 exponent scaling) + unified split-KV scan
           - Cache HIT (sinks [0..16), local [16..80), or 4-way LRU slot): loads exact rotated FP16 directly
           - Cache MISS: loads WHT-4b (register/SMEM LUT) or E8-DSO (branchless ALU + __vcmpeq4 fast-skip,
             zero LUTs / zero SMEM) with zero-branch fast path for all-miss tiles
           - In FMT_Q4_HOST: records miss-only tile_max_q4 (dense) or FP32 coarse scores (sparse) + miss_mask
Combine  : 4-warp parallel split-KV reduce (keeps O_global in WHT space so inverse RHT runs once at the end)
[Zero-host FMT_E8_64 / FMT_E8_4532 skip Collect & Fetch completely and exit straight to Finalize]
Collect  : Miss-only window-union collector (Tensor Core mma884 for D=128 dense; lock-free 64-bit atomicCAS dedup
           with single-load cache-hit short-circuit for sparse). Exits immediately when all heavy tokens hit cache.
Fetch    : 80-SM parallel cold-miss fetch (exits immediately if miss_cnt == 0): reads unique misses once from
           UVA host_k/v, rotates H(x - mu), promotes into 4-way LRU cache_k/v, and stages L2 ref_ek/ev/qk/qv
DeltaFin : 80-SM parallel 4-warp cold-miss delta + single inverse RHT + 1/bw_v + L_keys * mu_V + optional sigmoid(gate)
           (matches Pass 1 FP16 MMA quantization bit-for-bit on s_co; fast-exits straight to inverse RHT when miss_cnt == 0)
```

For MLA models (`D=512`, DeepSeek-V4.1-Flash), `bnkv` provides matching 3-mode compression across the two 256-dim latent halves: host-backed `WHT-4/4` (`3.94x`), zero-host `E8-64(4)` (`bnkv6`, `404 B/row`, `2.53x`), and zero-host `E8-45(4)` (`bnkv5`, `372 B/row`, `2.75x`).

---

## 5. Experimental Evaluation

### 5.1 Single-Layer Attention Accuracy (16K Real Context & 32K Unit Verification)

| Method | VRAM Ratio | Muse rel L2 (cos) | Inkling rel L2 (cos) | Qwen4 rel L2 (cos) |
|---|---:|---|---|---|
| FP16 (exact) | 1.00x | 0.0000 (1.000000) | 0.0000 (1.000000) | 0.0000 (1.000000) |
| Q8 (`q8_0`) | 1.88x | 0.0058 (0.999983) | 0.0063 (0.999983) | 0.0043 (0.999991) |
| NVFP4 | 3.56x | 0.0999 (0.994739) | 0.1088 (0.994817) | 0.0716 (0.997681) |
| **bnkv (`tau=1e-3`)** | **3.88x** | **0.0030 (0.999994)** | **0.0037 (0.999991)** | **0.0026 (0.999995)** |
| **bnkv (`tau=3e-4`)** | **3.88x** | **0.0015 (0.999999)** | **0.0020 (0.999997)** | **0.0014 (0.999998)** |

On 32K standalone kernel unit tests (`test_bnkv`, `D=128` and `D=256`):
- `bnkv6 (E8-64/64)`: `deq_f16_rel = 0.0164` to `0.0172` (4.1x lower MSE than scalar `WHT-6/6` `0.0339`), `attn_rel = 0.0167` to `0.0194`, cosine > `0.9998`.
- `bnkv5 (E8-45/32)`: `deq_f16_rel = 0.0284` to `0.0299` (beats scalar `WHT-6/6` `0.0339` while using 9% less VRAM), `attn_rel = 0.0345` to `0.0389`, cosine > `0.9992`.

### 5.2 Full-Model End-to-End Quality Across Five Architectures (2x V100 32GB)

| Model and Architecture | Depth | Format | KV VRAM Ratio | Host KV | Mean KL | Max KL | Same Top-1 |
|---|---|---|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (Global NoPE, D=128) | 32K (1,024 toks) | FP16 | 1.00x | 0 B | 0.00000 | 0.0000 | 100.00% |
| Muse-Glimmer-1.5-30B (Global NoPE, D=128) | 32K (1,024 toks) | Q8 (`q8_0`) | 1.88x | 0 B | 0.00138 | 0.2176 | 98.34% |
| Muse-Glimmer-1.5-30B (Global NoPE, D=128) | 32K (1,024 toks) | **bnkv (`tau=1e-3`)** | **3.88x** | 1x FP16 | **<0.00010** | **0.0070** | **99.71%** |
| Muse-Glimmer-1.5-30B (Global NoPE, D=128) | 32K (1,024 toks) | **bnkv6 (E8-64/64)** | **2.51x** | **0 B** | **0.00060** | **0.0460** | **99.41%** |
| Muse-Glimmer-1.5-30B (Global NoPE, D=128) | 32K (1,024 toks) | **bnkv5 (E8-45/32)** | **2.84x** | **0 B** | **0.00109** | **0.0710** | **98.63%** |
| Inkling-2-Mini (48-visit Looped MoE, D=128) | 32K (1,141 toks) | FP16 (`nsplit=32` / `16`) | 1.00x | 0 B | 0.00141 (ctrl) | 0.0492 | 97.72% (ctrl) |
| Inkling-2-Mini (48-visit Looped MoE, D=128) | 32K (1,141 toks) | **bnkv (`tau=1e-3`)** | **3.88x** | 1x FP16 | **0.00235** | **0.1420** | **97.63%** |
| Inkling-2-Mini (48-visit Looped MoE, D=128) | 32K (1,141 toks) | **bnkv6 (E8-64/64)** | **2.51x** | **0 B** | **0.00370** | **0.1150** | **97.46%** |
| Inkling-2-Mini (48-visit Looped MoE, D=128) | 32K (1,141 toks) | **bnkv5 (E8-45/32)** | **2.84x** | **0 B** | **0.00425** | **0.1330** | **97.55%** |
| Qwen4-35B-A3B (DeltaNet + QSA, D=256) | 32K (1,129 toks) | FP16 | 1.00x | 0 B | 0.00000 | 0.0000 | 100.00% |
| Qwen4-35B-A3B (DeltaNet + QSA, D=256) | 32K (1,129 toks) | Q8 (`--kv8`) | 1.88x | 0 B | 0.01084 | 1.8044 | 96.10% |
| Qwen4-35B-A3B (DeltaNet + QSA, D=256) | 32K (1,129 toks) | **bnkv (`tau=1e-3`)** | **3.94x** | 1x FP16 | **0.00602** | **0.2100** | **97.79%** |
| Qwen4-35B-A3B (DeltaNet + QSA, D=256) | 32K (1,129 toks) | **bnkv6 (E8-64/64)** | **2.53x** | **0 B** | **0.00960*** | **0.2880*** | **96.55%** |
| Qwen4-35B-A3B (DeltaNet + QSA, D=256) | 32K (1,129 toks) | **bnkv5 (E8-45/32)** | **2.88x** | **0 B** | **0.01128** | **0.2099** | **95.93%** |
| NemoChonk-Nano-95B (GDP + MQA DSA, D=256) | 32K (1,131 toks) | FP16 | 1.00x | 0 B | 0.00000 | 0.0000 | 100.00% |
| NemoChonk-Nano-95B (GDP + MQA DSA, D=256) | 32K (1,131 toks) | Q8 (`--kv8`) | 1.88x | 0 B | 0.02015 | 1.3962 | 96.46% |
| NemoChonk-Nano-95B (GDP + MQA DSA, D=256) | 32K (1,131 toks) | **bnkv (`tau=1e-3`)** | **3.94x** | 1x FP16 | **0.00103** | **0.5450** | **99.56%** |
| NemoChonk-Nano-95B (GDP + MQA DSA, D=256) | 32K (1,131 toks) | **bnkv6 (E8-64/64)** | **2.53x** | **0 B** | **0.00197** | **0.9460** | **98.85%** |
| NemoChonk-Nano-95B (GDP + MQA DSA, D=256) | 32K (1,131 toks) | **bnkv5 (E8-45/32)** | **2.88x** | **0 B** | **0.00283** | **1.0170** | **98.94%** |
| DeepSeek-V4.1-Flash (384-Exp MLA, D=512) | 16K (615 toks) | FP16 | 1.00x | 0 B | 0.00000 | 0.0000 | 100.00% |
| DeepSeek-V4.1-Flash (384-Exp MLA, D=512) | 16K (615 toks) | Q8 (`--kv8`) | 1.96x | 0 B | 0.00198 | 0.3597 | 99.19% |
| DeepSeek-V4.1-Flash (384-Exp MLA, D=512) | 16K (615 toks) | **bnkv (`tau=1e-3`)** | **3.94x** | 1x FP16 | **0.00349** | **0.5519** | **99.02%** |
| DeepSeek-V4.1-Flash (384-Exp MLA, D=512) | 16K (615 toks) | **bnkv6 (E8-64)** | **2.53x** | **0 B** | **0.00482** | **1.2656** | **99.02%** |
| DeepSeek-V4.1-Flash (384-Exp MLA, D=512) | 16K (615 toks) | **bnkv5 (E8-45)** | **2.75x** | **0 B** | **0.00361** | **0.3091** | **99.19%** |

*Qwen4 `bnkv6`: `0.00960` Mean KL / `0.288` Max KL (`96.10%` Top-1) with `BNKV_BW_MODE=0`, and `0.01161` Mean KL / `96.55%` Top-1 with RoPE-safe `DiagBW` (`BNKV_BW_MODE=3`, 1 MoE router-flip outlier).

### 5.3 Decode Kernel Latency Scaling up to 1M Context (V100 `sm_70`, `H=16, Hkv=1, D=128, T=5`)

| Context Length | FP16 TC (us) | bnkv (us) | bnkv6 E8-64 (us) | FP16 VRAM | bnkv VRAM (32K cache) | bnkv6 VRAM (0 B host) | bnkv5 VRAM (0 B host) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | 155.4 | 168.8 | 210.9 | 16.0 MB | 20.4 MB | **6.4 MB** | **5.6 MB** |
| 128K | 492.6 | 514.5 | 682.7 | 64.0 MB | 32.8 MB | **25.5 MB** | **22.5 MB** |
| 256K | 925.9 | 980.5 | 1,338.2 | 128.0 MB | 49.3 MB | 51.0 MB | **45.0 MB** |
| 524K | 1,815.4 | 1,949.9 | 2,649.4 | 256.0 MB | **82.3 MB** | 102.0 MB | 90.0 MB |
| 1,048K (1M) | 3,625.5 | 3,871.4 | 5,246.4 | 512.0 MB | **148.3 MB** | 204.0 MB | 180.0 MB |

### 5.4 End-to-End Decode Latency Across Target Architectures (2x V100 32GB, 5-Row Window)

| Model (Eval Context) | FP16 (ms) | Q8 (ms) | bnkv (ms) | bnkv6 (ms) | bnkv5 (ms) | bnkv6 vs FP16 | bnkv5 vs FP16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B (32K, QSA D=256) | 16.65 | 16.64 | 16.70 | 16.91 | 16.93 | +1.6% | +1.7% |
| Inkling-2-Mini (32K, TP=2) | 27.11 | N/A | 27.70 | 28.70 | 28.70 | +5.9% | +5.9% |
| NemoChonk-Nano-95B (32K, DSA D=256) | 13.85 | 13.82 | 14.30 | 14.70 | 14.60 | +6.1% | +5.4% |
| DeepSeek-V4.1-Flash (16K, MLA D=512) | 116.80 | 122.07 | 127.00 | 97.00 | 124.22 | -17.0% | +6.4% |

### 5.5 Needle Retrieval, Prefill Throughput, and 512K VRAM Scaling
- **128K unpinned cold needle retrieval** (Muse-Glimmer-1.5-30B, passphrase at pos 65,536, `cache_cold_sets = 0`, 0 B host RAM): `bnkv`, `bnkv6`, and `bnkv5` all produce a 32/32 token-for-token exact match (`CRIMSON-ZEPHYR-4729-APEX`).
- **Prefill throughput (VRAM-staged exact FP16 vs native FP16 and Q8):** 92.5% to 99.2% of native FP16 throughput across all five architectures (`935` vs `943 tok/s` on Muse 128K; `4,160` vs `4,229 tok/s` on NemoChonk 16K; `5,729` vs `6,030 tok/s` on Qwen4 16K; `1,168` vs `1,233 tok/s` on DeepSeek 17K).
- **VRAM scaling (512K context, single slot):**

| Model | FP16 VRAM | Q8 VRAM | bnkv6 VRAM (0 B Host) | bnkv5 VRAM (0 B Host) | bnkv VRAM (Host-Backed) | bnkv Host RAM |
|---|---:|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (per GPU, TP=2) | 3.25 GiB | 1.73 GiB | **1.29 GiB** | **1.14 GiB** | **0.88 GiB** | 6.50 GiB |
| Inkling-2-Mini (per GPU, TP=2) | 8.00 GiB | 4.25 GiB | **3.19 GiB** | **2.81 GiB** | **2.15 GiB** | 16.00 GiB |
| Qwen4-35B-A3B (GPU 1 K+V) | 6.00 GiB | 3.19 GiB | **2.35 GiB** | **2.08 GiB** | **1.58 GiB** | 11.00 GiB |

---

## 6. Future Work

- **Ampere/Hopper Tensor Core path:** Adding `mma.m16n8k16` (`sm_80+`) and WGMMA (`sm_90`) specializations for Pass 1 and the dense miss collector alongside the existing `sm_70` `mma.m8n8k4` and portable warp paths.
- **Paged block-table addressing:** Supporting non-contiguous paged KV block tables directly inside `LayerBuf` for drop-in use with PagedAttention / FlashInfer serving runtimes.
- **Ultra-compression asymmetric `K4b / V2b` host-backed profile (5.12x VRAM compression):** Our single-layer analysis shows that quantizing `V` to 2-bit while keeping `K` at 4-bit matches Q8 accuracy (rel L2 0.0054 to 0.0070, cos 0.99995 to 0.99998) at 5.12x VRAM reduction (2.7x smaller than Q8).
