# bnkv

**Dual-Regime Exact Attention (DREA) — Universal ~3.9× KV-Cache Compression with Near-Zero Accuracy Loss.**

`bnkv` is a standalone, architecture-agnostic CUDA library for compressing transformer KV caches by **3.88×–3.94×** in VRAM while achieving **23×–69× lower KL divergence than Q8 (`q8_0`)** on dense attention, **beating Q8 in both Mean KL and Max KL on hybrid sparse MoE models**, and preserving **100% needle-in-a-haystack recall** — with **zero training, zero calibration datasets, and zero model-weight modifications**.

Developed inside [bnk](https://github.com/christ-pher/bnk) on NVIDIA Volta (`sm_70`) GPUs and open-sourced as a clean, zero-dependency CUDA C++20 library ready to drop into **vLLM, llama.cpp, SGLang, TensorRT-LLM**, or custom inference engines.

---

## Live Multi-Architecture Results (2× NVIDIA Tesla V100 32GB)

| Model | Attention Architecture | Eval Depth | KV VRAM Compression | FP16 NLL (Top-1) | **`bnkv` NLL (Top-1)** | Mean KL vs FP16 | Max KL | Same Top-1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B** *(52L)* | Global NoPE GQA (`D=128`) | **32K** *(1,024 toks)* | **3.88×** | `1.85058` (`62.70%`) | **`1.85034`** (`62.70%`) | **`0.00003`** *(46× < Q8)* | **`0.0030`** *(72× < Q8)* | **`99.71%`** |
| **Muse-Glimmer-1.5-30B** *(52L)* | Global NoPE GQA (`D=128`) | **128K** *(512 toks)* | **3.88×** | `1.33065` | **`1.33064`** | **`0.00014`** | **`0.0070`** | **`99.22%`** |
| **Inkling-2-Mini** *(48 looped visits)* | Looped MoE + Rel-Bias + Sink (`D=128`) | **32K** *(1,141 toks)* | **3.88×** | `1.46710` (`65.91%`) | **`1.46692`** (`66.61%`)* | **`0.00275`** | **`0.17`** | **`97.81%`** *(> FP16 split-K!)* |
| **Qwen4-35B-A3B** *(256 experts)* | Hybrid DeltaNet + QSA Partial-RoPE (`D=256`) | **32K** *(1,129 toks)* | **3.94×** | `1.52107` (`62.89%`) | **`1.52866`** (`62.80%`) | **`0.00643`** *(1.7× < Q8)* | **`0.5172`** *(3.5× < Q8)* | **`96.46%`** *(> Q8 `96.10%`)* |
| **NemoChonk-Nano-95B** *(40 blocks)* | Hybrid GDP + MQA DSA Sparse (`D=256`) | **32K** *(1,131 toks)* | **3.94×** | `0.73630` (`85.06%`) | **`0.74019`** (`85.15%`) | **`0.00167`** | **`0.5242`** | **`99.20%`** |
| **DeepSeek-V4.1-Flash** *(384 experts)* | MLA Compressed Latent (`D=512`) | **16K** *(615 toks)* | **3.94×** | `0.87118` (`85.20%`) | **`0.87636`** (`85.20%`) | **`0.00224`** | **`0.2767`** | **`99.19%`** |

*\*Inkling-2-Mini shown at `tau=3e-4` (exceeds FP16 `nsplit=16 vs 32` control's `97.72%` Same Top-1; default `tau=1e-3` achieves `97.46%` at `+1.83 ms`).*

### Scaling up to 1M Context (Single Layer, V100 `sm_70`, `H=16, Hkv=1, D=128, T=5, tau=1e-3`)

| Context Length | FP16 TC Latency | **`bnkv` Latency** | `bnkv` / FP16 Speed | FP16 VRAM | **`bnkv` VRAM** |
|---:|---:|---:|---:|---:|---:|
| **32K** | `147.4 us` | **`244.6 us`** | `60%` | `16.0 MB` | **`6.2 MB`** |
| **128K** | `478.2 us` | **`621.8 us`** | `77%` | `64.0 MB` | **`18.5 MB`** |
| **256K** | `916.2 us` | **`1,114.8 us`** | `82%` | `128.0 MB` | **`35.0 MB`** |
| **524K** | `1,803.3 us` | **`2,124.2 us`** | `85%` | `256.0 MB` | **`68.0 MB`** |
| **1,048K (1M)** | `3,624.3 us` | **`4,096.4 us`** | **`88%`** | `512.0 MB` | **`134.0 MB`** |

- **128K Needle-in-a-Haystack** (unique passphrase buried at depth 50%, pos 65,536): **100% character-exact retrieval** (`CRIMSON-ZEPHYR-4729-APEX`).
- **Prefill Throughput** (with `8–32 MB` VRAM staging tile): **`935 tok/s`** vs native FP16's `943 tok/s` at 128K (**99.2% of native FP16 speed**, 100% bit-exact FP16 prefill).

---

## How `bnkv` Works (30-Second Overview)

See **[PAPER.md](PAPER.md)** for full mathematical proofs, negative results from our 3-model KV Physics X-Ray, and GPU kernel architecture.

Attention errors split into **two mathematically complementary regimes**:

1. **High-weight tokens ($p_i > \tau$ — needles, attention sinks, exact entity/syntax matches):**  
   Quantization error scales as $O(p_i \epsilon)$ and does *not* average out. By **Markov's Inequality**,
   $$\big|\{i \in [1, N] : p_i > \tau\}\big| \le \frac{1}{\tau}$$
   **independent of context length $N$** (whether $N = 16\text{K}$ or $N = 10\text{M}$). `bnkv` refines *only* these $O(1/\tau)$ tokens to **exact FP16** from a tiny `2 MB/layer` VRAM exact-token cache (`71%–88%` hit rate) backed by zero-copy UVA pinned host RAM (`~18–31 KB/step` PCIe on misses).
2. **Diffuse cold tail ($p_i \le \tau$):**  
   Every token in VRAM is **causally mean-centered** ($\mu_K, \mu_V$ frozen online from tokens `[16..512)`), **orthogonally rotated** via a warp-level Randomized Walsh-Hadamard Transform (RHT), and quantized to **4-bit optimal Gaussian Lloyd-Max** with a single folded unbiased FP16 scale (`D/2 + 2` bytes/row = **`3.88×` at `D=128`**, **`3.94×` at `D=256`**). Because RHT is orthogonal, the query is rotated *once* and the entire $O(N)$ scan runs directly in RHT space (`0` transforms inside the loop), while zero-mean cold-tail noise averages down by $O(1/\sqrt{N_{\text{eff}}})$.

A single exact algebraic delta update swaps out the coarse contribution of each $i \in S$ and swaps in its exact FP16 contribution — **100% GPU-autonomous and CUDA-Graph capturable**.

---

## Build & Run Standalone Verification

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=70   # or 80 / 86 / 89 / 90
cmake --build build -j
./build/test_bnkv
```

Works on **Volta (`sm_70`, with `mma.m8n8k4` Tensor Cores)** as well as **Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100`)**.

---

## Integrating `bnkv` Into Other Engines (vLLM, llama.cpp, SGLang, TensorRT-LLM)

`bnkv` has zero dependencies outside `libcudart` and drops cleanly behind any paged or contiguous KV cache interface:

1. **Allocate per-layer `bnkv::LayerBuf`:**
   - VRAM: `k_q4`, `v_q4` (`[max_ctx, Hkv, D/2]` uint8), `k_sc`, `v_sc` (`[max_ctx, Hkv]` half), `mu_k`, `mu_v` (`[Hkv, D]` float), and the fixed `~2 MB` exact-token cache (`cache_k/v/tag/stamp`).
   - Host RAM: `host_k`, `host_v` (`[max_ctx, Hkv, D]` half) allocated with `cudaHostAllocMapped | cudaHostAllocPortable`.
2. **Allocate one shared `bnkv::Scratch` per GPU** via `bnkv::scratch_bytes()` + `bnkv::scratch_bind()`.
3. **KV write path (prefill & decode):** Call `bnkv::store_kv(k, v, lb, T, Hkv, D, pos0_dev, pos0_val, stream, ldk, ldv)` after QK-norm/RoPE (supports strided fused-QKV buffers directly). Once `pos >= 512`, call `bnkv::freeze_mean_and_repack(lb, Hkv, D, 16, 512, pos, stream)` once per sequence.
4. **Prefill attention:** Stream `host_k/host_v` through a small (`8–32 MB`) VRAM staging tile into your existing FlashAttention kernel → **100% bit-exact FP16 prefill** with `<1%` overhead and zero persistent FP16 VRAM.
5. **Decode / speculative verify attention:**
   - Dense attention: `bnkv::attn_decode(q, lb, gate, out, T, H, Hkv, D, pos0_dev, pos0_val, scale, sc, tau, stream, bias)` (supports optional relative logit bias, virtual zero sink, strided `Q`, and interleaved `q|gate` via `bnkv::Bias`).
   - Sparse-selection attention (QSA / DSA): `bnkv::sparse_decode(...)`.
   - Fully CUDA-Graph capturable.
6. **Runtime quality dial (`tau`):** Set `BNKV_TAU=1e-3` (default) or `BNKV_TAU=3e-4` (near FP16 machine epsilon) without changing the KV storage format.

---

## License

MIT — see [LICENSE](LICENSE).
