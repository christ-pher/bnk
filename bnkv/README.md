# bnkv

Dual-Regime Exact Attention (DREA) for 3.9x KV-cache compression with near-zero accuracy loss.

`bnkv` is a standalone, zero-dependency CUDA C++20 library that reduces KV-cache VRAM by 3.88x to 3.94x relative to FP16 (about 2x smaller than Q8) while keeping attention accuracy close to FP16 across dense, GQA, MQA, partial-RoPE, looped MoE, block-sparse, and MLA models. It requires no training, no calibration data, and no changes to model weights.

Originally developed for [bnk](https://github.com/christ-pher/bnk) on NVIDIA Volta (`sm_70`) GPUs and extracted here as a self-contained static library (`libbnkv.a`) for integration into custom or open-source inference engines (vLLM, llama.cpp, SGLang, TensorRT-LLM).

## Evaluation Summary (2x NVIDIA Tesla V100 32GB)

End-to-end teacher-forced evaluation against exact FP16 baselines on five models spanning different attention designs:

| Model | Attention Design | Eval Context | KV VRAM Ratio | FP16 NLL (Top-1) | bnkv NLL (Top-1) | Mean KL vs FP16 | Max KL | Same Top-1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (52L) | Global NoPE GQA (D=128) | 32K (1,024 toks) | 3.88x | 1.85058 (62.70%) | 1.85034 (62.70%) | 0.00003 | 0.0030 | 99.71% |
| Muse-Glimmer-1.5-30B (52L) | Global NoPE GQA (D=128) | 128K (512 toks) | 3.88x | 1.33065 | 1.33064 | 0.00014 | 0.0070 | 99.22% |
| Inkling-2-Mini (48 looped visits) | Looped MoE, Rel-Bias + Sink (D=128) | 32K (1,141 toks) | 3.88x | 1.46710 (65.91%) | 1.46692 (66.61%)* | 0.00275 | 0.17 | 97.81% |
| Qwen4-35B-A3B (256 experts) | Hybrid DeltaNet + QSA Partial-RoPE (D=256) | 32K (1,129 toks) | 3.94x | 1.52107 (62.89%) | 1.52866 (62.80%) | 0.00643 | 0.5172 | 96.46% |
| NemoChonk-Nano-95B (40 blocks) | Hybrid GDP + MQA DSA Sparse (D=256) | 32K (1,131 toks) | 3.94x | 0.73630 (85.06%) | 0.74019 (85.15%) | 0.00167 | 0.5242 | 99.20% |
| DeepSeek-V4.1-Flash (384 experts) | MLA Compressed Latent (D=512) | 16K (615 toks) | 3.94x | 0.87118 (85.20%) | 0.87636 (85.20%) | 0.00224 | 0.2767 | 99.19% |

Notes:
- On Muse-Glimmer 32K, Q8 (`q8_0`) measured Mean KL 0.00138, Max KL 0.2176, and 98.34% Same Top-1; `bnkv` is 46x lower in Mean KL and 72x lower in Max KL at half the VRAM.
- On Qwen4-35B-A3B 32K, Q8 measured Mean KL 0.01084, Max KL 1.8044, and 96.10% Same Top-1; `bnkv` is 1.7x lower in Mean KL and 3.5x lower in Max KL.
- *Inkling-2-Mini is shown at `tau=3e-4` (an FP16 split-K control comparing `nsplit=16` vs `32` measured 97.72% Same Top-1 due to 48-visit MoE routing flips). At default `tau=1e-3`, Inkling achieves 97.46% Same Top-1 with +1.83 ms decode overhead.
- 128K needle-in-a-haystack on Muse-Glimmer-1.5-30B (passphrase at depth 50%, pos 65,536): exact character retrieval (`CRIMSON-ZEPHYR-4729-APEX`).
- 128K prefill throughput on Muse-Glimmer-1.5-30B (16K-token / 8 MB VRAM staging tile, exact FP16 prefill): 935 tok/s vs 943 tok/s native FP16 (99.2%).

### Single-Layer Decode Scaling (V100 `sm_70`, `H=16, Hkv=1, D=128, T=5, tau=1e-3`)

| Context Length | FP16 TC Latency | bnkv Latency | bnkv / FP16 | FP16 VRAM (1L) | bnkv VRAM (1L) |
|---:|---:|---:|---:|---:|---:|
| 32K | 147.4 us | 244.6 us | 60% | 16.0 MB | 6.2 MB |
| 128K | 478.2 us | 621.8 us | 77% | 64.0 MB | 18.5 MB |
| 256K | 916.2 us | 1,114.8 us | 82% | 128.0 MB | 35.0 MB |
| 524K | 1,803.3 us | 2,124.2 us | 85% | 256.0 MB | 68.0 MB |
| 1,048K (1M) | 3,624.3 us | 4,096.4 us | 88% | 512.0 MB | 134.0 MB |

`bnkv` VRAM includes the fixed 2 MB per-layer exact-token cache.

## Method Overview

See [PAPER.md](PAPER.md) for the full analysis, empirical findings, and kernel details.

Attention quantization error behaves differently across two token regimes:

1. **High-weight tokens ($p_i > \tau$):** Sinks, local window tokens, and sharp retrieval hits contribute directly as $p_i \Delta v_i$ and do not average out. By Markov's inequality,
   $$\big|\{i \in [1, N] : p_i > \tau\}\big| \le \frac{1}{\tau}$$
   independent of sequence length $N$. `bnkv` refines these $O(1/\tau)$ tokens to exact FP16 using a small (~2 MB/layer) GPU-resident direct-mapped cache (71% to 88% hit rate) backed by mapped pinned host RAM (typically 18 to 31 KB/step over PCIe on misses).
2. **Diffuse cold tail ($p_i \le \tau$):** All tokens in VRAM are causally mean-centered ($\mu_K, \mu_V$ frozen online from tokens `[16..512)`), rotated with a warp-level Randomized Walsh-Hadamard Transform (RHT), and quantized to 4-bit Gaussian Lloyd-Max with one optimal linear FP16 scale per vector (`D/2 + 2` bytes per row: 3.88x at `D=128`, 3.94x at `D=256`). Because RHT is orthogonal, `q` is transformed once and the full $O(N)$ scan runs in RHT space with no per-token transforms, while zero-mean quantization noise averages down as $O(\sqrt{\tau})$.

An exact algebraic delta update subtracts each refined token's coarse contribution and adds its exact FP16 contribution in the same CUDA Graph, with no host synchronization.

## Build and Test

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=70   # or 80, 86, 89, 90
cmake --build build -j
./build/test_bnkv
```

On `sm_70` (Volta), `bnkv` dispatches `mma.m8n8k4` Tensor Core kernels for `D=128` multi-row decode. On other architectures (`sm_75` through `sm_100`), it automatically selects the portable warp-level kernels.

## Integration Guide

`bnkv` depends only on `libcudart` and exposes a small C++20 API in [include/bnkv.h](include/bnkv.h):

1. **Allocate `bnkv::LayerBuf` per attention layer:**
   - VRAM: `k_q4`, `v_q4` (`[max_ctx, Hkv, D/2]` `uint8_t`), `k_sc`, `v_sc` (`[max_ctx, Hkv]` `half`), `mu_k`, `mu_v` (`[Hkv, D]` `float`), and the fixed exact-token cache (`cache_k`, `cache_v`, `cache_tag`, `cache_stamp`).
   - Host RAM: `host_k`, `host_v` (`[max_ctx, Hkv, D]` `half`) allocated with `cudaHostAllocMapped | cudaHostAllocPortable`.
2. **Allocate one `bnkv::Scratch` per GPU** using `bnkv::scratch_bytes()` and `bnkv::scratch_bind()`.
3. **KV writes (prefill and decode):** Call `bnkv::store_kv(k, v, lb, T, Hkv, D, pos0_dev, pos0_val, stream, ldk, ldv)` after QK-norm/RoPE (optional row strides `ldk`/`ldv` accept fused QKV buffers directly). Once `pos >= 512`, call `bnkv::freeze_mean_and_repack(lb, Hkv, D, 16, 512, pos, stream)` once per sequence.
4. **Prefill attention:** Stream `host_k`/`host_v` through an 8 to 32 MB VRAM staging tile into standard FlashAttention for bit-exact FP16 prefill without keeping FP16 KV caches in VRAM.
5. **Decode and speculative verify attention:**
   - Dense attention: `bnkv::attn_decode(q, lb, gate, out, T, H, Hkv, D, pos0_dev, pos0_val, scale, sc, tau, stream, bias)`. Optional relative logit bias, virtual zero sink, strided `Q`, and interleaved `q|gate` layouts are configured through `bnkv::Bias`.
   - Sparse-selection attention (block-sparse or top-k sparse): `bnkv::sparse_decode(...)`.
   - Both entry points are CUDA-Graph capturable.
6. **Runtime precision control:** Override `BNKV_TAU` (default `1e-3`; e.g., `3e-4` for tighter tolerance) or pass `tau` directly without re-encoding stored KV caches.

## License

MIT. See [LICENSE](LICENSE).
