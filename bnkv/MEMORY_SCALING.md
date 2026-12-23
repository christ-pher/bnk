# KV-Cache Memory Scaling: 128K to 1M Context

This page breaks down exact KV-cache memory requirements from **128K to 1M (`1,048,576`) tokens** per conversation slot (total across GPUs), comparing native **FP16 (without `bnkv`)**, **Q8 (`q8_0`)**, and **`bnkv` (GPU VRAM + Pinned Host RAM)**.

## Formula

For a model with $L$ non-sliding-window attention layers, $H_{\text{kv}}$ KV heads per layer, head dimension $D \in \{128, 256\}$, context length $N$, and rotated FP16 exact-cache capacity $C = 80 + 4 S_{\text{sets}}$ (default $S_{\text{sets}} = 8{,}192 \Rightarrow C = 32{,}848$ slots; compact $S_{\text{sets}} = 2{,}048 \Rightarrow C = 8{,}272$ slots):

- **Without `bnkv` (FP16 VRAM):** $L \cdot H_{\text{kv}} \cdot N \cdot 4D$ bytes
- **Q8 (`q8_0`) VRAM:** $L \cdot H_{\text{kv}} \cdot N \cdot 2(D + 2D/32)$ bytes
- **`bnkv` GPU VRAM:** $L \cdot H_{\text{kv}} \cdot \big[N \cdot (D + 4) + C \cdot (4D + 8)\big]$ bytes (compressed WHT-4b + rotated FP16 exact cache + tags/stamps; per-layer means add negligible $8 L H_{\text{kv}} D$ bytes)
- **`bnkv` Pinned Host RAM:** $L \cdot H_{\text{kv}} \cdot N \cdot 4D$ bytes (1x exact FP16 copy of non-SWA KV)

*Sliding-window, DeltaNet, and GDP recurrent layers have fixed state sizes and do not grow with context length. For $K$ concurrent slots, multiply every value by $K$.*

---

## Qwen4-35B-A3B

10 QSA attention layers (`Hkv=2, D=256`, K+V; `20 KiB/tok` FP16). Add `+10%` if the optional 1-layer MTP drafter is enabled (`22.00 GiB` FP16 at 1M).

| Context | FP16 VRAM (No `bnkv`) | Q8 VRAM | `bnkv` VRAM (32K cache) | `bnkv` VRAM (8K cache) | GPU VRAM Saved (32K / 8K) | `bnkv` Host RAM |
|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 2.50 GiB | 1.33 GiB | **1.27 GiB** (1.97x) | **0.79 GiB** (3.15x) | 1.23 / 1.71 GiB | 2.50 GiB |
| **256K** | 5.00 GiB | 2.66 GiB | **1.90 GiB** (2.63x) | **1.43 GiB** (3.50x) | 3.10 / 3.57 GiB | 5.00 GiB |
| **512K** | 10.00 GiB | 5.31 GiB | **3.17 GiB** (3.15x) | **2.70 GiB** (3.71x) | 6.83 / 7.30 GiB | 10.00 GiB |
| **768K** | 15.00 GiB | 7.97 GiB | **4.44 GiB** (3.38x) | **3.97 GiB** (3.78x) | 10.56 / 11.03 GiB | 15.00 GiB |
| **1M** | 20.00 GiB | 10.62 GiB | **5.71 GiB** (3.50x) | **5.24 GiB** (3.82x) | **14.29 / 14.76 GiB** | 20.00 GiB |

---

## Inkling-2-Mini

8 global NoPE attention layers (`Hkv=8` total across TP=2, `D=128`, K+V; `32 KiB/tok` FP16).

| Context | FP16 VRAM (No `bnkv`) | Q8 VRAM | `bnkv` VRAM (32K cache) | `bnkv` VRAM (8K cache) | GPU VRAM Saved (32K / 8K) | `bnkv` Host RAM |
|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 4.00 GiB | 2.12 GiB | **2.05 GiB** (1.95x) | **1.29 GiB** (3.11x) | 1.95 / 2.71 GiB | 4.00 GiB |
| **256K** | 8.00 GiB | 4.25 GiB | **3.08 GiB** (2.60x) | **2.32 GiB** (3.45x) | 4.92 / 5.68 GiB | 8.00 GiB |
| **512K** | 16.00 GiB | 8.50 GiB | **5.14 GiB** (3.11x) | **4.38 GiB** (3.65x) | 10.86 / 11.62 GiB | 16.00 GiB |
| **768K** | 24.00 GiB | 12.75 GiB | **7.21 GiB** (3.33x) | **6.44 GiB** (3.72x) | 16.79 / 17.56 GiB | 24.00 GiB |
| **1M** | 32.00 GiB | 17.00 GiB | **9.27 GiB** (3.45x) | **8.51 GiB** (3.76x) | **22.73 / 23.49 GiB** | 32.00 GiB |

---

## NemoChonk-Nano-95B

8 MQA DSA attention layers (`Hkv=1, D=256`, K+V; `8 KiB/tok` FP16).

| Context | FP16 VRAM (No `bnkv`) | Q8 VRAM | `bnkv` VRAM (32K cache) | `bnkv` VRAM (8K cache) | GPU VRAM Saved (32K / 8K) | `bnkv` Host RAM |
|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 1.00 GiB | 0.53 GiB | **0.51 GiB** (1.97x) | **0.32 GiB** (3.15x) | 0.49 / 0.68 GiB | 1.00 GiB |
| **256K** | 2.00 GiB | 1.06 GiB | **0.76 GiB** (2.63x) | **0.57 GiB** (3.50x) | 1.24 / 1.43 GiB | 2.00 GiB |
| **512K** | 4.00 GiB | 2.12 GiB | **1.27 GiB** (3.15x) | **1.08 GiB** (3.71x) | 2.73 / 2.92 GiB | 4.00 GiB |
| **768K** | 6.00 GiB | 3.19 GiB | **1.78 GiB** (3.38x) | **1.59 GiB** (3.78x) | 4.22 / 4.41 GiB | 6.00 GiB |
| **1M** | 8.00 GiB | 4.25 GiB | **2.28 GiB** (3.50x) | **2.09 GiB** (3.82x) | **5.72 / 5.91 GiB** | 8.00 GiB |

---

## DeepSeek-V4.1-Flash

MLA compressed latent KV (`D=512`, shared K/V, ratio-2 compressed source layers, 8,192-slot rotated FP16 cache = `0.04 GiB` fixed overhead). Separate 128-dim FP16 indexer keys add `0.08 GiB` at 128K up to `0.63 GiB` at 1M in both FP16 and `bnkv`.

| Context | FP16 Latent VRAM (No `bnkv`) | Q8 Latent VRAM | `bnkv` Latent VRAM (8K cache) | GPU VRAM Saved | `bnkv` Host RAM |
|---:|---:|---:|---:|---:|---:|
| **128K** | 0.31 GiB | 0.16 GiB | **0.12 GiB** (2.6x) | 0.19 GiB | 0.31 GiB |
| **256K** | 0.63 GiB | 0.32 GiB | **0.20 GiB** (3.1x) | 0.43 GiB | 0.63 GiB |
| **512K** | 1.25 GiB | 0.64 GiB | **0.36 GiB** (3.5x) | 0.89 GiB | 1.25 GiB |
| **768K** | 1.88 GiB | 0.96 GiB | **0.52 GiB** (3.6x) | 1.36 GiB | 1.88 GiB |
| **1M** | 2.50 GiB | 1.28 GiB | **0.67 GiB** (3.7x) | **1.83 GiB** | 2.50 GiB |

---

## Muse-Glimmer-1.5-30B

13 global NoPE GQA layers (`Hkv=2, D=128`, K+V; `13 KiB/tok` FP16).

| Context | FP16 VRAM (No `bnkv`) | Q8 VRAM | `bnkv` VRAM (32K cache) | `bnkv` VRAM (8K cache) | GPU VRAM Saved (32K / 8K) | `bnkv` Host RAM |
|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 1.62 GiB | 0.86 GiB | **0.83 GiB** (1.95x) | **0.52 GiB** (3.11x) | 0.79 / 1.10 GiB | 1.62 GiB |
| **256K** | 3.25 GiB | 1.73 GiB | **1.25 GiB** (2.60x) | **0.94 GiB** (3.45x) | 2.00 / 2.31 GiB | 3.25 GiB |
| **512K** | 6.50 GiB | 3.45 GiB | **2.09 GiB** (3.11x) | **1.78 GiB** (3.65x) | 4.41 / 4.72 GiB | 6.50 GiB |
| **768K** | 9.75 GiB | 5.18 GiB | **2.93 GiB** (3.33x) | **2.62 GiB** (3.72x) | 6.82 / 7.13 GiB | 9.75 GiB |
| **1M** | 13.00 GiB | 6.91 GiB | **3.77 GiB** (3.45x) | **3.46 GiB** (3.76x) | **9.23 / 9.54 GiB** | 13.00 GiB |

---

## Practical Sizing Notes

- **Asymptotic vs. effective compression:** Per-token compressed KV storage is strictly `3.88x` (`D=128`) or `3.94x` (`D=256`, `D=512`) smaller than FP16. Including the fixed rotated FP16 exact cache, total GPU VRAM compression is `2.0x` (32K cache) or `3.1x` (8K cache) at 128K, climbing to `3.5x - 3.8x` at 1M context.
- **Choosing cache size:** Default `cache_cold_sets = 8192` (32K slots/KV head) minimizes cold-miss PCIe bursts on long multi-turn conversations. Setting `cache_cold_sets = 2048` (8K slots/KV head) cuts fixed cache VRAM by 4x with near-identical accuracy and 93% to 95% of FP16 single-layer decode speed up to 1M.
- **Host RAM trade-off:** Host RAM scales 1:1 with native FP16 KV (2.5 GiB at 1M on DeepSeek MLA, 8 GiB on NemoChonk, 13 GiB on Muse, 20 GiB on Qwen4, 32 GiB on Inkling). On servers with 128 to 256+ GB of system DRAM, offloading exact backup to pinned RAM frees 6 to 23 GiB of scarce GPU HBM per 1M slot while preserving FP16-class accuracy and +0.3% to +3.0% end-to-end decode overhead.
