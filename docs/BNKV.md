# bnkv: Universal KV-Cache Compression (`--kv-type bnkv`)

`bnkv` is `bnk`'s custom, universal KV-cache compression engine (**Progressive Residual Dual-Regime Exact Attention / PR-DREA**, plus zero-host E8-DSO modes). It compresses KV VRAM by **3.88×–4.49×** vs FP16 (**2×+ smaller than `--kv8`**) while matching or beating Q8 accuracy across **every single model family in `bnk`** — with **zero training, zero calibration files, zero weight modifications, and 100% needle-in-a-haystack recall**.

## KV Modes (`--kv-type` / `BNK_KV_TYPE`)

| Mode | Architecture | KV VRAM Ratio | Host RAM | Notes |
|---|---|---:|---:|---|
| **`bnkv`** *(default)* | **PR-DREA** (`WHT-4/4` + 16K Q8ResC LRU cache + Rotated `E8-32(4)` host residual) | **3.88×–3.94×** (+4× smaller cache) | **3.0× smaller** than FP16 | Best all-around long-context mode (`tau=3e-4`, higher precision than `bnko`) |
| **`bnkv3`** | **PR-DREA Compact** (`K4/V3` + 16K Q8ResC LRU cache + Rotated `E8-32(4)` host residual) | **4.41×–4.49×** (+4× smaller cache) | **3.0× smaller** than FP16 | Maximum VRAM compression for ultra-long / multi-slot contexts |
| **`bnko`** | **Original DREA** (`WHT-4/4` + 32K FP16 LRU cache + FP16 pinned host archive) | **3.88×–3.94×** | 1.0× FP16 | Original FP16-host DREA (`tau=1e-3`, exact FP16 host archive) |
| **`bnkv6`** | **Zero-Host E8-DSO 6+4** (`K64(4)/V64(4)` + RoPE-safe DiagBW, 35.03 dB SNR) | **2.51×–2.55×** | **0 B** | Pure VRAM, zero host RAM, zero Pass-2 refinement |
| **`bnkv5`** | **Zero-Host E8-DSO 45/32** (`K45(4)/V32(4)` + RoPE-safe DiagBW) | **2.84×–2.89×** | **0 B** | Pure VRAM, higher compression, zero host RAM |

## Usage

```bash
# Works across ALL bnk engines (Muse-Glimmer, Inkling-2, Qwen4/3.8 MoE & Dense, NemoChonk/Mistral-5, DeepSeek-V4.1)
./build/bnk run --model <model.gguf> --kv-type bnkv --ctx 524288 --gpus all

# Compact PR-DREA K4/V3 or pure-VRAM zero-host modes (e.g. on 2 or 3 V100s):
./build/bnk run --model <model.gguf> --kv-type bnkv3 --ctx 1048576 --gpus 0,1,2
./build/bnk run --model <model.gguf> --kv-type bnkv6 --ctx 524288 --gpus 0,1,2

# Or via environment variable:
BNK_KV_TYPE=bnkv ./build/bnk serve --model <model.gguf> --gpus all

# Optional runtime quality dial (default 3e-4 for bnkv/bnkv3, 1e-3 for bnko)
BNK_BNKV_TAU=3e-4 ./build/bnk run --model <model.gguf> --kv-type bnkv
```

## Live End-to-End Verification Across All `bnk` Engines (2× NVIDIA Tesla V100 32GB)

| Engine / Model | Architecture & Head Dim | Eval Depth | KV VRAM Ratio | FP16 NLL (Top-1) | **`bnkv` NLL (Top-1)** | Mean KL vs FP16 | Max KL | Same Top-1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B** (`src/muse/`) | Dense 3:1 SWA + 13 Global NoPE (`D=128`) | **32K** *(1,024 toks)* | **3.88×** | `1.85058` (`62.70%`) | **`1.85034`** (`62.70%`) | **`0.00003`** *(46× < Q8)* | **`0.0030`** | **`99.71%`** |
| **Muse-Glimmer-1.5-30B** (`src/muse/`) | Dense 3:1 SWA + 13 Global NoPE (`D=128`) | **128K** *(512 toks)* | **3.88×** | `1.33065` | **`1.33064`** | **`0.00014`** | **`0.0070`** | **`99.22%`** |
| **Inkling-2-Mini** (`src/inkling/`) | Looped MoE (48 visits), Rel-Bias + Sink (`D=128`) | **32K** *(1,141 toks)* | **3.88×** | `1.46710` (`65.91%`) | **`1.46692`** (`66.61%`)* | **`0.00275`** *(at noise floor)* | **`0.17`** | **`97.81%`** *(> FP16 split-K!)* |
| **Qwen4-35B-A3B** (`src/engine/`) | Hybrid DeltaNet + QSA Partial-RoPE (`D=256`) | **32K** *(1,129 toks)* | **3.94×** | `1.52107` (`62.89%`) | **`1.52866`** (`62.80%`) | **`0.00643`** *(1.7× < Q8)* | **`0.5172`** *(3.5× < Q8)* | **`96.46%`** *(> Q8's `96.10%`)* |
| **NemoChonk-Nano-95B** (`src/chonk/`) | Hybrid GDP + MQA DSA Sparse (`D=256`) | **32K** *(1,131 toks)* | **3.94×** | `0.73630` (`85.06%`) | **`0.74019`** (`85.15%`) | **`0.00167`** | **`0.5242`** | **`99.20%`** |
| **DeepSeek-V4.1-Flash** (`src/deepseek/`) | 384-Exp MoE + MLA Compressed Latent (`D=512`) | **16K** *(615 toks)* | **3.94×** | `0.87118` (`85.20%`) | **`0.87636`** (`85.20%`) | **`0.00224`** | **`0.2767`** | **`99.19%`** |
| **Qwen3.8 / 3.5 Dense** (`src/dense/`) | Partial-RoPE Dense Attention (`D=256`) | Verified via Qwen4 `BNK_NO_QSA=1` | **3.94×** | `0.80810` | **`0.80582`** | **`0.00305`** | **`0.25`** | **`98.63%`** |

*\*Inkling-2-Mini shown at `tau=3e-4` (beats FP16 `nsplit=16 vs 32` control's `97.72%` Same Top-1; default `tau=1e-3` achieves `97.46%`, `+1.83 ms` latency). On DeepSeek-V4.1, `bnkv` also frees VRAM directly into the GPU expert cache (`+7` resident experts at 32K, `+60+` at 256K).*

## Raw Decode Scaling (V100 `sm_70`, `H=16, Hkv=1, D=128, T=5, tau=1e-3`)

| Context Length | FP16 TC Latency | **`bnkv` Latency** | `bnkv` / FP16 Speed | FP16 VRAM (1 layer) | **`bnkv` VRAM (1 layer)** |
|---:|---:|---:|---:|---:|---:|
| **32K** | `147.4 us` | **`244.6 us`** | `60%` | `16.0 MB` | **`6.2 MB`** *(incl. 2 MB cache)* |
| **128K** | `478.2 us` | **`621.8 us`** | `77%` | `64.0 MB` | **`18.5 MB`** |
| **256K** | `916.2 us` | **`1,114.8 us`** | `82%` | `128.0 MB` | **`35.0 MB`** |
| **524K** | `1,803.3 us` | **`2,124.2 us`** | `85%` | `256.0 MB` | **`68.0 MB`** |
| **1,048K (1M)** | `3,624.3 us` | **`4,096.4 us`** | **`88%`** | `512.0 MB` | **`134.0 MB`** |

- **128K Needle-in-a-Haystack** (Muse-Glimmer-1.5-30B, depth 50%, pos 65,536): **100% character-exact retrieval** (`CRIMSON-ZEPHYR-4729-APEX`).
- **Prefill Throughput:** **99.2% of native FP16** (`935 vs 943 tok/s` at 128K on Muse; `2,136 tok/s` at 32K on Inkling-2-Mini) via `8–32 MB` VRAM staging tiles → **100% bit-exact FP16 prefill**.

## Implementation Files
- Universal CUDA kernels: [src/kernels/bnkv.h](../src/kernels/bnkv.h), [src/kernels/bnkv.cuh](../src/kernels/bnkv.cuh), [src/kernels/bnkv.cu](../src/kernels/bnkv.cu)
- DeepSeek MLA `D=512` fused kernel: [src/deepseek/ds_ops.cu](../src/deepseek/ds_ops.cu)
- Unit & scaling benchmark suite: [tests/test_bnkv.cu](../tests/test_bnkv.cu)
- Standalone MIT-licensed open-source package & full technical paper: [bnkv/README.md](../bnkv/README.md), [bnkv/PAPER.md](../bnkv/PAPER.md)
