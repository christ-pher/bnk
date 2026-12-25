# Meta Muse-Glimmer-1.5-30B (`src/muse/`, v0.7.8)

Support for Meta's **Muse-Glimmer-1.5-30B** (`unsloth/Muse-Glimmer-1.5-30B-GGUF`, GGUF architecture `muse-glimmer`)
with native **DFlash-2** (`block_size = 16`) speculative decoding on `2 × Tesla V100 32 GiB` (`sm_70`, PCIe P2P,
150 W power limit).

## Architecture

* **Dimensions:** 52 layers, `E = 6656`, `FF = 19968`, `H = 32`, `Hkv = 2` (16:1 GQA), `D = 128`, `V = 202,048`,
  1M native context.
* **3:1 Hybrid Attention:** 39 sliding-window layers (`n_swa = 2048`, interleaved NORM RoPE `theta = 500,000`) +
  13 global NoPE layers (`il = 3, 7, ..., 51`, no RoPE).
* **Norms & Gating:** Scaleless RMSNorm (`eps = 1e-5`) immediately after `token_embd`, per-head QK-norm (`qk_scale_factor`
  folded into `attn_q_norm.weight`), attention output gate `attn_out * sigmoid(attn_gate @ attn_inp)`, sandwich
  post-norms (`eps = 1e-8`, `+1` folded at GGUF conversion), and `logit_scale (0.19612)` + `tanh` softcap (`20.0`).
* **Tokenizer & Chat:** `inkling2` (`o200k` / GPT-4o regex with `ignore_merges = true`, accelerated by `toks` AVX2 in
  `serve/tokenizer_json.py`), `MuseGlimmerParser` (`to=self` reasoning, `to=commentary`, `to=user`, `<atem:function_calls>`
  tool calls, `<|eot|>` stop, `reasoning_effort` `low` / `medium` / `high` / `xhigh`).

## Engine (`src/muse/`)

* **TP=2 Tensor Parallelism (`muse_model.*`, `muse_engine.*`):** Splits `H`, `Hkv`, `FF`, and `output.weight` across
  both V100s (`13.12 GiB/GPU`); keeps `token_embd.weight` (`1.33 GiB`) in portable pinned host RAM shared across ranks.
* **Hybrid KV Cache:** Fixed compact ring buffers for the 39 SWA layers (`79.2 MiB/slot/GPU`) + elastic VMM
  (`ElasticBuf`) for the 13 global layers (`6.50 KiB/tok/GPU` FP16, `3.45 KiB/tok/GPU` `--kv8`). Multi-turn
  checkpoints snapshot/restore the 2,048-token SWA ring across wrap-around.
* **Volta Kernels (`muse_ops.cu`):**
  * Fused TP all-reduce (direct P2P FP16 push via `muse_f32_to_f16_v`) + post-norm (`1e-8`) + residual add + next
    pre-norm (`1e-5`) + `ActQ8` (decode) or FP16 (prefill), eliminating ~260 launches per forward.
  * Volta Tensor-Core (`mma.m8n8k4` + `mma884_rr`) D=128 FlashAttention (`<8,2>` split-KV decode with dynamic
    active-split skip and fused `ActQ8` combine; `<16,1>` single-CTA 16-head prefill writing directly to FP16).
  * Stacked `gate|up` + `muse_swiglu_strided_f16` prefill (`pf_max = 2048`), 2D strided logit softcap, multi-GPU CUDA graphs.
* **DFlash-2 Drafter (`muse_dflash.*`):** Loads Unsloth's llama.cpp `"dflash"` GGUF (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`,
  `1.88 GB`) directly with no conversion copy on disk, slices `fc.weight` into 5 tap projections (`[1, 13, 25, 37, 49]`)
  in-memory, converts BF16 conv/selector weights to `Q8_0` R-layout and codebooks to FP16, reuses `MuseEngine`'s
  already-split TP=2 LM head with zero head VRAM duplication (`1.46 GiB` GPU 0 + `550 MiB` GPU 1), uses Volta TC
  non-causal FlashAttention (`muse_dflash_attn_tc`), windowed 2K prefill taps, and multi-GPU CUDA graphs.
* **Vision Encoder (`src/vision/`, projector `muse-glimmer-1.5`):** Loads `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`
  (50-layer ViT-G/14, `E = 1536`, `F = 8960`, 16 heads, `D = 96`, temporal patch sum `w0 + w1`, bilinear `32×32`
  position table, 1-indexed 2D RoPE `w|h`, block-diagonal `32×32` sparse window attention on 37/50 layers + global on
  every 4th & last layer via Volta `mma884` `D = 96` FlashAttention `muse_flash_attn_d96_k`, channel-outer `2×2` pixel
  shuffle, and 3-layer exact-erf GELU projector to `6656`). Weights stay in page-locked host RAM (`3.66 GiB`, parallel
  BF16→FP16 load in `~4.0 s`) and stream layer-by-layer; scratch is borrowed from GPU 0's `VramBudget` during encode
  and released immediately after. Embeddings are injected into both TP ranks before Muse's scaleless `embd_norm`;
  images are wrapped in `<|image_start|>` ... `<|image_end|>` (`serve/vision.py` `muse_glimmer_size`, LANCZOS resize
  to multiples of `28`, up to 4,096 tokens).
  * Verified vs FP32 NumPy reference: `224×168` `cos mean = 0.999966`, multi-window `504×476` `cos mean = 0.999849`.
  * Single V100 @ 150 W encode times: `224×168` (48 tok) `298 ms`, `504×476` (306 tok) `301 ms`, `896×896` (1,024 tok)
    `509 ms`, `1792×1008` (2,304 tok) `1.33 s`, `1792×1792` (4,096 tok max) `2.92 s`.

## Configs

| Alias | Config | Slots × Context | KV | Notes |
| --- | --- | --- | --- | --- |
| `muse`, `glimmer` | `configs/Muse-Glimmer-1.5-30B-Q8_0.json` | 4 × 256K | FP16 | Default: TP=2 + DFlash-2 Q4_K_M (`draft=15, min_p=0.35`) |
| `muse-1m` | `configs/examples/Muse-Glimmer-1.5-30B-Q8_0-1M.json` | 2 × 1M | FP16 | Native 1M context |
| `muse-512k` | `configs/examples/Muse-Glimmer-1.5-30B-Q8_0-512Kx4.json` | 4 × 512K | FP16 | High-concurrency long context |
| `muse-1m4` | `configs/examples/Muse-Glimmer-1.5-30B-Q8_0-KV8-1Mx4.json` | 4 × 1M | Q8 | 4M aggregate tokens in VRAM |

## Verified Speed & Accuracy (`2 × V100 32 GiB`, 150 W)

* **Accuracy (1,066 tokens):** `T=8`/`T=16` vs FP16-act reference mean KL `0.00000` (`99.91%` top-1; `BNK_MUSE_TP_F16=0`
  is `0.0000` KL / `100.00%` top-1); DFlash-2 greedy matches non-speculative `255/255` tokens bit-for-bit (`BNK_GEMV_MMA_MIN=1`).
* **No-drafter decode:** `18.58 ms/fwd` (`53.4 tok/s`, `758 GB/s` sustained HBM2 bandwidth); `T=16` verify `42.52 ms`.
* **Greedy decode + DFlash-2 (`draft=15, min_p=0.35`, `low`/`medium` effort):** **125.9 tok/s** math (`4.88 tok/round`),
  **118.2 tok/s** code (`4.54 tok/round`), **112.2 tok/s** prose (`4.05 tok/round`); `ab_decode.py` (`xhigh` reasoning):
  **85.1 tok/s** median (peak `109.4 tok/s`).
* **Served `T=1.0, top_p=0.95, top_k=64`:** **88.0 tok/s** median across 8 prompts (`134.1 tok/s` math, `103.7 tok/s` C++,
  `101.5 tok/s` Python); **69.6 tok/s** sustained at `70K` coding-agent context (`98–99%` prefix reuse, `1.34 s` avg follow-up TTFT).
* **Multi-slot concurrent (DFlash-2 on all slots):** **131.1 tok/s** aggregate (2 slots), **146.4 tok/s** aggregate (4 slots).
* **Prefill (DFlash-2 active):** `1.3K: 1,401` · `4.5K: 1,405` · `16.2K: 1,395` · `30K: 1,317` · `60K: 1,168` · `125K: 943 tok/s`.
* **Needle-in-a-Haystack (FP16 KV, depth `0.50`):** `60K` **FOUND** (`82.4 tok/s` decode), `125K` **FOUND** (`87.9 tok/s` decode).
