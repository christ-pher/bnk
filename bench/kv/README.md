# K/V cache formats for Qwen4-35B-A3B (2026-12-12)

`--kv-type f16|q8|fp8|nvfp4` (or `BNK_KV_TYPE`) picks the cell format of the main engine's K/V cache
(src/kernels/kvq.cuh). Only Qwen4's 10 sparse-attention layers (and the MTP layer) keep a cache; the 30 DeltaNet layers
have fixed-size state. The indexer's key cache stays fp16 in every mode.

| format | bytes per attention row of 256 | vs fp16 | how |
|---|---|---|---|
| f16 | 512 | 1x | |
| q8 | 272 | 1.88x | int8, a fp16 scale per 32 (q8_0) |
| fp8 | 256 | 2x | E4M3, per-tensor scale 1 (vLLM's fp8 without calibrated scales) |
| nvfp4 | 144 | 3.56x | E2M1, an E4M3 scale per 16 values, per-tensor scale 1 |

## Why

vLLM's Qwen4 recipe says the model "is trained with quantization-aware training for a native NVFP4 KV cache" and
serves it with `--kv-cache-dtype nvfp4`. Qwen's own card, FP8 card and configs say nothing about K/V precision; the
claim has no source beyond vLLM (recipes.vllm.ai/Qwen/Qwen4-35B-A3B, vllm.ai/blog/2026-12-04-qwen4-35b-a3b).

## Bytes per token and context

Per token, GPU 1 holds 5 attention layers plus the MTP layer, each K + V rows (2 KV heads) plus the indexer's fp16
key (256 B) and its pooled float key (512 B per block of 4 tokens: 128 B a token):

| format | per layer | GPU 0 (5 layers) | GPU 1 (6) | tokens in the fp16 pool's budget (10.7 GiB on GPU 1) |
|---|---|---|---|---|
| f16 | 2,432 B | 12,160 | 14,592 | 786K (measured: peak 29.9 / 31.3 GB) |
| q8 | 1,472 | 7,360 | 8,832 | ~1.30M |
| fp8 | 1,408 | 7,040 | 8,448 | ~1.36M |
| nvfp4 | 960 | 4,800 | 5,760 | ~1.99M |

Configs: configs/examples/Qwen4-35B-A3B-UD-Q8_K_XL-NVFP4KV-{1M,896Kx2,448Kx4,384Kx2}.json, -FP8KV-640Kx2.json, -Q8KV-608Kx2.json (sized, not filled). fp16 stays the default (user's choice 2026-12-12).

## Long-context quality (kv_long.sh)

The first 8K / 32K / 128K tokens of a text read as a prompt, the next 2,048 scored through the decode path
(teacher-forced), KL over the fp16 run's top 64. Texts: bnk's docs (prose) and its CUDA/C++ source (code), newer than
the model. fp16 against itself: KL 0 (the runs repeat exactly). Decode forward 16-18 ms in every format.

| text | depth | q8 KL / same top-1 | fp8 | nvfp4 | NLL f16 / q8 / fp8 / nvfp4 |
|---|---|---|---|---|---|
| code | 8K | 0.0051 / 97.95% | 0.0071 / 97.90% | 0.0151 / 97.02% | 0.5509 / 0.5490 / 0.5533 / 0.5493 |
| code | 32K | 0.0033 / 99.07% | 0.0051 / 98.53% | 0.0113 / 97.95% | 0.3994 / 0.4001 / 0.3997 / 0.3960 |
| code | 128K | 0.0041 / 98.78% | 0.0064 / 98.09% | 0.0143 / 97.41% | 0.3972 / 0.4001 / 0.3977 / 0.4008 |
| prose | 8K | 0.0101 / 94.68% | 0.0143 / 94.33% | 0.0286 / 92.28% | 1.7716 / 1.7745 / 1.7699 / 1.7748 |
| prose | 32K | 0.0104 / 95.41% | 0.0144 / 94.68% | 0.0277 / 92.13% | 1.7721 / 1.7711 / 1.7707 / 1.7787 |
| prose | 128K | 0.0075 / 96.68% | 0.0109 / 95.95% | 0.0238 / 94.04% | 1.2903 / 1.2931 / 1.2940 / 1.3076 |

## Short-prompt quality (bnk_score --quick, 2026-12-12)

| | fp16 | nvfp4 | |
|---|---|---|---|
| GPQA Diamond (198) | 48.0% | 47.0% | -1.0 (not significant) |
| HLE multiple choice (513) | 14.8% | 15.0% | +0.2 |
| MMLU-Pro (2,000) | 61.4% | 60.2% | -1.2 (not significant) |
| all questions (2,711) | 51.6% | 50.7% | -0.9 (not significant) |
| expert-text NLL (418) | 1.2534 | 1.2554 | +0.2% (significant) |
| drift: same top-1 / KL | | 94.8% / 0.0268 | |

## Fill (NVFP4KV-896Kx2, 2026-12-12)

Two 903,650-token needle prompts at once (vault code at depth 0.5): both FOUND, reads 296-303 s each (~3,000 tok/s
at that depth), peak 30,356 / 31,216 MiB of 32,768 (the fp16 384Kx2 full pool: ~29.9 / 31.3 GB). 1.81M tokens of
context in VRAM, 2.3x today's 786K.

## bnk-bench (perf tool)

`bnk-bench` measures the per-mode performance matrix in one program run.

How it works:
- The model loads once.
- Per mode, only the per-conversation KV state rebuilds
  (`Engine::switch_kv_mode_realloc`). The weights stay resident.
- The tool then times a long prefill and a greedy decode at that depth.
  Production MTP settings apply unless `--draft 0` and no `--mtp` are passed.

It reports:
- KiB/token from the engine cell formula (the same number as the load banner,
  indexer included)
- GiB at context, per slot and for all slots
- Measured VRAM after load
- Prefill tok/s and decode tok/s
- MTP acceptance where drafting runs

Use:

```
bnk-bench --model M.gguf --tokens-file bench/kv/battery/prefill64k.ids
          [--kv-types f16,f16r,q8,fp8,nvfp4,bnkv,bnkv3,bnko,bnkv6,bnkv5]
          [--prefill 65536] [--decode 4096] [--out FILE] [normal engine flags...]
```

Scope:
- The KV-mode switch works only with the qwen4exp engine. Other engines
  refuse to run it.
- Results for 2026-12-29: `perf-2026-12-29.md` (Flash-Next, and the
  NemoChonk section inside it measured with `bnk run` in the same protocol
  shape).
