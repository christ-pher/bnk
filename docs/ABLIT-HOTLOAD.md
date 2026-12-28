# Hot-loadable abliterated Qwen4 & DeepSeek-V4.1 (`--ablit-vec`, `POST /api/ablit/load`)

Runs the regular base model (`Qwen4-35B-A3B` or `DeepSeek-V4.1-Flash`) by default with **0.00% overhead**,
and hot-loads Huihui's abliteration (`Qwen4-35B-A3B-abliterated` / `DeepSeek-V4.1-Flash-abliterated`) on
demand into the running engine without restarting, duplicating weights, consuming VRAM, or evicting regular
conversations.

## Why 8–20 KiB replaces 37–38 GB copied shards

In both Huihui abliterations, every patched residual-output weight matrix obeys the exact rank-1 output
projection:

$$W' = (I - \alpha \, u u^T) W$$

with a single shared unit vector $u \in \mathbb{R}^{n_{\text{embd}}}$ across all patched layers:

| Model | Patched tensors in GGUF | Layers | `n_embd` | `.bnka` size | `alpha` | Layer `min \|cos\|` | Runtime site |
|---|---|---|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B** (`Engine`) | 87 tensors (`attn_output`, `ssm_out`, `ffn_down_shexp`, `ffn_down_exps`; 8.82 GB) | 3–31 (29) | 2048 | **8.0 KiB** | `1.600` | `0.999998` | `out_` + `moe_out_` |
| **DeepSeek-V4.1-Flash-1214** (`DsEngine`) | 42 tensors (`attn_output_b`, `ffn_down_shexp`, Q8_0; 5.4 GB XOR patch) | 8–28 (21) | 5120 | **20.0 KiB** | `4.297` | `0.999997` | `out_` + `shared_out_` |

Applying $y \leftarrow y - \alpha (u \cdot y)\, u$ in FP32 right after the corresponding projection reproduces
Huihui's abliteration directly on top of the base weights — without the re-quantization noise introduced by
patching Q8_0 tensors in place (`~0.75%` on DeepSeek-1214's Q8_0 dense weights).

## Properties

- **Extra VRAM**: 8 KiB/GPU (Qwen4) or 20 KiB/GPU (DeepSeek). Full context window is preserved.
- **Overhead on regular model**: **0.00%** (decode CUDA graphs are keyed on `any_ablit`, so regular requests
  run zero extra kernels; measured `KL = 0.00000`, `100.00%` top-1 match on Qwen4).
- **Overhead when abliterated**: **< 1%** (`+0.15 ms` on a `16.5 ms` 5-row Qwen4 forward on 2x V100).
- **Hot-load / hot-unload latency**: **~2–12 ms** (no restart, no weight swap, no PLE/Engram/vision/drafter reload).
- **Concurrency & KV isolation**: Slots, parked conversations (RAM and DeepSeek disk), prefix forks, and
  dashboard conversations are tagged by `(generation, alpha)`. Regular and abliterated conversations never
  collide in KV reuse, can decode concurrently in the same batched forward pass on multi-slot configs, and
  regular conversations survive hot-load and hot-unload untouched.

## Usage

### 1. Automatic via `./run.sh` (all Qwen4 and DeepSeek configs)

```sh
./run.sh qwen4-384k-ple16    # serves Qwen4-35B-A3B + hot-loadable Qwen4-35B-A3B-abliterated
./run.sh ds-mxfp4-3gpu-fp16  # serves DeepSeek-V4.1-Flash-1214-MXFP4 + hot-loadable ...-abliterated
```

On first run, `./run.sh` automatically extracts `~/.cache/bnk/ablit-qwen4-35b-a3b.bnka` or
`~/.cache/bnk/huihui/ablit-deepseek-v4.1-flash-1214.bnka` from your cached Huihui abliterated GGUF / XOR patch
if missing (set `BNK_ABLIT=0` to disable).

Manual extraction:
```sh
.venv/bin/python tools/extract_ablit.py \
  --base /path/to/BASE-00001-of-0000N.gguf \
  --abl  /path/to/ABL-00001-of-0000N.gguf \
  --out  ~/.cache/bnk/ablit-model.bnka
```

### 2. Selecting regular vs abliterated per request

Works across `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages`:
- Regular (default): `"model": "Qwen4-35B-A3B"` or `"DeepSeek-V4.1-Flash-1214-MXFP4"` (or omitted)
- Abliterated (auto hot-loads on first call):
  - Qwen4: `"model": "Qwen4-35B-A3B-abliterated"` (aliases: `qwen4-abl`, `qwen4-huihui`)
  - DeepSeek: `"model": "DeepSeek-V4.1-Flash-1214-MXFP4-abliterated"` (aliases: `ds-1214-abl`, `ds-mxfp4-abl`, `deepseek-abliterated`, `deepseek-abl`)
- Optional per-request `"ablit_alpha"` overrides the projection strength.

### 3. Explicit runtime control API

```sh
curl http://localhost:8080/api/ablit
curl -X POST http://localhost:8080/api/ablit/load -H 'Content-Type: application/json' -d '{"alpha": 1.6}'
curl -X POST http://localhost:8080/api/ablit/unload -H 'Content-Type: application/json' -d '{}'
```

### 4. CLI verification (`bnk run` / `bnk nll` / `bnk score`)

```sh
./build/bnk nll --model /path/to/base.gguf --ablit ~/.cache/bnk/ablit-qwen4-35b-a3b.bnka --tokens-file ...
```
