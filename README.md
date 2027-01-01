# bnk

**Fast local inference for large language models on NVIDIA V100s.** bnk is an inference engine written from
scratch for the Volta GPU (sm_70), the generation that newer engines have left behind, with an OpenAI- and
Anthropic-compatible server and a live dashboard. It runs mixture-of-experts models far larger than VRAM by
splitting them across the GPUs, host RAM and the CPU, and serves several agents at once with their conversations
kept between turns.

Six engines, one server:

* **Inkling 2 Mini**: Thinking Machines' looped MoE, entirely in VRAM, up to its native **1M-token context**
* **Qwen3.8-Flash-Next & Qwen4-35B-A3B**: 35B–80B-class MoEs, experts resident in VRAM or tiered across VRAM, RAM and the CPU
* **Mistral 5 Nano (NemoChonk-Nano-95B-A7B)**: 95B MXFP4 hybrid Gated DeltaProduct + sparse-MQA (DSA) MoE, pipelined across GPUs (with automatic hybrid VRAM/RAM offloading on 16 GB cards)
* **Muse-Glimmer-1.5-30B**: Meta's 30B dense 3:1 SWA+NoPE hybrid, tensor parallel over two cards, up to its native **1M-token context**
* **Qwen3.8-27B**: the dense hybrid model, tensor parallel over two cards
* **DeepSeek-V4.1-Flash**: 763B-class MoE (native MXFP4 `DeepSeek-V4.1-Flash-1214` across three V100s + host RAM, its Engram tables read from NVMe)

Every engine drafts with its own speculative-decoding head, and all six model families (Inkling, Qwen, Mistral 5 Nano, Muse-Glimmer, and DeepSeek) read **images**.

**Contents:** [Best numbers](#best-numbers) · [Quick start](#quick-start) · [Requirements](#requirements) ·
[Models](#models) · [Using it](#using-it) · [Your own settings](#your-own-settings) · [How it works](#how-it-works) ·
[Troubleshooting](#troubleshooting) · [Documentation](#documentation)

## Best numbers

Measured on **three Tesla V100 PCIe 32 GB** (96 GB VRAM total; no NVLink: peer-to-peer over PCIe 3.0, cards capped at 150 W), an
AMD EPYC 7402 (24 cores), **256 GB of DDR4**, Ubuntu 24.04, CUDA 12.8. *(2-GPU tensor-parallel models—Inkling, Muse-Glimmer, Qwen3.8-27B—and earlier 2-GPU baseline rows were measured on two of those V100s; pipelined MoE engines also ship 3×V100 presets.)*

| Model | Run it | Decode | Prompt reading | Context |
|---|---|---|---|---|
| **Inkling 2 Mini** UD-Q8_K_XL | `./run.sh inkling` | **~100 tok/s** code, ~78 prose (served, temperature 1); two agents ~100-105 tok/s together | **2,169 tok/s** at 32K, 1,774 at 120K | 262K (or 2 × 1M `bnkv`) |
| ↳ one engine per GPU | `./run.sh inkling --ink-split-gpu` (or `BNK_INK_SPLIT_GPU=1`) | two agents **~140 tok/s together** (tensor parallel: ~104); one agent ~76 (tensor parallel: ~87) | each agent's prompt read on its own GPU, in parallel | 128K per conversation, one conversation per GPU |
| ↳ at its native context | `./run.sh inkling-1m` | 27 tok/s at 1M of context | a 998K-token prompt in 27 min (613 tok/s), its needle found | **1,048,576**, replies up to 65,536 tokens |
| **Qwen3.8-Flash-Next** IQ3_S | `./run.sh iq3_s` | **153 tok/s** at 4K of context, 115 at 64K (greedy); ~106 served | **2,930 tok/s** (64K in 22 s); a follow-up turn starts in **0.5 s** | 256K |
| Qwen3.8-Flash-Next UD-IQ3_XXS | `./run.sh ud-iq3_xxs` | as IQ3_S (NLL 1-5% lower) | as IQ3_S | 256K |
| Qwen3.8-Flash-Next Q8_0 | `./run.sh flash-q8` (`flash-q8-3gpu` on 3×V100) | **~69 tok/s** served on 2×V100 (temperature 1; **85.0 tok/s** pbench steady-state with separated Q8_0 R-layout), two agents ~93-97 together; `flash-q8-3gpu` raises VRAM residency from ~44% to ~75% | **1,606 tok/s** at 64K, 1,707 at 128K, 1,673 at 246K (most experts streamed from RAM); a ~250-token follow-up in 1.3 s, ~2.5K in 5.7 s | 256K |
| **Qwen4-35B-A3B** UD-Q8_K_XL | `./run.sh qwen4` (`qwen4-3gpu*` on 3×V100) | **145 tok/s** (greedy, MTP drafting); 132 at 123K of context | **3,929 tok/s** at 2.5K, 4,810 at 8K, 5,573 at 33K, 5,493 at 136K; a ~2.5K follow-up at 3,730 tok/s | **786K** on 2×V100; **4 × 384K** FP16 or **2 × 1M** Q8/`bnkv` on 3×V100 |
| **Mistral 5 Nano** MXFP4/Q8_0 | `./run.sh nano` (`nano-3gpu*` on 3×V100) | **189 tok/s** greedy, **169 tok/s** served (built-in MTP); two agents **239 tok/s** together (two-lane pipelined) | **3,991 tok/s** at 10.8K, **4,571 tok/s** at 20.5K (pipelined) | **256K × 2** FP16 on 2×V100; **256K × 4** FP16 or **512K × 4** `bnkv` on 3×V100 |
| **Qwen3.8-27B** Q8_0 (dense) | `./run.sh qwen27b` | **104 tok/s** (greedy, MTP drafting); 88-91 served | 1,333 tok/s at 3K, 970 at 64K | 256K |
| **Muse-Glimmer-1.5-30B** Q8_0 (dense) | `./run.sh muse` | **112-126 tok/s** (greedy code/math/prose, DFlash-2 `block=16`); **88 tok/s** served median (`102-134` code/math), 131-146 across 2-4 slots | **1,633 tok/s** at 4K, 1,583 at 16K, 1,434 at 64K, 1,224 at 128K (`+662 @ 64K` follow-up 1,064 tok/s) | **256K × 4** (or 2 × 1M) |
| **DeepSeek-V4.1-Flash-1214** MXFP4 *(3×V100)* | `./run.sh ds-mxfp4-3gpu` | **46.5–48.7 tok/s** greedy (code/prose, CUDA-graphed DSpark `--draft 5`..`7`, zero-spill AVX2 MXFP4 + 3×V100 P2P) | **1,010 tok/s** at 8K (hybrid EP3), **1,616** at 32K, **2,472** at 128K, **2,507** at 256K | **256K × 2** (FP16 MLA KV) |

"Greedy" is the engine on its own with deterministic decoding; "served" goes through the HTTP server with the
model's default sampling, which is what a chat client sees. Decode includes speculative decoding with each model's
own drafter. How each number was measured, and every earlier version's: `docs/ROADMAP.md`, `docs/HISTORY.md`.

**Correctness** is checked against llama.cpp's reference implementation (logits token by token; Inkling: NLL 2.113
against llama.cpp's 2.110), and every speed change has to keep the output: speculative decoding emits exactly the
tokens of plain decoding, a conversation parked in RAM and brought back emits exactly what it would have without
the interruption, and conversations decoded together emit exactly what each emits alone.

## Quick start

On a machine with one, two, or three V100s, Ubuntu 22.04 or 24.04:

```bash
git clone https://github.com/christ-pher/bnk.git
cd bnk
./quickstart.sh
```

`quickstart.sh` picks the model for the machine (two or more V100s: Inkling 2 Mini, a 23 GB download; one V100 with 64 GB
of RAM or more: Qwen3.8-Flash-Next IQ3_S, 84 GB), runs `./setup.sh`, downloads the model, starts the server in the
background and asks it a first question:

```
bnk is running (inkling, PID 12345)
  Dashboard and chat:  http://192.168.1.20:8080
  OpenAI API:          http://192.168.1.20:8080/v1      Anthropic API: http://192.168.1.20:8080
```

* `setup.sh` asks before it changes anything. Without an NVIDIA driver it offers to install the driver and CUDA
  12.8, then asks for a **reboot**: reboot and run `./quickstart.sh` again.
* `./quickstart.sh iq3_s` picks a model yourself, `--port 8081` another port, `--yes` answers every question.
* Later, start a model in a terminal with `./run.sh` (a list to pick from) or `./run.sh inkling`.

## Requirements

| | |
|---|---|
| GPU | NVIDIA V100 (sm_70), 32 GB. Supports **1–3 V100s**: Flash-Next IQ3_S runs on one; Inkling, Muse-Glimmer, and Qwen3.8-27B run TP=2 on two; Qwen4, Mistral 5 Nano, and Flash-Next Q8_0 pipeline across 2 or **3 V100s** (Mistral 5 Nano also supports 2 × 16 GB V100s via automatic hybrid VRAM/RAM offloading); native MXFP4 DeepSeek-V4.1-Flash-1214 runs on **3 × 32 GB V100s** (96 GB VRAM). Other GPUs are untested. |
| Driver, CUDA | NVIDIA 570 or newer, **CUDA 12.x** (CUDA 13 dropped the V100). `setup.sh` installs both on Ubuntu 22.04/24.04. |
| RAM | Inkling, 27B, Muse-Glimmer: modest (their weights live in VRAM). Mistral 5 Nano (2–3 × 32 GB): modest (64 GB if offloading on 16 GB cards). Flash-Next IQ3_S: 64 GB (its 47 GB of experts are page-locked). Flash-Next Q8_0: 192–256 GB. DeepSeek-V4.1-Flash-1214 MXFP4 (3×V100): **256 GB** (~205 GB host experts + parking). |
| CPU | x86_64 with AVX2. |
| Disk | the model (23–300+ GB; native MXFP4 DeepSeek-V4.1-Flash-1214 + Engram ~410 GB), plus ~6 GB for Flash-Next's MTP draft layer. |

On **one V100** Flash-Next serves the experts the card cannot hold from RAM, on the CPU: ~60 tok/s decode (measured
at v0.1; `docs/HISTORY.md`) and 1,455 tok/s on a 16K prompt (IQ3_S, v0.6.10).

## Models

| `./run.sh` | Model | Download | Notes |
|---|---|---|---|
| `inkling` | [Inkling 2 Mini UD-Q8_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (Unsloth) | 23 GB | two slots, 262K; drafter and vision encoder in the download (`docs/INKLING-PLAN.md`); presets: `inkling-1m` (1 × 1M FP16), `inkling-bnkv` (2 × 1M `bnkv`) |
| `inkling-1m` | the same files (an example config) | | one slot, 1,048,576-token context, replies up to 65,536 tokens |
| `iq3_s` | [Qwen3.8-Flash-Next GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (ISTA-DASLab) | 84 GB | the default on one V100; MTP drafter built by `./setup.sh --mtp` |
| `ud-iq3_xxs` | [Qwen3.8-Flash-Next UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (Unsloth) | 84 GB | the same size and speed as IQ3_S, NLL 1-5% lower |
| `flash-q8` | [Qwen3.8-Flash-Next Q8_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (Unsloth) | 188 GB | near-lossless; ~44% resident on 2×V100, or `flash-q8-3gpu` (~75% resident, 3-PCIe prefill, `bnkv6`) on 3×V100 |
| `qwen4` | [Qwen4-35B-A3B UD-Q8_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (Unsloth) | 63 GB | every weight in VRAM, 22 GB n-gram table in RAM; 2×V100 presets in `configs/examples/`: `qwen4-384k` (2 × 384K), `qwen4-256k3` (3 × 256K), `qwen4-196k` (4 × 196K), `qwen4-128k` (6 × 128K), `qwen4-bnkv` (1 × 1M), `qwen4-bnkv-768k` (2 × 768K), plus `qwen4-q8kv-608k`, `qwen4-fp8kv-640k`, `qwen4-fp4kv-*`; **3×V100 presets:** `qwen4-fp16-4x384k` (4 × 384K FP16), `qwen4-3gpu-fp16` (2 × 512K FP16), `qwen4-3gpu-q8kv` (2 × 1M Q8), `qwen4-3gpu` (2 × 1M `bnkv`); MTP drafter via `tools/build_mtp.py` (`bench/qwen4/PLAN.md`) |
| `nano` | [Mistral 5 Nano MXFP4/Q8_0](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral / NVIDIA) | 55 GB | 95B-A7B hybrid GDP + sparse-MQA MoE with built-in MTP & Pixtral vision (`docs/NEMOCHONK.md`); converted via `tools/convert_nemochonk.py`; presets: `nano-q8` (3 × 256K Q8), `nano-400k`, `nano-16gb` (2 × 16 GB offload), `nano-bnkv` (2 × 512K), and **3×V100:** `nano-3gpu-fp16` (4 × 256K FP16), `nano-3gpu` (4 × 512K `bnkv`) |
| `qwen27b` | [Qwen3.8-27B Q8_0](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (Unsloth) | 29 GB | dense, tensor parallel (`docs/DENSE.md`); `qwen27b-kv8`: 8-bit KV, four slots |
| `muse` | [Muse-Glimmer-1.5-30B Q8_0](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) (Unsloth) | 35 GB | dense 3:1 SWA+NoPE hybrid, TP=2 + DFlash-2 Q4_K_M + ViT-G/14 vision (`docs/MUSE.md`); 4 × 256K FP16 KV; `muse-1m` (2 × 1M), `muse-512k` (4 × 512K), `muse-1m4` (4 × 1M Q8 KV) |
| `ds-mxfp4-3gpu` | [DeepSeek-V4.1-Flash-1214 MXFP4](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (DeepSeek) | ~300 GB + Engram | **3×V100** native MXFP4 (`14/14/12` split, 2 × 256K FP16 MLA KV, adaptive 2-block DSpark-1214 `--draft 7`, vision, Engram tables on NVMe); converted via `tools/convert_deepseek41.py` (`docs/DEEPSEEK.md`, `docs/DSPARK.md`) |

```bash
./models.sh list                    # the models, and which are downloaded
./models.sh download inkling        # download one (resumes, checks every SHA-256)
./models.sh download iq3_s --dir /data/models    # into a folder of your choice (remembered)
./models.sh add SomeOrg/Some-Model-GGUF --include 'IQ4_XS/*' --alias some    # a model of your own
```

Models go to the Hugging Face cache (`~/.cache/huggingface/hub`), so a model already downloaded with `hf` is found
as it is; `--dir` puts them in a folder of your own instead. Gated models need `.venv/bin/hf auth login` after
accepting the model's terms on its page. Supported architectures: `qwen4exp` (Flash-Next, Qwen4-35B-A3B, and
fine-tunes), `qwen35` (the dense Qwen3.8), `deepseek41` (DeepSeek-V4.1-Flash), `inkling2_loop` (Inkling 2 Mini),
`nemochonk` (Mistral 5 Nano), and `muse-glimmer` (Muse-Glimmer-1.5-30B);
`./run.sh /path/to/model-00001-of-0000N.gguf` runs one without a config.

## Using it

```bash
./run.sh inkling                                     # serve a model (Ctrl-C stops it)
./run.sh nano --port 8081 --slots 3 --kv8            # first-class CLI flags work on any config or .gguf
./run.sh nano --kv8 --cache-gib 7.5,10.5 --threads 22  # per-GPU VRAM expert cache + CPU offload (e.g. 2x16 GB V100)
```

Common flags (pass directly to `./run.sh MODEL ...` without editing configs): `--port`, `--ctx`, `--slots`,
`--gpus`, `--split`, `--kv8`, `--kv-type`, `--cache-gib`, `--threads`, `--offload`, `--no-mtp`, `--effort`,
`--park-gib`, `--vram-reserve-gib`, `--adapt-every`, `--adapt-swaps`, `--no-graphs`. Full reference:
`docs/REFERENCE.md`.

**Dashboard** at `http://<machine>:8080`: decode and prompt speeds, drafting, GPUs, memory, every conversation
(generating, waiting, parked), requests, the engine log, and a chat panel.

**APIs:** OpenAI `POST /v1/chat/completions` and `/v1/completions` (streaming, tools, `reasoning_content`, images
as `image_url`), OpenAI Responses `POST /v1/responses` (streaming, function / custom / namespaced tools, reasoning
items, `previous_response_id`; for Codex CLI: `docs/RESPONSES-API.md`), Anthropic `POST /v1/messages` (images as
`image` blocks), `GET /v1/models`. Any OpenAI- or Anthropic-compatible client or agent works: point it at
`http://<machine>:8080/v1` (or the root for Anthropic).

```bash
curl localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

**Thinking** is on by default. `GET /v1/models` and `GET /api/stats` dynamically advertise each loaded model's
native reasoning levels (and optional numeric range, e.g. `1–100` for DeepSeek or `0–99` for Inkling), which the
dashboard's chat panel renders directly. Requests can pass either a model's native level or OpenAI's
`"reasoning_effort"` (`none`/`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `on`, or `1–100`), translated
to the model's own scale; `"chat_template_kwargs": {"enable_thinking": false}` turns it off.

**Hot-loadable abliteration.** Qwen4 and DeepSeek configs support lazy-loading an 8–20 KiB rank-1 `.bnka` direction
vector on demand (`--ablit-vec` / `POST /api/ablit/load`) with 0% overhead on the regular model (`docs/ABLIT-HOTLOAD.md`).

**Several agents at once.** Up to `--slots` conversations decode together in one batch; more wait their turn.
Every conversation keeps its state between turns (on the GPU, or parked in host RAM), so a follow-up turn reads
only its new tokens, and a long prompt being read does not freeze the others.

**API keys.** Off by default. The dashboard's **Security** page turns the key requirement on and off and makes
keys: **admin** (the dashboard and everything) and **user** (the API at `/v1` only, for sharing). Clients send
`Authorization: Bearer <key>` or `x-api-key`; the dashboard signs in with an admin key once. Locked out:
`.venv/bin/python -m serve.security new-key me` (or `disable`) on the server, live without a restart. Behind
Cloudflare Tunnel or another reverse proxy, failed keys lock out only their sender. The whole guide, lockout
recovery and Cloudflare setup included: **`docs/SECURITY.md`**.

Every option, environment variable, the config format, the engine's command line and the benchmark tools:
`docs/REFERENCE.md`.

## Your own settings

Each model's default config is a file in `configs/`; its variants (other slot layouts, longer contexts, presets for
one card) are in `configs/examples/`, run by name the same way (`./run.sh qwen4-128k`) and offered under
their model in `./run.sh`'s picker (a model first, then its config). **Put your changes in `configs/local/`**, which git ignores: updates never
conflict with them, and an override there works on a default and on an example alike. A `configs/local/<name>.json` with a shipped config's name holds only the keys you change and is
merged over it; a new name is a model of your own (`./models.sh add` writes there). For example, a shorter context
and a lower temperature for Inkling, in `configs/local/Inkling-2-Mini-UD-Q8_K_XL.json`:

```json
{
  "sampling": { "temperature": 0.7 },
  "server_args": ["--model-id", "Inkling-2-Mini", "--max-tokens", "16384", "--slots", "2", "--ctx", "131072"]
}
```

Details: `configs/local/README.md`, `configs/examples/README.md`. If you edited a file in `configs/` itself before v0.6.8, move your changes into
`configs/local/` and run `git checkout configs/` before pulling.

## How it works

* **Tiered experts (Flash-Next, DeepSeek, NemoChonk).** The dense weights and the hottest experts live on the GPUs,
  every expert in page-locked RAM; Q8_0 MoE layers are stored directly in GPU-native separated R-layout in host RAM
  for zero-repack direct PCIe DMA (chunk-yielded so background swaps never starve MTP drafting), coalesced tensor-core
  staged prefill, and 2-pass linear-sweep AVX2 CPU kernels. The resident set follows the routing as you use it.
* **Universal `bnkv` KV-cache compression (`--kv-type bnkv`, `docs/BNKV.md`, standalone MIT library in `bnkv/`).**
  Progressive Residual Dual-Regime Exact Attention (PR-DREA) compresses KV VRAM by **3.88×–4.49×** vs FP16 (with a
  4× smaller Q8ResC hot cache and 3× smaller rotated E8 host residual, plus zero-host `bnkv6`/`bnkv5` modes) across
  every engine in `bnk` — enabling 512K–1M+ multi-slot contexts with near-FP16 accuracy and zero calibration.
* **Native AVX2 tokenization (`toks`, `docs/TOKS.md`).** All supported tokenizer families (`qwen35`, `qwen4`,
  `inkling2`/`gpt-4o`, `joyai-llm`, and `tekken`) run bit-exact through `toks` AVX2 kernels (3–41× faster than Python).
* **Multi-GPU (2–3 V100s).** Flash-Next, Qwen4, DeepSeek, and Mistral 5 Nano split their layers across **2 or 3 cards**
  as a pipeline with direct P2P copies and VMM peer registration (plus 3-GPU hybrid EP3 / elastic prefill helper for
  DeepSeek); Qwen3.8-27B, Inkling, and Muse-Glimmer run tensor parallel across two cards (half of every layer on each
  card, partial sums exchanged by direct GPU-to-GPU copies; Inkling also supports `--ink-split-gpu` for one independent
  engine per GPU).
* **Speculative decoding** with each model's own draft head (MTP, DSpark, DFlash-2) plus prompt-lookup drafts,
  verified in one pass, with exact rejection sampling: the output distribution is the model's own.
* **Kernels for Volta.** Quantized weights repacked for coalesced loads, tensor-core (mma.m8n8k4) attention and
  expert GEMMs for prompts, CUDA graphs for decode, sampling on the GPU.
* **Conversations.** State is snapshotted where each turn begins and parked in RAM (DeepSeek: also on disk) when
  more conversations take turns than there are slots; a turn resumes in a fraction of a second.

The design in detail: `docs/ARCHITECTURE.md` (Flash-Next / Qwen4), `docs/DUAL-GPU.md`, `docs/DENSE.md`,
`docs/DEEPSEEK.md`, `docs/INKLING-PLAN.md`, `docs/NEMOCHONK.md`, `docs/MUSE.md`, `docs/VISION.md`.

## Troubleshooting

| Problem | What to do |
|---|---|
| "no working NVIDIA driver" on a distribution other than Ubuntu 22.04/24.04 | install the driver (570+) and the CUDA 12.8 toolkit from NVIDIA's site, reboot, run `./quickstart.sh` again |
| After installing the driver, `nvidia-smi` fails | reboot. With **Secure Boot** on, the first boot shows a blue "Perform MOK management" screen: *Enroll MOK*, *Continue*, the password the install asked for, reboot (missed it: `sudo mokutil --import /var/lib/shim-signed/mok/MOK.der`, reboot). Or turn Secure Boot off. |
| "CUDA 13 cannot target the V100" | install `cuda-toolkit-12-8` beside it; `setup.sh` finds `/usr/local/cuda-12.8` (or `--cuda DIR`) |
| The build fails | the end of `build-cmake.log` names the error; a compiler older than g++ 12 is the usual cause |
| "this model is gated" | accept the terms on its Hugging Face page, `.venv/bin/hf auth login`, download again |
| A download stopped | run the same command again: finished files are kept |
| The server exits at start, out of memory | not enough RAM or VRAM for the model (see [Requirements](#requirements)); a smaller model, or a shorter `--ctx` |
| "port 8080 is in use" | another server is running: `./quickstart.sh --port 8081` or `./run.sh MODEL --port 8081` |
| "no draft model at ..." | the model runs without speculative decoding: `./setup.sh --mtp` builds Flash-Next's; DeepSeek's DSpark: `docs/DSPARK.md` |
| `no model '...'` from `run.sh` | `./models.sh list` shows the names and aliases |
| The dashboard is missing (the APIs still work) | run `./setup.sh` again; it rebuilds `serve/web/dist` |

Questions and bug reports: [GitHub issues](https://github.com/christ-pher/bnk/issues).

## Documentation

| | |
|---|---|
| `docs/REFERENCE.md` | every option, environment variable, the config format, the engine CLI, tools and tests |
| `docs/ROADMAP.md` | what was measured, what changed, what is next |
| `docs/HISTORY.md` | what each version changed, with the numbers of the time |
| `docs/ARCHITECTURE.md`, `DUAL-GPU.md`, `THIRD-V100.md` | the Flash-Next engine; multi-GPU (2–3 V100) pipelines and 3-V100 architecture |
| `docs/INKLING-PLAN.md`, `DENSE.md`, `DEEPSEEK.md`, `DSPARK.md`, `NEMOCHONK.md`, `MUSE.md` | the other five engines and DeepSeek's drafter |
| `docs/BNKV.md`, `bnkv/` | universal `bnkv` KV-cache compression (PR-DREA / zero-host E8-DSO) and standalone MIT library |
| `docs/TOKS.md` | native AVX2 `toks` tokenization across all model families |
| `docs/VISION.md`, `VOICE.md`, `ABLIT-HOTLOAD.md`, `RESPONSES-API.md`, `SECURITY.md`, `NVFP4.md`, `EXPERT-MIX.md`, `LORA.md`, `SERVICE.md` | images, 2+1 voice split (`LLaDA3.0-Live`), hot-loadable abliteration, Responses API, API keys, NVFP4, mixed experts, LoRA, systemd service |

Repository: `src/` the engines and kernels (`core`, `kernels`, `cpu`, `engine` for Flash-Next / Qwen4, `dense`,
`deepseek`, `inkling`, `chonk`, `muse`, `vision`, `server`), `serve/` the HTTP server and dashboard, `configs/` the
models, `tools/` the CLI and model tools, `tests/` kernel tests and benchmarks, `third_party/ggml` (MIT).

## Credits

The models are Qwen's, DeepSeek's, Thinking Machines', Mistral / NVIDIA's, and Meta's; the quantizations
ISTA-DASLab's and Unsloth's. bnk
vendors [ggml](https://github.com/ggml-org/ggml) (MIT) for its CPU quantization formats and GGUF parser, and uses
[llama.cpp](https://github.com/ggml-org/llama.cpp) as its numerical reference. Thanks to everyone who reports issues
and sends fixes.
