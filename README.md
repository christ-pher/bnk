# bnk

A from-scratch inference engine for **Qwen3.8-Flash-Next-class mixture-of-experts models** (`qwen4exp`) on a
single **NVIDIA V100** with lots of host RAM. The model does not fit in VRAM, so bnk splits it across tiers: the
dense weights and the hottest experts live on the GPU, every expert lives in pinned system RAM, misses are computed
by the CPU during decoding, and experts stream over PCIe while a prompt is read.

With **two (or more) V100s** the model's layers are split between them (a pipeline): two 32 GB cards hold every
expert, so the CPU leaves the decode path and prompts are read on both cards at once (`docs/DUAL-GPU.md`).

It also runs the **dense Qwen3.8 models** (`qwen35`: Qwen3.8-27B) through a second engine that keeps every weight
in VRAM, tensor parallel over the two cards (`docs/DENSE.md`): Q8_0 at 104 tok/s with its own MTP drafter.

Since v0.5.0 it runs **DeepSeek-V4.1-Flash** (`deepseek41`, 763B parameters, 384 experts) through a third engine
(`docs/DEEPSEEK.md`): ISTA-DASLab's 2-bit GSQ-RCO builds on the two V100s and 192 GB of RAM, the 110 GB Engram
tables read from the NVMe, experts split between VRAM and RAM without a copy, the resident set following the routing while serving (v0.6.0), conversations parked in RAM and kept on disk across restarts (v0.6.1), two conversation slots and faster sampling and drafting (v0.6.2), prompts over 2,048 tokens read correctly and the
drafter's hot experts on the GPU (v0.6.5); 30-45 tok/s decode, 1,000-1,250 tok/s on long prompts.

Since v0.6.3 (v0.6.4: a fix) it runs **Inkling 2 Mini** (`inkling2_loop`, Thinking Machines' looped MoE: 24 layers, the core run three
times, 48 layer visits a token) through a fourth engine (`docs/INKLING-PLAN.md`): Unsloth's UD-Q8_K_XL in VRAM,
tensor parallel over the two V100s, with the model's own DSpark drafter; ~78 tok/s prose, ~101 code (temperature 1),
a 262K context and two conversation slots, batched into one forward (v0.6.5: two agents ~100 tok/s together);
prompts ~2,170 tok/s at 32K and ~1,770 at 120K (v0.6.7, twice v0.6.6's). `./run.sh inkling`, or `./run.sh inkling-1m`
for its native 1,048,576-token context (one slot, replies up to 65,536 tokens).

All four read **images** too (screenshots, mockups, documents) when the model's vision encoder is downloaded: OpenAI
`image_url` parts and Anthropic `image` blocks, also in tool results (`docs/VISION.md`; DeepSeek since 2026-10-28).

On top of that: speculative decoding with the model's own MTP layer, a 256K context whose memory is lent to the
expert cache until it is needed, **several agents served at once** (their conversations decoded together in one
batch, and parked in host RAM between turns so a turn reads only its new tokens), a thinking-loop guard, an
OpenAI- and Anthropic-compatible server, and a live dashboard.

It is built for, and measured on, this machine:

| Component | Specification |
|---|---|
| GPU | Tesla V100 32 GB (PG500-216, sm_70), HBM 889 GB/s measured |
| CPU | AMD EPYC 7402, 32 vCPUs (AVX2, no AVX-512) |
| RAM | 128 GB DDR4, ~99 GB/s measured at 24 threads |
| Link | PCIe 3.0 x16, 13.1 GB/s host-to-device measured |
| OS / CUDA | Ubuntu 24.04, driver 580, CUDA 12.8 (CUDA 13 dropped sm_70) |

**Contents:** [Quick start](#quick-start) · [Performance](#performance) · [How it works](#how-it-works) ·
[Models](#models) · [Setup in detail](#setup-in-detail) · [Using it](#using-it) ·
[Troubleshooting](#troubleshooting) · [Repository](#repository) · [Limitations](#limitations)

## Quick start

On a fresh Ubuntu 22.04 or 24.04 machine with a V100 and at least 64 GB of RAM:

```bash
git clone https://github.com/christ-pher/bnk.git
cd bnk
./setup.sh --mtp
```

`setup.sh` asks before it changes anything. On a machine without the NVIDIA driver it offers to install the
driver and CUDA 12.8, then tells you to reboot; **reboot and run `./setup.sh --mtp` again** to finish. At the end
it offers to download the default model (84 GB). Then:

```bash
./run.sh            # pick a model from the list (or: ./run.sh iq3_s)
```

and open `http://<this machine's IP>:8080` for the dashboard. The OpenAI-compatible API is at `/v1`, the
Anthropic one at the root. The first start takes about a minute. Details, options and problems:
[Setup in detail](#setup-in-detail) and [Troubleshooting](#troubleshooting).

## Performance

All numbers were measured on the machine above. "Greedy" runs decode deterministically with a warm expert cache;
"served" runs go through the HTTP server with each model's default sampling (`configs/`), which is what a chat
client sees.

### Qwen3.8-27B (dense) on the two V100s

`unsloth/Qwen3.8-27B-GGUF` Q8_0 (27 GiB, every weight in VRAM) through the dense engine (`docs/DENSE.md`): the
model's layers are the Flash-Next blocks without the experts, so the same kernels run it. Its layer outputs match
llama.cpp's fp32 path within ~1% (the int8 activation quantization), same top token everywhere tested.

| Greedy, Q8_0 | Layer pipeline (`--gpus 0,1`) | Tensor parallel (`--tp 1`, the config's default) |
|---|---|---|
| Decode without drafting | 30.8 tok/s | **42.4 tok/s** |
| Decode with the model's MTP block drafting | 80.6 tok/s (3.4 tokens per round) | **104 tok/s** |
| 3,000-token prompt | 1,100 tok/s | **1,330 tok/s** |
| 12,000-token prompt | | **1,309 tok/s** (869 with the CUDA-core attention kernel) |
| 64K / 250K-token cold read | | 970 / 531 tok/s |
| Decode with drafting at 64K / 250K of context | | 85 / 54 tok/s |
| Served (sampled, thinking, 545-token answer) | | 87.5 tok/s |
| Served with DFlash2 (v0.4.3; sampled, thinking, 8 prompts x 2) | | **88-91 tok/s** (MTP: 70.8); NVFP4 27B 95.7 |

Decode is weight-bandwidth-bound (each card streams its 13 GB per forward); tensor parallelism lets both cards
stream at once, with 128 exchanges of the partial sums per forward in between: direct GPU-to-GPU copies (9.4 us
each) since v0.4.2, 23 us each through host memory before.

### What v0.6.0 changed: the DeepSeek expert cache follows the routing, and what a drafter would buy

The DeepSeek engine's expert placement was fixed at load from the routing counts of everything ever served, mostly the
coding agent: fresh code missed 52% of its experts, an essay 80%, against 11-27% inside the agent's own long session,
and every miss is a CPU expert read. The cache now adapts while serving by **exchange** (`ExpertCache::adapt_exchange`,
`docs/DEEPSEEK.md`): every 4 decode forwards each GPU moves its hottest non-resident experts into the slots of its
coldest resident ones; because a resident expert has no host copy here, the leaving expert first gets one in a spare
blob of the host store (a helper thread, from the mapped model file), then the slot is unmapped, refilled and mapped.
Measured on content the ranking never saw: an essay's misses 79% -> 29% within 500 tokens and 19.3 -> 29.7 tok/s; a
Python module 52% -> 20% and 24.5 -> 32-36 tok/s; likelihood and KL against the static placement within the engine's
run-to-run noise. `BNK_DS_ADAPT=0` keeps the old static placement. The routing-counts file is now capped
(`BNK_COUNTS_CAP`, halved past 2^28 routings) so the next start ranks by the recent workload.

Also: a bench that answers whether speculative decoding pays on a machine like this (`BNK_ORACLE`, `BNK_ORACLE_WS`:
teacher-forced verify windows of a fixed width, `docs/DEEPSEEK-NEXT.md`). With the static placement a verified row
cost 0.43 of a plain round, the extra token's CPU expert misses, which is why only prompt-lookup drafts ran; with the
exchange it costs 0.13-0.19, which makes DeepSeek's own DSpark draft head (3 MoE layers of 128 experts, in the official
safetensors) worth porting next: modelled x1.35-1.9 on code.

### What v0.5.2 changed: the DeepSeek prompt path on the tensor cores, decode's launches and a PCIe lane

The second performance pass over the DeepSeek engine (`docs/DEEPSEEK-NEXT.md` has the state and the plan). Prompts went
from 467 to 652 tok/s on 8,192 tokens (12.5 s, both cards in sequence) and read 16,000 tokens at 828 tok/s (two groups
pipelined over the cards); 2,048-token prompts stay PCIe-bound at ~290. Quality unchanged: the copy test after a
4,096-token prefix scores ppl 1.037, top-1 99.61%, on every build measured. Decode: 19-20 tok/s plain on the container's old 32-CPU set, 22.4 tok/s once the container had all 48 CPUs and the pool pinned one worker a core (44.7 ms a token: CPU experts 26.3, GPU kernels 21.4, the Engram rows 1.3) (the DeepSeek default now; `BNK_CPU_PIN=0` off); the PCIe lane is off by default (below).

* **Prompt attention on the tensor cores** (`attention_tc_k`, `BNK_DS_ATTN_TC=0` the fp32 kernel). The model has one
  shared KV head, so a token's 64 query heads attend to the same 640 rows (128 window + 512 selected): a block takes
  32 heads of one token, the rows go by in tiles of 32 staged once in shared memory for both products (S = Q K^T and
  O = P V through wmma), the online softmax rescales the O accumulators through a fragment row map read at the start,
  q in fp16 after a power-of-two scaling (logit error ~1e-4). 40 -> 9.5 ms per 2,048-token layer-chunk. Project Maya's
  three-phase Volta design with fp16 high + low parts came first and measured 17-21 ms: shared-memory traffic and 136
  block syncs per block; the fused single pass has ~80 with twice the heads a block.
* **A bubble the timeline found.** Each layer's MoE started ~51 ms after the routing: a 168 MB device-to-host copy of
  every token's FFN input for the CPU tasks, on the compute stream at 3.2 GB/s beside the expert stream, everything
  behind it waiting (~1 s per stage at 8K). The tokens with CPU tasks (a few hundred) are gathered compact on the
  device and only they go out: 507 -> 652 tok/s. The per-phase profiler (`BNK_DS_PF_PROF=1`) had hidden this behind a
  slow-looking stage 1 of its own making: it synchronizes after every phase.
* **Decode's launches** 48 -> 28 a layer (GPU kernel time 23.5 -> 21.4 ms a token): the grouped output projection as
  one block-diagonal GEMV (`GemvSplit::grp_rows`; 8 x (quantize + GEMV) before), the hyper-connection pre-mix +
  rmsnorm + quantization in one kernel, the Sinkhorn mixes' two kernels as one (the last of a token's 25 blocks runs
  the finish), rope + kv_prep as one, DeepSeek's routing + the plan as one. What is left on the GPU is near its floor:
  the dense GEMVs read ~145 MB of weights a layer (6.4 ms a token at HBM speed).
* **The PCIe lane for decode's missed experts** (`BNK_DS_PULL=P`, 0 off). In layer il, layer il + 1's router is applied
  to il's FFN input (Strata's guess: 86% of the picks are routed), its non-resident picks are pulled from the store's
  host memory (registered mapped; a 16-block kernel reads it at the link's 13 GB/s) into spare R-layout slots at the end
  of il + 1's cache region while il's FFN and il + 1's attention run, and the slot table is patched so the plan kernel
  finds them resident: the CPU is spared them (33 -> 26 ms a token at P = 1, 22 at P = 2). Non-blocking: the plan takes
  what has landed, a late pull costs the CPU an expert, never the GPU a stall (none late in any run). It is **off by default**: measured 17.6 tok/s against 19-20 with it off, so it ships off by default (`BNK_DS_PULL=1` turns it on). The trace says why: the routing + plan kernel writes the mailbox into host memory and fences it, and those writes queue behind the pull's saturating reads on the same link (26 -> 223 us a layer, even with the pull launched after the plan), and the repack on the side stream costs 170 us of SM time a layer. The CPU saving is real (33 -> 26 ms at one expert a layer, 22 at two); the GPU-side loss has to go first.
* **A bimodal host cost found late:** the Engram row gather took 2 ms a token in most runs and 50 ms in three (10 tok/s
  decode), by run rather than warming up. Not the NVMe (a cold 4 KB read is 113 us): the gather spawned 8 threads per
  token, and a thread placed beside a spinning pool worker waits out a scheduler slice. It runs on the pool's own
  spinning workers now (`CpuExpertPool::parallel`).
* **Measured and kept off:** Project Maya's signed-grid table variant of the IQ2_XXS CPU dot (`BNK_CPU_XXS_CT=1`; the
  "IQ2_XS" GGUF's experts are ~85% IQ2_XXS by bytes) is bit-exact but slower on this EPYC 7402 (0.44 vs 0.34 ms an
  expert: the 256 KB table shares Zen 2's 512 KB L2 with the weight stream); groups of 8 chunks for prompts
  (`BNK_DS_PF_CHUNKS=8`: 606 vs 828 tok/s at 16K, one group leaves the cards no overlap). The CPU pool is instruction
  bound (34 GB/s of weights against 8 channels of DDR4-2400), and the container sees 32 of the host's 48 logical CPUs
  covering 22 of 24 cores when the pass began; with all 48 and the pool pinned one worker a core (`cpu_order()`: one per physical core of the allowed set first) decode went 19-20 -> 22.4 tok/s. A non-spinning SMT pool is the untested CPU lever.
* Tools: `bench_ds_attn` times the attention kernel; `bnk run` prints the lane's pulled / routed / late counts;
  `tests/test_ds_gemv` covers the grouped GEMV, `tests/test_ds_ops` the kernels at both window sizes.

### What v0.5.1 changed: the DeepSeek prompt path and decode kernels

The first performance pass over the DeepSeek engine (`docs/DEEPSEEK-NEXT.md` has the state and the plan). Prompts went
from 111 to 279 tok/s on 2,048 tokens and from ~110 to 467 tok/s on 8,192 (end to end, both cards in sequence; quality
unchanged: the copy test after a 4,096-token prefix scores KL 0.02 against v0.5.0's logits, top-1 identical on 99.8% of
rows). Decode: 12.95 -> 17.0 tok/s plain (77 -> 59 ms per token; the GPU's share of a layer fell from 1 ms to 0.4 ms, the CPU
experts' 31-37 ms are now most of it), 32 tok/s when the output copies earlier text (prompt-lookup drafts, 4.7 tokens per verify window).

* **Layer-major prompt path** (Strata's trick for this model). A group of up to four 2,048-token chunks
  (`BNK_DS_PF_CHUNKS`) goes through each layer before the next, so a non-resident expert crosses PCIe once per layer
  per group instead of once per chunk; the ~260 non-resident experts of a layer (2.4 GB) stream through two 1 GiB
  staging buffers in waves, with the next layer's experts prefetched during this layer's attention from the next
  layer's router applied one layer early (its guess is right for nearly every expert a long chunk uses); the CPU pool
  takes what a cost model with measured PCIe and CPU constants says (little: the 2-bit CPU decode costs ~300 us per
  expert-token). Groups are pipelined over the two cards when a prompt has several.
* **Two things the profiler found.** `Gemm::run` converted strided inputs one row per launch: 16,000 launches per
  layer for the grouped output projection, 65 ms of host-bound time (one kernel now). And the copy engine serves
  copies in order: the compute stream's small transfers (routing tables, the CPU answer) queued behind the 2 GB expert
  prefetch and stalled the stream until the prefetch was through (a layer took 320 ms wall for 114 ms of kernels);
  those transfers are kernels over mapped pinned memory now.
* **Decode.** The attention kernel launched 8 blocks for one token, each walking 640 keys serially (0.5 ms per layer,
  20 ms per token): windows of up to 16 rows now use a block per (token, head) with the keys split over its 8 warps
  (0.08 ms). The Sinkhorn mixes read their 2 MB mixer matrix on one SM (85 us each, twice per layer): small windows
  spread the 24 dots over 25 blocks. The CPU pool claims work dynamically (`BNK_CPU_CHUNKS` 8 for this engine: a
  3-expert step 0.91 -> 0.64 ms) and quantizes only the tokens it has tasks for; Engram rows are read on 8 threads (a
  cold table costs ~100 us per row in NVMe page faults). Prompt-lookup drafting runs through a drafter that never
  drafts itself (`LookupOnlyDrafter`, `BNK_DS_LOOKUP=0` off): copying text decodes at 32 tok/s against 12.3.
* **Tried and dropped** (measured slower): IQ2 CPU kernels decoding 2 or 4 rows at once, SMT threads in the pool, a
  batched-keys fp32 attention for prompts (kept behind `BNK_DS_ATTN_BATCH=1`), prefetching by rank into both buffers
  (streams cold experts a chunk never uses). Not done: DSpark (Strata skips it where most experts live outside VRAM:
  verify rounds read 3.3x a token's bytes; measured here 2026-10-26: a verified row costs 0.43-0.48 of a plain round,
  `docs/DEEPSEEK-NEXT.md`), a tensor-core prompt attention (30 ms per layer-chunk today, the biggest
  GPU item left). Vision came later (2026-10-28, `docs/VISION.md`).
* Tools: `bench_ds_cpu` (the pool on real experts), `bench_ds_attn` (the attention kernel on a chunk),
  `BNK_DS_PF_PROF=1` (a per-phase line for every prompt group), `bnk run` prints the n-gram row and mailbox wait times.

### What v0.5.0 changed: DeepSeek-V4.1-Flash

A third engine, `src/deepseek/` (`docs/DEEPSEEK.md`; the handoff and plan in `docs/DEEPSEEK-NEXT.md`), for the GGUF
architecture `deepseek41`: 40 layers of latent attention with one shared 512-wide KV head, a 128-token sliding
window plus compressed KV (2:1 or 1:1) shared from four source layers and selected per query by an indexer (top
512, candidate blocks of 8 at layer 20), 4-stream hyper-connections mixed by 20 Sinkhorn iterations, 384 routed
experts (top 6, sqrt-softplus routing, a clamped SwiGLU) plus a shared one, and Engram: two hashed n-gram tables of
98 GB each, read 48 rows per token. The files are
[ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)
(IQ2_XS 155 GB, `./run.sh ds-xs`; ISTA's recommended IQ2_XXS does not load here, docs/DEEPSEEK-NEXT.md) with the shared
Engram file (110.6 GB, IQ4_NL) beside them.

Use `./run.sh ds-xs-v100` on two V100s to enable the long-prompt helper and both index optimizations.
The preset shares the routing history of `ds-xs` and enables the helper from 12,288 fresh tokens.

* **Memory plan.** The Engram tables stay memory-mapped on the NVMe (a token reads 48 rows of 144 bytes). The
  dense weights (2.7 + 2.9 GiB) go to the two cards as a layer pipeline split at layer 20 (the compressed-KV
  source stays with its consumers). The routed experts are placed *disjointly*: each card's cache takes the
  hottest ~4,900 experts straight from the file (no host copy), the pinned host arena holds only the other
  ~10,400 (90 GiB), the CPU computes those as in the Qwen engine (`ExpertStore` skip list, `ExpertCache` fill from
  the file). The cache is static; the routing counts of each session rank the next load.
* **Measured (IQ2_XS, two V100s):** decode 12.6-13.8 tok/s without a drafter; prompts 100-118 tok/s in batched
  chunks of up to 2,048 tokens (the chunk's window keys in a linear buffer, experts on the tensor cores: resident
  from the cache, the most-used others streamed into a 1 GiB staging arena per buffer, the rest on the CPU pool);
  prose perplexity 2.88; a passage repeated twice is copied with every token right (the compressed-KV path over
  336+ tokens). Load ~4 minutes. Strata 0.2.4 reports 5-11 tok/s on single 12 GB cards for the same files.
* **Kernels** (`src/deepseek/ds_ops.cu`, each checked against a CPU reference in `tests/test_ds_ops.cu`):
  Sinkhorn mixes, pre/post mixing, pair RoPE with YaRN (angles reduced in double), window + compressed attention
  with sinks and the query's rotation removed from the output, the compressor with its open-group state across
  windows, indexer scores, candidate blocks and top-k by radix select, the Engram gate, sqrt-softplus routing.
* **Server:** the tokenizer's `joyai-llm` pre-tokenizer (exact against DeepSeek's tokenizer.json), the model's
  DSML tool calls (it writes `<｜DSML｜ calls>`, not the template's `tool_calls`; both parse), thinking and
  `reasoning_effort` (1-100, low/high/max) through the GGUF's own template.
* The bug of the night: a new engine must call `ggml_cpu_init()`, or ggml's single-token `vec_dot` kernels (the
  CPU pool's path for an expert with one token) return zeros; decode scored ppl 17 against 3 for 8-token windows
  until found. `bnk hdump` now takes `BNK_HDUMP_T` / `BNK_HDUMP_T2` (two window sizes in one load) and the engine
  `BNK_DS_TRACE` for the next hunt. Not done yet: the DSpark drafter, prompt-path overlap of the two GPUs, vision (all
  three done since).

### What v0.4.3 changed: the DFlash2 drafter and NVFP4 for the 27B

All of it is the dense engine (the MoE models run the shared kernels unchanged: FP4-Local and IQ3_S Flash-Next
measured the same speed, identical copy output). Details and every measurement in `docs/1CAT-VLLM-IDEAS.md` and
`docs/DENSE.md`.

* **DFlash2 drafter** (`incoai/Qwen3.8-27B-DFlash2`, converted by `tools/dflash_gguf.py` to
  `~/.cache/bnk/dflash2-27b.gguf`; the 27B configs' `"dflash"` key, `BNK_DFLASH=0` drafts with the MTP). Sampled
  drafts verified by rejection sampling, so the output distribution is exactly the model's; the drafter is split
  over both GPUs. Served 27B Q8_0 (temperature 1, thinking, 8 prompts x 2): 70.8 -> 88-91 tok/s; greedy code
  108 -> 158 tok/s. Without the drafter file the server notes it and drafts with the MTP.
* **NVFP4 27B** (`./run.sh qwen27b-nvfp4`): `nvidia/Qwen3.8-27B-NVFP4` converted by llama.cpp's
  `convert_hf_to_gguf.py --outtype q8_0` (19.8 GB); the loader applies NVFP4's per-tensor global scales. Served
  95.7 tok/s with DFlash2. Against Q8_0: NLL +0.65%, same top token 92.3% (UD-Q4_K_XL: +0.19%, 96.2%).
* **16-row verify windows** for lookup drafts (copies, edits, tool calls): +27% on a copy task.
* **Snapshots every 8,192 tokens** of a long prompt: a second request on a shared 20K-token document 18.7 -> 6.8 s.
* **Tensor-core GEMV** splits K over 8 warps: 4-16-row forwards ~5% faster for Q8_0 and NVFP4.

### What v0.4.2 changed: GPU peer-to-peer for the 27B

* **Peer copies between the V100s.** The Proxmox host's IOMMU translated every DMA and blocked GPU-to-GPU writes,
  so a peer copy took ~50 ms and the 27B's tensor parallel exchange went through host memory. With `iommu=pt` on
  the host's kernel command line (a reboot), an exchange takes 9.4 us instead of 23. The dense engine now pushes
  its decode partials straight into the other card's memory (`BNK_TP_P2P=0` restores the host path). Q8_0 27B,
  the same tokens: greedy decode 43.4 -> 46.4 tok/s, with MTP 72.7 -> 77.0, a 3,000-token prompt 1,340 -> 1,490
  tok/s. FP4-Local's pipeline hands over once per forward and keeps its host path (under 0.5% to gain:
  `docs/DUAL-GPU.md`). Without passthrough the engine still enables peer access when the driver reports it, so
  check `build/bench_xfer` on a new host (`docs/DENSE.md`).
* **Qwen3.8-27B UD-Q4_K_XL** (`./run.sh qwen27b-q4`): unsloth's 17.6 GB 4-bit GGUF through the dense engine,
  tensor parallel, two slots; quality against the Q8_0 config not yet measured.
* The Q8_0 27B config now keeps its KV cache in fp16 (`--kv8` dropped).

### What v0.4.1 changed: the day's performance work, and cold experts in smaller formats

Everything since v0.4.0 (all of 2026-10-19), each with its own section below or its own doc:

* **Cold experts in smaller formats** (`docs/EXPERT-MIX.md`): FP4-Local kept a quarter of its experts outside
  VRAM, which bound its prompt reads to PCIe copies and its decode to CPU misses. Routing is skewed (the coldest
  30% of each layer's experts carry 4.7% of routings), so the coldest 70% now live in the formats of the IQ3_S
  release, borrowed from its own data-aware blocks, and everything fits. Reads 1,120 -> 1,620 tok/s, code decode
  114 -> 135, prose 87 -> 88 (94 with lookahead); quality between FP4-Local and the IQ3_S release on held-out
  text (NLL +0.5% against the release's +1.0%). The file (`tools/requant_experts`, 33 GB in the cache
  directory) is regenerated in the background by `run.sh` when the routing drifts; `BNK_COLD_EXPERTS=0` serves
  plain FP4-Local.
* **Draft 7** for the IQ3_S release and the 27B (their verify windows are free): copy-heavy output +5%.
* **Prompt-lookup drafting and prefix forking**, **lookahead pipelining** for one stream on two GPUs, and the
  **toks tokenizer**: the sections below.
* **The RCO IQ3_S 27B** (the `-mtp` file; its config was removed 2026-11-28) loaded: the dense engine re-quantizes the few
  formats its kernels do not read (Q2_K, IQ1_M, BF16 matrices) to Q8_0 at load. Same speed as the Q8_0 27B at
  12 GB instead of 29 (its IQ-format GEMVs are unpack-bound), quality slightly below (NLL +1.3%).
* A performance inventory with two orderings and the ideas behind this work: `docs/PERF-IDEAS-2026-10-19.md`.

### What lookahead pipelining changed (2026-10-19)

On the two-GPU pipeline a single stream used each card half the time: GPU 0's layers, then GPU 1's, and the next
window waits for the verdict. Lookahead runs the next window on GPU 0 while GPU 1 verifies this one, assuming
every draft is accepted, against a shadow copy of the recurrent state; when the verdict agrees (the drafter's
confidence, or a lookup match, decides when to try) the round shrinks to GPU 1's half, and when it does not,
nothing was touched. Copy-heavy output gains a fifth (a verbatim file rewrite on FP4-Local: 177 -> 209 tok/s,
86% of speculations confirmed), code a few percent, prose nothing. `docs/LOOKAHEAD.md`; `BNK_LOOKAHEAD=0`
turns it off.

### What prompt-lookup drafting and prefix forking changed (2026-10-19)

Two of the opportunities in `docs/PERF-IDEAS-2026-10-19.md`, details and measurements in `docs/LOOKUP-FORK.md`:

* **Prompt-lookup drafting.** When the last three tokens occurred earlier in the conversation, what followed
  them is proposed as up to 7 drafts for the verify window (the MTP drafter proposes 4, one step each); the
  MTP's first draft arbitrates when the match is short. Copy-heavy output, what coding agents produce when they
  re-emit files, goes from 4.6-4.9 to 7.2 tokens per round: a verbatim file rewrite decodes at 213 tok/s on
  the 27B (was 135) and 175 on FP4-Local (was 150), same tokens; prose is unchanged.
* **Prefix forking.** The server snapshots the state where the first turn after a system message begins, and
  a new conversation that starts with a system prompt another conversation has read gets that prefix copied
  into its slot (16-21 ms for 3,600 tokens, from a sibling on the GPU or a parked one) while the sibling keeps
  its own state: a fleet of agents with one system prompt reads it once. First turns of such siblings: 3-5.5 s ->
  0.15-0.2 s at 3,600 tokens of shared prompt.

### What the toks tokenizer changed (2026-10-19)

The server encodes prompts through [toks](https://github.com/actual-computer/toks), a C tokenizer library (AVX2
and NEON kernels, Apache-2.0) that returns exactly the ids Hugging Face `tokenizers` returns, loaded over a
`tokenizer.json` that bnk writes from the GGUF's own vocabulary (`serve/tokenizer_json.py`); without its wheel
the Python path runs as before, with the same ids (`tools/tok_check.py` checks both). The tokenizer itself is
18-33x faster on prose and code (a 256K-token prompt: 205 -> 10 ms), which takes 0.1-0.3 s off a cold 64K-256K
first turn and nothing off follow-up turns, whose encoding was already a few milliseconds. Each response's
`timings` now carries `tokenize_ms`. Details and the sweep on both models: `docs/TOKS.md`.

### What v0.4.0 changed: the dense Qwen3.8 models

A second engine (`src/dense/`, behind the `EngineApi` interface in `src/engine/engine_api.h`) runs the dense
`qwen35` models with every weight in VRAM; `bnk` picks the engine from the GGUF's architecture, so the
mixture-of-experts path is untouched (its greedy output is identical token for token, its speed within noise).
What the engine adds: tensor parallelism over the two cards (heads, DeltaNet groups and FFN rows split, partial
sums exchanged through pinned host memory since peer copies take 51 ms on this PCIe fabric), one CUDA graph
spanning both devices per window, a tensor-core flash-attention kernel for prompt chunks and a split-KV one for
decode windows (one pass over the cache per GQA group, 8-bit KV cells dequantized while staging), and the model's
own MTP block as the drafter. The DeltaNet output gate of this family is SiLU rather than sigmoid: the one place
the shared kernels gained a variant. Config `qwen27b` (`configs/Qwen3.8-27B-Q8_0.json`): 262K context, 8-bit KV,
two slots. Design, profiles and open items: `docs/DENSE.md`.

### What v0.3.1 changed: faster turns on both models

A performance sweep measured with the LocalMaxxing context sweep (`-c 16`), details in `docs/PERF-2026-10-16.md`:

| | FP4-Local v0.3.0 | v0.3.1 | IQ3_S v0.3.0 | v0.3.1 |
|---|---|---|---|---|
| 4K / 16K cold read | 1,186 / 1,935 tok/s | **1,337 / 2,067** | 1,948 / 2,430 | **1,990 / 2,465** |
| decode at 4K / 16K | 105 / 97 tok/s | **114 / 119** | 105-122 | **121 / 129** |
| follow-up turn wait at 4K / 16K | 1.2 / 1.2 s | **0.94 / 0.99 s** | 0.60 / 0.59 s | **0.56 / 0.58 s** |

* The n-gram PLE table is locked in RAM at load (`BNK_PLE_LOCK=0` only advises it). Its rows are read at hashed
  positions out of a 27-29 GB file mapping; a row whose page the cache had dropped was a disk read, which made a
  follow-up turn take 600 ms or 1,150 ms depending on what else had used the page cache. The service unit sets
  `LimitMEMLOCK=infinity`.
* The token embedding table lives in page-locked host memory (`BNK_EMBD_HOST=0` keeps it on the GPU) and a BF16
  output head becomes Q8_0 at load (`BNK_HEAD_Q8=0`): 1.2-1.9 GiB per card back to the expert cache. FP4-Local goes
  from 72% to 75 / 79% of its experts resident, so its reads copy less over PCIe and its decode runs fewer experts
  on the CPU.
* NVFP4 experts on the CPU use a multi-row AVX2 kernel, 1.45x ggml's per-token dot product, bit-identical to it.

Output on the IQ3_S release is unchanged token for token.

### What v0.3.0 changed: NVFP4 models on the V100s

NVIDIA's FP4 release of this model, [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)
(ModelOpt NVFP4 experts, MXFP8 dense weights, quantization-aware distilled: GPQA 91.5 against 92.2 for BF16), runs
on the two V100s, cards whose silicon has no FP4 or FP8 arithmetic at all. A weight format is only bits: bnk decodes
NVFP4 (e2m1 codes with an e4m3 scale per 16 weights) to int8 or fp16 in registers inside its existing quantized
kernels, as it does for the IQ formats, and the products run on the V100's own fp16 tensor cores and `dp4a`. Every
weight is the checkpoint's, bit for bit: the routed experts (NVFP4, with their per-expert global scales), the
n-gram table (NVFP4, as a 16-wide block type), embeddings, routers and norms (BF16 / F32). The dense MXFP8
projections are stored as Q8_0, the one re-quantization. `docs/NVFP4.md` has the design and the measurements.

| Two V100s, 4K-token follow-up, drafting | FP4-Local (NVFP4) | IQ3_S release |
|---|---|---|
| Experts | 63.3 GiB, 74% resident per card, the rest on the CPU | 46.8 GiB, all resident |
| Decode, ranked expert cache | 93-99 tok/s | 105-120 tok/s |
| Drafts accepted | 41-44 of 49 | similar |

Converting it is two commands (`tools/convert_nvfp4.py`, which drives llama.cpp's converter and decodes the
checkpoint's compressed expert scales, and `tools/convert_ple_nvfp4.py` for the table; about 20 minutes, 70 GB of
RAM, 105 GB of disk for the two GGUFs) and the config `fp4-local`. Any NVFP4 GGUF of this architecture loads: the
format is in every path (decode, the tensor-core prompt path, the CPU experts, the VRAM cache).

### What the tensor-core prompt path changed (2026-10-15, two V100s)

The routed experts of a prompt chunk run on the tensor cores in one launch per layer (`src/kernels/moe_tc.cu`:
the quantized sub-blocks unpacked once per 64-token tile into fp16 fragments), instead of an fp16 copy of every
used expert through HBM and one small cuBLAS kernel per expert; long prompts read in 4,096-token chunks. The
LocalMaxxing context sweep (`/opt/benchmarks/bnk_bench.py`, batch 1, cold read then a ~512-token follow-up turn):

| depth | cold read, before -> after | follow-up turn wait, before -> after | decode |
|---|---|---|---|
| 4K | 1,283 -> **1,948 tok/s** | 729 -> **600 ms** | unchanged |
| 16K | 1,639 -> **2,430** | 743 -> **588** | unchanged |
| 32K | 1,861 -> **2,741** | 771 -> **603** | unchanged |
| 64K | 2,059 -> **2,874** | 838 -> **621** | unchanged |
| 128K | 1,955 -> **2,875** | 953 -> **752** | unchanged |
| 256K | 2,109 -> **2,653** | 1,160 -> **946** | unchanged |

Greedy output is unchanged token for token; `tests/test_moe_tc.cu` checks the kernel against a host reference
on every expert format. What was tried and not kept, and what is next: `docs/ROADMAP.md`, `docs/PLAN.md`.

### What v0.1.3 changed

A fix for agent workloads with more conversations than slots, where v0.1.2 could fail requests after a while with
`CUDA VMM create: out of memory`, then `not enough VRAM for a context of ...` or `prompt buffers: not enough VRAM`:

| | v0.1.2 | v0.1.3 |
|---|---|---|
| VRAM the budget believed free but the driver did not have (one agent session, ~60 parks/resumes) | ~1.5 GiB, growing | ~0.1 GiB, corrected at once |
| Requests failed for VRAM in that session | 3+ | 0 |

Batched layouts change all the time, so the engine replaces cached forward graphs often (it keeps 32). It credited
a destroyed graph's ~18 MiB back to the VRAM budget, but the driver keeps that memory for the next graph: each
replacement made the budget think it had 18 MiB more than it did, the expert cache grew into it, and the next
mapping failed. Destroyed graphs are no longer credited, and the budget now re-reads the driver's free memory
whenever it hands out VRAM: anything taken outside it (graphs, workspaces, staging) comes back out of the expert
cache, keeping the 0.75 GiB reserve. A failed mapping is unwound and retried once after reclaiming, and a VRAM
error now says why (`budget used / limit, driver free, reserve, cache gave`). The terminal's live line and the
dashboard's decode charts also show the **combined** speed of all requests decoding together (each request's own
rate counts the whole shared step, so with 3 at once each shows ~20 tok/s while the server delivers ~60).

### What v0.1.2 changed

| | v0.1.1 | v0.1.2 |
|---|---|---|
| An agent decoding while another agent's 42K-token first turn is read: its longest stall | 36.1 s | **6.7 s** |
| 3 conversations decoding together, drafting overhead per round | 7.99 ms | **6.04 ms** |
| ... their total decode speed (`bnk multi`, ~32-42K each, two runs each) | 80.8 / 85.7 tok/s | **86.9 / 90.9 tok/s** (+6-7%) |
| 3-agent server benchmark (3 turns of up to 1,500 tokens), overall | 34.2-35.6 tok/s | 33.1-35.5 tok/s (unchanged within noise) |

The first row is decoding between another request's prompt chunks; the reading request takes longer in exchange
(36 s of its own reading became 52 s of wall time: `BNK_READ_SHARE` sets the split). The next two rows are batched
drafting, which pays while several conversations decode together; in the closed-loop server benchmark the agents
are often at different stages, and the difference stays inside the run-to-run noise. v0.1.2 also fixes a crash
("expert staging too small") when a prompt was read while the expert cache had swaps in flight, which batched
decoding made likely.

### What v0.1.1 changed

| | Before | v0.1.1 |
|---|---|---|
| 3 agents at ~45-50K tokens each, follow-up turn read (`tools/multi_agent_bench.py`) | 41 s | **2.0 s** |
| ... the whole 3-agent run (4 turns each) | 721 s | **256 s** |
| A real coding agent's 3 workers: share of busy time spent reading prompts | 93% | **26%** |
| Decode, served (temperature 1.0, top-k 20), 3 agents at ~45-50K context | 54.0 tok/s | **61.9 tok/s** (+15%) |
| Decode at 78K context, drafting + commit overhead per round | 2.97 ms | **2.46 ms** (+1.3% decode) |
| Prompt attention kernel (8K rows at ~62-70K depth) | 88.8 ms | **50.1 ms** (1.77x) |
| Reading a 78K-token prompt | 63.3 s | **58.8 s** (+7%) |
| 3 conversations decoding at once, engine (`bnk multi`, ~32-42K each) | 65-68 tok/s total | **84 tok/s** (+24%) |
| 3 agents through the server, generation-heavy (3 turns of up to 1,500 tokens) | 31.2 tok/s overall | **35.7 tok/s** (+14%) |

The first two rows come from parking conversations in host RAM, the next three from moving sampling to the GPU
and overlapping the drafter with the commit, the attention rows from a rewritten prompt-attention kernel, and the
last two from batched decoding. How each was found and measured: `docs/ROADMAP.md`.

### Decoding

Measured before v0.1.1. Sampled decoding has since gained ~15% from sampling on the GPU (measured with three
agents at ~45-50K context, temperature 1.0); greedy decoding is unchanged by it.

| | IQ3_S (47 GB of experts) | Orca IQ4_XS (61 GB of experts) |
|---|---|---|
| Speculative, greedy, short context | **65 tok/s** | **71 tok/s** |
| Speculative, served (sampled), short context | ~58 tok/s | ~61 tok/s |
| Without speculation, greedy | 53 tok/s | 47 tok/s |
| Speculative at 120K tokens of context | 44 tok/s | 59 tok/s |
| Speculative at 228K tokens of context | 43 tok/s | 52 tok/s |

The long-context rows decode 300 tokens after a prompt of real source code (llama.cpp's), greedily, with the
models' speculation settings.

### Prompt processing

The same source-code prompts, read from scratch (measured before v0.1.1's attention kernel, which reads long
prompts ~7% faster):

| Prompt length | IQ3_S | Orca IQ4_XS |
|---|---|---|
| ~1.8K tokens | 338 tok/s | 290 tok/s |
| ~30K tokens | 685 tok/s | 628 tok/s |
| ~120K tokens | 714 tok/s (2.8 min) | 666 tok/s (3.0 min) |
| ~228K tokens | 922 tok/s (4.1 min) | 848 tok/s (4.5 min) |

Code routes to a wide spread of experts, so most of a chunk's experts stream over PCIe; text with narrower
routing processes faster (a synthetic 228K-token prompt ran at 1,094 tok/s).

### Long conversations and agents

The workload that matters most in practice. Logs of real use show agent-style sessions: a median context of
56-66K tokens (a quarter of requests above 100K), ~97% of each prompt shared with the previous turn, and far more
time spent generating than reading prompts once conversations are kept between turns.

One conversation (`tools/agent_bench.py`: the repository's own sources as an 80K-token context, then turns that
each add a tool result and a question; Orca, before v0.1.1):

| | Orca IQ4_XS at ~80K tokens of context |
|---|---|
| Decode, greedy | 65-74 tok/s |
| Decode, served (temperature 0.6) | 58 tok/s |
| Expert misses (served by the CPU) | 7-9% |
| Starting a follow-up turn | ~0.5 s for a short message, ~4 s for a 1K-token tool result |

Several agents at once (`tools/multi_agent_bench.py`: three agents with their own ~45-50K contexts, IQ3_S):

| | One at a time, no parking | Parking (v0.1.1) | Parking + batched decoding (v0.1.1) |
|---|---|---|---|
| Follow-up turn read | 41 s | 2.0 s | 1.9 s |
| 4 turns x 600 tokens each, wall time | 721 s | 256 s | |
| 3 turns x up to 1,500 tokens each, overall tok/s | | 31.2 | **35.7** |

Runs of these benchmarks vary by about ±5% between batches (the adaptive expert cache, GPU clocks, the VM's
host), so comparisons are made back to back and repeated.

For reference, the engine bnk replaces reached ~57 tok/s for decoding and 400-700 tok/s for prompt processing on
the same machine.

### Correctness

Logits match llama.cpp's reference implementation token by token: 44/44 argmax agreement and a mean KL divergence
of 0.003 on the validation prompt, comparable to the variation llama.cpp shows against itself across batch sizes.
Exactness checks that every change has to pass (static CPU expert tier, greedy):

* speculative decoding emits exactly the tokens of plain greedy decoding;
* a conversation parked in host RAM and brought back emits exactly the tokens it would have without the
  interruption (`tools/park_check.py`, also with several slots);
* each conversation decoded in a batch with others emits exactly the tokens it emits alone (`bnk multi`), and
  batched drafting proposes exactly the drafts each conversation's own drafter would;
* requests served concurrently, with prompts read between other requests' decoding rounds, emit exactly what
  they emit alone (`tools/serve_check.py`).

A needle hidden at 40% depth in a 228K-token prompt is retrieved verbatim.

## How it works

```
                 ┌────────────────────── V100 32 GB ───────────────────────┐
  tokens ──────► │ dense weights (attention, DeltaNet, hyper-connections)  │
                 │ VRAM expert cache: hottest experts, adaptive  ◄─┐ elastic budget
                 │ KV + indexer keys per conversation slot        ◄┤ (CUDA VMM)
                 │ prompt buffers: borrowed for long prompts      ◄┘
                 └──────┬───────────────────────────────▲──────────────────┘
               misses   │ mapped-memory mailbox          │ PCIe streaming (prompts)
                        ▼                                │
                 ┌─────────── host: 128 GB RAM, 24 threads ───────────────┐
                 │ every expert, page-locked · AVX2 expert kernels         │
                 │ parked conversations (pinned)                           │
                 └─────────────────────────────────────────────────────────┘
```

**Decoding.** Each step runs the whole layer stack as one captured CUDA graph. The router's choices are
deduplicated on the GPU; experts resident in VRAM run there, and the misses for the layer are posted to a
host-mapped mailbox that a pool of 24 CPU threads answers while the GPU carries on. The CPU kernels are bnk's own
AVX2 code (bit-identical to ggml's dot products) that decode each weight row once for all the tokens of a
speculative window. The expert cache starts from the routing counts learned in earlier sessions and keeps
adapting: it swaps the hottest non-resident experts in, asynchronously, on a copy stream. Sampling (temperature,
top-k, top-p, min-p) picks each row's top-k candidates on the GPU, so only k values per row cross PCIe.

**Weights on the GPU.** Quantized matrices (Q4_K-Q8_0, IQ2_XXS-IQ4_XS, Q2_0, BF16) are repacked at load into an
"R layout": a lossless struct-of-arrays rearrangement of each row's blocks so every warp issues coalesced 16-byte
loads. GEMVs use dp4a, with activation sums that fold in the zero offsets; small batches use split-K.

**Speculative decoding.** The model's multi-token-prediction layer drafts up to four tokens per step, stopping
early when its confidence drops below a cutoff. The main model then verifies the whole window in one pass, and
the DeltaNet recurrent state is replayed for the accepted prefix, on a second stream while the drafter prepares
the next window. With several conversations decoding together, every conversation's drafter pass runs in one
forward (each on its own drafter KV, the projections, MoE and head shared). Sampled requests use exact rejection sampling, so the output distribution is the model's own.
The drafter scores only a ~145K-token subset of the vocabulary (Latin scripts, code, symbols, emoji) and, like the
main model, attends sparsely through its own indexer.

**Several conversations at once.** The engine holds `--slots` conversations on the GPU (3 in the server by
default), each with its own KV cache, indexer keys, DeltaNet state, snapshots and drafter KV. One forward runs
every active conversation's verify window together: the row-wise work (norms, projections, the MoE, the head) once
over all rows, attention, DeltaNet and PLE per conversation on its own state. The rows of a step (8 at most) go
first to each conversation's pending token, then to drafts in turn. Mixed conversations share one expert cache and
miss more, so with several slots the cache adapts every step. Each batch layout is its own CUDA graph (~18 MiB),
kept in a small LRU charged to the VRAM budget.

**Long context.** The full-attention layers use the model's QSA sparse attention: a learned indexer scores
compressed 4-token blocks and each query attends to its top 2,048 tokens. bnk computes the block scores as a tiled
fp32 product over 64 queries at a time; the attention then runs on tensor cores in one launch over the whole
chunk, one block per (row, KV head) serving the twelve query heads that share it, with the next tile's gathered
keys and values loaded while the current one computes. Every query sees a fixed number of keys, so prompt
processing does not slow down as the context fills; streaming experts over PCIe dominates it, with attention
about 10% of the GPU time of an 80K-token read (`tests/bench_qsa_attn.cu` times the kernels on real selections).

**Elastic VRAM.** The KV caches, the indexer keys, the drafter's KV and the prompt-processing buffers each reserve
address space for their maximum and map physical memory in 2 MiB pages only as needed. All of them draw on one
budget whose remainder is the expert cache. When a conversation grows or a long prompt arrives, the cache gives up
its coldest slots (moving hot experts out of the freed pages first); afterwards it grows back. A 256K context
therefore costs nothing until it is used. `BNK_KV8=1` stores the K/V cells in 8 bits (a fp16 scale per 32 values,
as q8_0) instead of fp16: 9 instead of 14 KiB per token per GPU, so 256K tokens take 2.2 rather than 3.6 GiB of
each card's expert cache, and a parked conversation 25-40% less RAM. Its effect on the output is within what
reordering the kernels' sums does (`bnk nll` with `BNK_NLL_REF`: KL 0.015 from fp16 at 64K tokens, against
0.011-0.012 for the older attention and expert kernels).

**Prompt processing.** Prompts are processed in chunks (2K tokens, or 8K for long prompts) with tensor-core
GEMMs: resident experts run as grouped GEMMs, non-resident ones stream over PCIe one layer ahead into
double-buffered staging, and the CPU takes the experts that are cheaper to compute there.

**Conversations.** Chat clients re-send the whole conversation each turn and usually re-render earlier turns
(Qwen's template drops a previous answer's reasoning), so a new prompt shares only part of what the engine has
already processed. The KV cache is stored per position and stays valid, but the DeltaNet layers carry running
state, so bnk snapshots that state where each prompt's last turn begins; the next request rewinds to the latest
snapshot inside the shared prefix and processes only what is new. When more conversations take turns than there
are slots, the engine **parks** a conversation's whole state (history, KV, indexer keys, recurrent state,
snapshots, the drafter's KV: 28 KiB per token) in pinned host RAM and brings it back in ~0.15 s for its next turn,
instead of reading its prompt again (`--park-gib`, 24 GiB by default, least recently used dropped first). A
request that has generated for `--slice` seconds (10) while others wait for a slot gives its turn up and continues
where it was, so one long answer does not hold the other agents up.

**Several GPUs.** `--gpus` (the server's default: every GPU) splits the layers into contiguous ranges, one per GPU,
balanced by the memory each needs and has. Each GPU holds its layers' dense weights, experts, KV and recurrent
state; the first one embeds the tokens, the last one holds the head and the drafter; only the residual rows
(40 KiB per token) cross between them, through pinned host memory. While one GPU reads a prompt chunk, the next
GPU reads the previous chunk. One copy of the experts in host RAM and one CPU pool serve both. Details,
projections and how it was checked on one card: `docs/DUAL-GPU.md`.

**Thinking-loop guard.** Reasoning models occasionally loop. The server watches the thinking tokens and, when
most of a recent 4K-token window repeats earlier 12-token stretches, lets the model finish its sentence, closes
the reasoning with a short note, and lets the model answer within the remaining token budget. The hand-over
reuses the engine's state, so it costs ~0.3 s regardless of the conversation's length. Real reasoning traces stay
under 5% repetition, well below the 55% trigger.

## Models

bnk runs any GGUF of the `qwen4exp` architecture (Qwen3.8-Flash-Next and fine-tunes): 48 layers (36 gated DeltaNet
+ 12 QSA full-attention), 512 routed experts (top 10) plus a shared expert, hyper-connections (4 streams), the
per-layer n-gram embedding. Expert formats: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q2_0, Q4_K,
Q5_K, Q6_K, Q8_0, NVFP4 (with llama.cpp's per-expert `.scale` tensors; `docs/NVFP4.md`). Files that also carry an
MTP block (`nextn_predict_layers`) load their trunk.

It also runs GGUFs of the `qwen35` architecture (the dense Qwen3.8 models: 27B) through the dense engine of
`src/dense/` (`docs/DENSE.md`): every weight in VRAM, any quant the R layouts support (Q8_0 is the one measured),
the model's own MTP block as the drafter.

And GGUFs of the `deepseek41` architecture (DeepSeek-V4.1-Flash) through `src/deepseek/` (`docs/DEEPSEEK.md`):
ISTA-DASLab's GSQ-RCO builds with their separate Engram file (routed experts in IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS
mixes, dense weights Q5_K / Q8_0); the llama.cpp PR 30817 layout with the Engram tables as their own GGUF.

Each model is one file in `configs/`: its settings and the Hugging Face files it comes from. `./run.sh` lists
exactly these models, and `./models.sh` manages them:

```bash
./models.sh list                               # the configured models, and which are downloaded
./models.sh download iq3_s                     # download one (resumes if interrupted, checks every SHA-256)
./models.sh download iq3_s --dir /data/models  # ... into a folder of your choice (remembered in bnk.env)
./models.sh add SomeOrg/Some-Model-GGUF --include 'IQ4_XS/*' --alias some
                                               # add a model: writes configs/local/<name>.json, then download it
```

**Your own settings go in `configs/local/`**, which git ignores, so `git pull` never conflicts with them and updates
never overwrite them (`configs/local/README.md`). A `configs/local/<name>.json` with a shipped config's name holds
only the keys you change and is merged over it (objects key by key, lists and values replace, `null` removes a key):
the rest keeps following updates. A new name there is a model of your own; `./models.sh add` writes there.
`./models.sh list` marks both. If you edited a file in `configs/` itself before this, move your changes into
`configs/local/<name>.json` and run `git checkout configs/` before pulling.

| Config | Model | Size |
|---|---|---|
| `iq3_s` (default) | [ISTA-DASLab Qwen3.8-Flash-Next-GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 84 GB, 2 shards |
| `ud-iq3_xxs` | [unsloth Qwen3.8-Flash-Next-GGUF UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (Dynamic v3.1, the same size: NLL 1-5% lower than IQ3_S on held-out text, same decode speed) | 84 GB, 4 shards |
| `qwen27b` | [unsloth Qwen3.8-27B-GGUF Q8_0](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (the dense 27B; `docs/DENSE.md`) | 29 GB, 1 file; needs two V100s |

**Where models go.** By default into the Hugging Face cache (`~/.cache/huggingface/hub`, or `$HF_HOME` /
`$HF_HUB_CACHE`), the same place `hf download` uses, so a model already downloaded with `hf` is found as it is. With
`--dir DIR` (or `./setup.sh --models DIR`) models go to `DIR/<config name>/` instead; the folder is saved to
`bnk.env` as `BNK_MODELS`, and later downloads and `run.sh` use it. A model is looked for in `BNK_MODELS` first, then
in the cache.

**Adding a model.** `./models.sh add REPO` reads the repo's file list; if it holds several models (quantization
levels), it lists them with the `--include` pattern for each. The new config pins the repo's current commit and
starts from bnk's default sampling and speculation (see [Per-model configs](#using-it)); tune them there (it lives in
`configs/local/`). A model
downloaded some other way can be configured by hand with `"source": {"path": "/path/to/model-00001-of-0000N.gguf"}`.
`./run.sh /path/to/model-00001-of-0000N.gguf` also runs any GGUF without a config.

**Gated models** need a Hugging Face account that accepted the model's terms on its page, and a read token
(https://huggingface.co/settings/tokens) on this machine: `.venv/bin/hf auth login`.

## Setup in detail

### What you need

| | |
|---|---|
| OS | Linux, x86_64. `setup.sh` installs the driver and CUDA itself on **Ubuntu 22.04 or 24.04**; on other distributions install them by hand first. |
| GPU | an sm_70 GPU (V100). Others are untested and would need their own tuning. |
| Driver | NVIDIA 570 or newer (CUDA 12.8 needs it). |
| CUDA | **12.x** (12.8 tested). CUDA 13 cannot build for the V100. |
| RAM | enough to page-lock every expert, plus ~10 GB: 64 GB for IQ3_S (47 GB of experts). |
| CPU | AVX2 (any recent x86_64). |
| Disk | ~90 GB per model, ~6 GB for the MTP layer and its source tensors. |
| Network | for the driver, the packages, the MTP layer and the models. |

### Step by step

1. **Get the code.**
   ```bash
   git clone https://github.com/christ-pher/bnk.git
   cd bnk
   ```
2. **Run the setup.**
   ```bash
   ./setup.sh --mtp
   ```
   It works through six steps and asks (`[Y/n]`, Enter means yes) before anything that changes the system:
   1. **The machine:** GPU, driver, RAM, AVX2. Without a working NVIDIA driver (and on Ubuntu) it offers to add
      NVIDIA's repository and install the driver with CUDA 12.8 (`cuda-drivers cuda-toolkit-12-8`). It then
      stops and asks for a **reboot**. If Secure Boot is on, it warns you first: see
      [Troubleshooting](#troubleshooting).
   2. **System packages:** compiler, git, curl, Python venv, whiptail (with `apt`, using `sudo`), and the CUDA
      12.8 toolkit if the driver is there but the toolkit is not.
   3. **The Python environment** (`.venv`): the server's dependencies, CMake and Ninja if the system's are too old.
   4. **The engine** (`build/bnk`), compiled for the V100. The log is `build-cmake.log`.
   5. **The dashboard** (`serve/web/dist`), with a bundled Node.js if there is none.
   6. **Models and the MTP layer:** if the default model is not downloaded yet, it offers to download it (84 GB)
      into the Hugging Face cache, or into `--models DIR` (saved to `bnk.env`, which `run.sh` reads). With `--mtp`
      it builds the speculative-decoding layer from the official Qwen checkpoint (~5 GB downloaded, ~25% faster
      decoding) into `~/.cache/bnk/mtp/`.
3. **If it asked you to reboot:** `sudo reboot`, log back in, `cd bnk` and run `./setup.sh --mtp` again. It picks
   up where it stopped.
4. **Start the server.**
   ```bash
   ./run.sh
   ```
   and pick the model from the list (or name it: `./run.sh iq3_s`).
   The first start takes about a minute (the experts are copied into page-locked RAM and the VRAM cache filled).
   It is ready when the terminal shows `listening on http://0.0.0.0:8080`.
5. **Open the dashboard** at `http://<the machine's IP>:8080` (`hostname -I` shows the IP), or send a request:
   ```bash
   curl localhost:8080/v1/chat/completions -H 'content-type: application/json' \
     -d '{"messages":[{"role":"user","content":"Hello!"}]}'
   ```

Everything at once, without questions (the driver install still needs the reboot and a second run):

```bash
./setup.sh --yes --mtp --download iq3_s
```

| `setup.sh` option | |
|---|---|
| `--yes` | do not ask; install what is missing |
| `--mtp` | build the MTP draft layer (recommended) |
| `--models DIR` | a folder for models (default: the Hugging Face cache; saved to `bnk.env`) |
| `--download iq3_s` | download these models (config names or aliases, comma-separated) |
| `--no-download` | never offer a download |
| `--no-system` | never touch system packages, only report |
| `--cuda DIR` | build with this CUDA toolkit |

**More models later:** `./models.sh list`, `./models.sh add`, `./models.sh download` (see [Models](#models)).

**By hand** (what `setup.sh` runs, for other distributions):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 && cmake --build build -j
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
(cd serve/web && npm ci && npm run build)
.venv/bin/python tools/build_mtp.py --out ~/.cache/bnk/mtp/mtp-q2_0.gguf
./models.sh download iq3_s
```

The cache ranking learned while serving is saved to `~/.cache/bnk/counts-<model>.bnkc` and used next time, so the
expert cache starts warm after the first session.

## Using it

**run.sh**

| | |
|---|---|
| `./run.sh` | on a terminal: pick a model from the list of `configs/` (a model not downloaded yet is offered for download) |
| `./run.sh iq3_s` | a model by its config name or alias, or a path to a model's first `.gguf` shard |
| `--port 8080` | HTTP port |
| `--ctx 262144` | maximum context (256K is the model's native length; memory is only used as needed) |
| `--slots 3` | conversations decoded at once (batched); `1` serves one at a time |
| `--no-mtp` | no speculative decoding |
| anything else | passed to the server (`.venv/bin/python -m serve.server --help`); to keep an option, put it in the model's `server_args` |

| Environment | |
|---|---|
| `BNK_SLOTS=3` | conversations decoded at once |
| `BNK_KV8=1` | 8-bit K/V cache instead of fp16 (40% less VRAM and parking RAM per token; output within kernel-reordering noise) |
| `BNK_PARK_GIB=24`, `BNK_SLICE_S=10` | host RAM for parked conversations, and the time slice when requests wait for a slot; `0` turns either off |
| `BNK_READ_SHARE=0.5` | while a prompt is read, the other requests decode for this share of each chunk's time (`0`: reads block them) |
| `BNK_DRAFT_BATCH=0` | draft for each conversation on its own instead of in one batched pass |
| `BNK_LOG_LEVEL=quiet\|info\|debug` | terminal output: `info` prints a line per request and a live status line |
| `BNK_VRAM_LOG=1`, `BNK_VMEM_LOG=1` | log to the engine log when the VRAM budget corrects itself against the driver / when the expert cache shrinks or grows |
| `BNK_THINK_GUARD=0`, `BNK_CONTENT_GUARD=0` | turn the thinking-loop guard off / the answer's loop guard off (it ends an answer that repeats itself verbatim as `length`, dropping a tool call that was being repeated) |
| `BNK_VISION=0`, `BNK_IMAGE_MAX_TOKENS=4096`, `BNK_IMAGE_URLS=0` | serve text only (no vision encoder) / the largest image in tokens (Qwen: one per 32x32 pixels; DeepSeek: at most 1,024 cells, its own cap) / refuse image URLs (data URLs only) |
| `BNK_DRAFT_VOCAB=` | draft over the whole vocabulary (e.g. for chats in non-Latin scripts) |
| `BNK_MODELS`, `BNK_MTP` | a models folder (instead of the Hugging Face cache) and the MTP layer (`setup.sh` and `models.sh` save them to `bnk.env`) |
| `BNK_API_KEY` | require this key from API clients |
| `BNK_CPU_PIN=1`, `BNK_CPU_CHUNKS=3` | pin the CPU expert workers to cores / split their work dynamically (no measurable gain on this machine, so off by default) |
| `BNK_DS_ADAPT=4`, `BNK_DS_ADAPT_SWAPS=8` | DeepSeek: the adaptive expert exchange, every N decode forwards up to M exchanges in flight a GPU (`0` keeps the placement from the start static); `BNK_COUNTS_CAP=268435456` caps the routing-counts file (halved past it, so the ranking follows the recent workload) |
| `BNK_DS_SPARK_ROUND_MS=40`, `BNK_DS_SPARK_ROW_MS=10`, `BNK_DS_SPARK_PMIN=0` | DeepSeek's DSpark drafter (`docs/DSPARK.md`): the schedule's plain-round and verify-row costs, and a floor on a draft's survival probability; `BNK_DS_SPARK_TRACE=1` prints every drafted position |

**Per-model configs** - `configs/<name>.json` (your overrides and own models: `configs/local/`, see [Models](#models)).
`"mtp"` names the model's drafter: a file of its download (`"dspark-Inkling-2-Mini-Q8_0.gguf"`), a path in
`~/.cache/bnk`, or an absolute path:

```json
{
  "notes": "free text",
  "aliases": ["iq3_s"],
  "source": {
    "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
    "revision": "ed59f92082b1e93c0e96d60a8b11aab089b52f09",
    "files": ["IQ3_S/...-00001-of-00002.gguf", "IQ3_S/...-00002-of-00002.gguf"]
  },
  "sampling": { "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0 },
  "speculation": { "draft": 4, "draft_min_p": 0.8 },
  "thinking_loop_guard": true,
  "content_loop_guard": true,
  "server_args": ["--model-id", "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S", "--max-tokens", "32768", "--slots", "3"],
  "engine_args": ["--threads", "24"]
}
```

This is where a model's persistent settings go; the file's name is the model's name, and `run.sh` takes it or
one of its `aliases`. `source` says what `./models.sh download` fetches (every shard, the first one first, at the
pinned `revision`; or `"path"` for a model already on disk). For a `.gguf` path, `run.sh` loads the config named
after the file if there is one. `server_args` are any server options (port, context, slots, model id,
completion budget, API key ...) and are read as if typed before the command line, so options given to `run.sh`
still win. `engine_args` go to the engine (`--threads`, `--cache-gib`, ...; see `tools/bnk_main.cpp`). Sampling
values are defaults; a request's own fields take precedence. The shipped speculation settings come from sweeps on
this machine: drafting up to 4 tokens with a 0.8 confidence cutoff was 13-18% faster than the engine's defaults
(3 tokens, 0.5 cutoff). Sampling with repetition or presence penalties, or with `top_k` 0, runs on the CPU (slower,
especially `top_k` 0); everything else picks its candidates on the GPU.

**APIs** - OpenAI `POST /v1/chat/completions` and `/v1/completions` (streaming, tools, `reasoning_content`),
Anthropic `POST /v1/messages`, `GET /v1/models`. Thinking is on by default; turn it off per request with
`"chat_template_kwargs": {"enable_thinking": false}`, or set a level with `reasoning_effort` (`none`, `minimal`, `low`,
`medium`, `high`, `xhigh`, `max`, or a number 1-100), translated to the model's own levels (Qwen3.8 and its
post-trains: low / medium / xhigh; DeepSeek-V4.1: low / high / max or a budget 1-100). A config sets the defaults the
same way, e.g. `"chat_template_kwargs": {"reasoning_effort": "low"}` or `{"enable_thinking": false}`; a request's own
level or `enable_thinking` beats them (`tests/test_thinking_default.py`). Requests may also set `draft` and
`draft_min_p`.

```bash
curl localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

**Dashboard** - live analytics built with [shadcn/ui](https://ui.shadcn.com/): decode and prompt-processing
speeds, speculation, expert-cache hit rates per layer, GPU / PCIe / CPU / memory, **conversations** (who is
generating, who waits, which are on the GPU or parked in RAM, each one's turns), requests, the engine log, and a
chat panel for testing. The sidebar lists the OpenAI and Claude API base URLs and the served model id. Data arrives
over server-sent events (`GET /api/stream`); `GET /api/stats` returns a snapshot.

**Several agents.** Up to `--slots` requests (3) run at once, decoded together; more wait in line and take turns
by time slice. Every conversation keeps its state between turns, on the GPU while it fits a slot and parked in
host RAM otherwise, so a follow-up turn reads only its new tokens. While one request's prompt is read, the others
keep decoding between its chunks (half of each chunk's time by default, `BNK_READ_SHARE`): a long first turn no
longer freezes every other agent.

**Engine CLI** - `build/bnk` also runs on its own:

```bash
build/bnk run   --model M --tokens-file ids.csv --max-new 200 --mtp mtp.gguf   # generate, with timings
build/bnk multi --model M --slots 3 --tokens-file a.csv,b.csv,c.csv --max-new 200 [--solo]
                                                                               # several conversations batched
build/bnk check --model M --tokens-file ids.csv --ref ref/prefix              # vs llama.cpp, layer by layer
build/bnk pdump --model M --tokens-file ids.csv --ref out.bin                 # process a prompt, write its logits
```

`BNK_SPLIT=N` makes `pdump` time only the tokens after the first N (a follow-up turn at depth),
`BNK_NLL_SKIP=N` makes `nll` read the first N tokens as a prompt and score the rest, `BNK_NLL_DUMP=file` /
`BNK_NLL_REF=file` save a run's top-64 log-probabilities / report another run's KL divergence from them,
`BNK_PROFILE_DECODE=1` limits an `nsys --capture-range=cudaProfilerApi` profile of `bnk run` to decoding, and
`BNK_ROUTE_LOG=file` records every decode step's routing and timing for `tools/batch_sim.py`.

**Tools and tests:** `tools/multi_agent_bench.py` and `tools/agent_bench.py` (agent workloads against a running
server), `tools/park_check.py` (parking exactness), `tools/serve_check.py` (concurrent serving exactness, reads
interleaved with decoding), `tools/llama_ref.cpp` (llama.cpp reference dumps for `check`),
`tests/` (kernel tests: `test_dequant`, `test_cpu_kernels`, `test_topk`; benchmarks: `bench_qsa_attn`,
`bench_sampler`, `bench_gemv`, `bench_cpu_experts`).

## Troubleshooting

| Problem | What to do |
|---|---|
| `setup.sh`: "no working NVIDIA driver" on a distribution other than Ubuntu 22.04/24.04 | install the driver (570+) and the CUDA 12.8 toolkit from NVIDIA's site, reboot, run `./setup.sh` again |
| After installing the driver, `nvidia-smi` fails | reboot. With **Secure Boot** on, the first boot after the install shows a blue "Perform MOK management" screen: choose *Enroll MOK*, *Continue*, type the password the install asked for, reboot. If you missed it: `sudo mokutil --import /var/lib/shim-signed/mok/MOK.der`, reboot, enroll. Or turn Secure Boot off in the firmware. |
| "driver ... is older than CUDA 12.8 needs" | `sudo apt install cuda-drivers`, reboot |
| "CUDA 13 cannot target the V100" | install `cuda-toolkit-12-8` next to it; `setup.sh` finds `/usr/local/cuda-12.8` (or pass `--cuda /usr/local/cuda-12.8`) |
| The build fails | the end of `build-cmake.log` names the error; a compiler older than g++ 12 is the usual cause |
| "this model is gated" | accept the terms on its Hugging Face page, `.venv/bin/hf auth login`, run the download again |
| "not enough disk space" | free some space, or put the models on a bigger disk: `./models.sh download NAME --dir DIR` |
| A download stopped | run the same command again: finished files are kept, checked files are not re-hashed |
| The server exits at start with an out-of-memory error | not enough RAM for the model's experts (see What you need); close other programs or use a smaller quantization |
| `no model '...' in configs/` from `run.sh` | `./models.sh list` shows the names and aliases; `./models.sh add REPO` adds a model |
| `... is not downloaded yet` | `./models.sh download NAME`; if it is in a folder of your own, set `BNK_MODELS` in `bnk.env` (files at `DIR/<name>/...`) |
| Port 8080 in use | `./run.sh iq3_s --port 8081` |
| The dashboard is missing (the APIs still work) | run `./setup.sh` again; it rebuilds `serve/web/dist` |

## Repository

```
src/core/      GGUF loading, model config, expert cache, elastic VRAM (vmem)
src/kernels/   CUDA: R-layout GEMV, MoE, QSA sparse attention, DeltaNet, sampling (top-k), GEMM helpers
src/cpu/       expert store, CPU expert pool, AVX2 multi-token kernels
src/engine/    engine (decode, batched decode, prefill, parking), MTP drafter, generator (speculation, sampling);
               engine_api.h: the interface both engines implement
src/dense/     the dense engine (qwen35: Qwen3.8-27B): weights in VRAM, pipeline or tensor parallel, its MTP block
src/vision/    the vision encoder (ViT + merger, weights streamed from host RAM) and the prompt images' store
src/server/    the engine's JSON-lines protocol and request scheduler (bnk serve)
serve/         HTTP server: APIs, chat templates, tokenizer, conversations, telemetry, loop guard, console
serve/web/     dashboard (React + Tailwind + shadcn/ui)
configs/       the models: settings and download source, one file each (models.sh manages them)
docs/          ROADMAP.md: what was measured, what changed, what is next; DUAL-GPU.md: several GPUs; DENSE.md: the dense engine;
               VISION.md: images
tools/         CLI, models.py (behind models.sh), MTP builder, draft-vocabulary builder, agent benchmarks, batching simulator, checks
tests/         kernel tests and benchmarks
third_party/   ggml (CPU backend: quantization formats, GGUF), MIT
```

## Limitations

* Batched decoding shares at most 8 rows per step between the conversations, so each one verifies fewer drafts
  than alone (3 conversations: ~2.7 rows each).
* A prompt being read shares the GPU with the others' decoding, so it takes longer while others are active.
* Decoding slows as the context fills: the KV cache takes VRAM from the expert cache (up to 7 GiB per conversation
  at 256K, 4.3 GiB with `BNK_KV8=1`).
* The thinking-loop guard catches exact repetition, not paraphrased loops.
* Only sm_70 is built and tested; other GPUs would need their own tuning (and CUDA 13 no longer targets V100).
* With several GPUs the layers run on one GPU after the other: one conversation's decode does not get faster than
  one GPU holding everything would be; the gain is that everything fits. Two GPUs were tested as two stages on one
  card (exact against one GPU), not yet on two cards.

What is planned next, with measurements behind each item: `docs/ROADMAP.md`.

## Credits

The model architecture and weights are Qwen's; the IQ3_S quantization is ISTA DASLab's, and the Uncensored IQ4_XS
measured above orcarouter's. bnk vendors
[ggml](https://github.com/ggml-org/ggml) (MIT) for its CPU quantization formats and GGUF parser, and uses
[llama.cpp](https://github.com/ggml-org/llama.cpp) as its numerical reference.
