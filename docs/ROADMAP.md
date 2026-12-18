# Performance roadmap

A running list of where bnk's speed comes from next, in the order we plan to work on it. Numbers marked
*estimate* are expectations, not measurements; replace them with results as items land.

## Next steps

| # | What | Why | Expected | Status |
|---|---|---|---|---|
| 1 | ~~Sparse prefill attention~~ | done, see below | | done |
| 2 | ~~Profile the real multi-agent workload~~ | done, see below | | done |
| 3a | ~~Batching feasibility~~ | done, see below: go | | done |
| 3b | ~~Batched decode of several conversations~~ | done, see below | | done |
| 4 | ~~Decode while a prompt is read~~ | done, see below | | done |
| 5 | ~~Batched drafting~~ | done, see below | | done |
| 6 | **More rows per batched forward** (kMaxWindow 8 -> 16: GEMV / MoE kernels) | with 3 conversations each gets ~2.7 rows, so fewer drafts are verified | more tokens per round *(estimate)* | |
| 3c | ~~Sampling on the GPU~~ | done, see below | | done |
| 3d | ~~Drafting cost~~ | done, see below | | done |
| 7 | **Two V100s**: measure the pipeline on two cards (split, decode, prompt reads, `BNK_PIPE_DECODE`) | built and checked on one card as two stages (`docs/DUAL-GPU.md`) | decode ~+35% (one conversation), prompts ~3x *(projected)* | done (2026-10-14): decode 67 tok/s with MTP, prompts ~1,900 tok/s; two lanes +21-28% for 2-3 conversations, on by default |
| 8 | **GPU efficiency of a decode forward** (every expert resident) | GEMVs at 170-280 GB/s for 8 rows, experts at 335-456 GB/s, ~50 small kernels per layer | up to ~1.5x decode *(estimate)* | parts 1-2 done: -27% GPU time per forward (below); next: GEMV load latency, IQ decode cost |

## Done (two V100s)

* **2026-12-17, v0.7.1: Mistral 5 Nano optimized — prompts 5.8-6.4x, decode +66%** (`docs/NEMOCHONK.md`):
  R-layout `QT_MXFP4` repacking for all 512 experts, Volta `mma.m8n8k4` tensor-core MXFP4 prefill MoE (direct FP4→FP16
  PTX `PRMT` unpack, pipelined weight loads, 256-thread coalesced epilogue, 26.7 TFLOPS), tensor-core chunked WY GDP
  prefill (FP32 recurrent state), tensor-core DSA indexer + zero-transpose `mma884_rr` sparse MQA (96 KB carveout),
  double-buffered 2-stage pipelined prefill (`chunk=2048`, remainder-first ramp-up), cross-GPU CUDA graphs (`T=1..16`),
  zero-replay GDP verify `commit()` (`0.02 ms`), and fused decode kernels (`k_wide_v2_768`, zero-SMEM register-preloaded
  `T=1` MXFP4 MoE, F32 `gemv_fx_k`). On two V100s (150 W), zero MTP: decode `67.6 -> 112.2 tok/s` (`14.79 -> 8.91 ms`),
  10.8K prompts `780 -> 4,546 tok/s`, 20.5K prompts `4,965 tok/s`; `long1100` vs fp32 ref: top-1 `98.1 / 97.6 / 98.4%`,
  KL `0.0024-0.0032`, NLL `2.637-2.644` (ref `2.640`).
* **2026-12-17, v0.7.0: Mistral 5 Nano, a fifth engine** (`docs/NEMOCHONK.md`): `mistralai/NemoChonk-Nano-95B-A7B-Preview`
  (95B, 6.7B active: Gated DeltaProduct + sparse MQA with DSA, three wide residual streams, a latent shortcut MoE of 512
  MXFP4 experts). No GGUF existed: `tools/convert_nemochonk.py` (experts bit-exact, trunk Q8_0, 55.95 GB); `src/chonk`
  holds every weight on the two V100s. Against an fp32 reference from the BF16 weights: top-1 98.2%, KL 0.003, NLL
  +0.1%; template and tokenizer ids = mistral_common's. Decode 66-79 tok/s, prompts ~780 tok/s (untuned); config
  `nano`. Also in this release: hot-loadable abliteration (`docs/ABLIT-HOTLOAD.md`), `--ple-gguf` (BF16 PLE table).
* **2026-12-12, v0.6.19: smaller K/V cache formats, opt-in** (`bench/kv/README.md`): `--kv-type f16|q8|fp8|nvfp4`
  (`BNK_KV_TYPE`) for the main engine; FP8 (E4M3) and NVFP4 (E2M1, an E4M3 scale per 16) decoded on V100 by bit placement.
  Checked the claim that Qwen4 was trained for an NVFP4 cache: only vLLM says so, uncited. Measured against fp16: drift
  q8 < fp8 < nvfp4 (KL 0.003-0.029 at 8-128K), nvfp4 NLL up to +1.3% (prose, 128K), quick score -0.9 points (not
  significant), no speed cost; 2 x 917,504 NVFP4 filled with two 903K-token needles, both found. fp16 stays the default
  (user's choice); configs `qwen4-q8kv-608k`, `qwen4-fp8kv-640k`, `qwen4-fp4kv-896k` / `-448k` / `-384k` / `-1m`.
* **2026-12-05: the layer loop measured, `bnk score`, `--effort`** (`bench/qwen4/LOOP.md`): Qwen4 layers 20-23 x3
  answers 3.7 points fewer of 12,743 multiple-choice questions right (MMLU-Pro 61.7 -> 57.8%), predicts expert text
  4.2% worse (NLL), and with thinking on solved 15 of 40 problems to the plain model's 24 at twice the tokens; more
  elaborate creative builds at ~9x the agent work. The loop stays an experiment (configs `qwen4-loop*`). New:
  `build/bnk score` (teacher-forced scoring of many items, each from a clean state; `/opt/benchmarks/bnk_score.py`
  compares configs with it in 15-60 min an arm), and the server's `--effort LEVEL` / `BNK_EFFORT` (the default
  thinking level, for clients that send none).
* **2026-12-04, v0.6.15: Qwen4 prompts +3-5%, decode +1.5%** (`bench/qwen4/PLAN.md` E9-E14): fp16 weights read the
  block input's fp16 copy on the tensor cores from 3 rows (16 rows a warp; MTP verify windows), the DeltaNet
  recurrence prefetches the next token's inputs (-29% kernel), the prompt path's hc combine + norm + fp16 copy in one
  pass and hc_mix writing the GEMM input, indexer scores many rows a launch. Bit-identical except 3-row windows
  (activations rounded to fp16, as 4+ rows already were). Served 8K 4,583 -> 4,810, 136K 5,290 -> 5,493 tok/s.
  Next (notes, not started): a block-sparse prompt attention kernel (~5-8% at 64K), moe_tc tiles (~5-9%), chunked
  DeltaNet (pays only on fp16 tensor cores: a precision trade).
  Possible later (not started, user's choice to stay on Q8): **Qwen4 at full precision** (BF16 -> F16): the routed
  experts 35.8 -> 66.0 GB and the head 0.54 -> 1.03 GB (the rest of UD-Q8_K_XL is BF16 already); ~71 GB on the GPUs
  against ~58 usable, so 13-15 GB of experts in RAM (placed by routing counts) and 128-256K of context. Estimates:
  decode ~70-90 tok/s with MTP (143 now; ceiling 210 -> 160), prompts ~3-4K tok/s at length; Q8_0 experts are
  usually ~0.001 KL from BF16, so measure first (llama.cpp CPU reference, BF16 vs Q8_K_XL). Needs ~71 GB of disk.
* **2026-12-04, v0.6.14: Qwen4-35B-A3B** (`bench/qwen4/PLAN.md`, `THEORY.md`): Unsloth UD-Q8_K_XL on the Flash-Next
  engine (fused tensors split at load, the Qwen4 template, an MTP drafter built from the checkpoint with Q8_0 experts).
  NLL against llama.cpp within bnk's own noise. Greedy decode with MTP 139.8 -> 143.1 tok/s (ceiling ~210 plain);
  prompts 1.3K 2,585 -> 3,287 tok/s, 8K 3,890 -> 4,606, 66K 5,053 -> 5,457; ~2.5K follow-ups 1,791 -> 3,730. From:
  cuBLAS reads plain F16 weights in place (+4-9%, bit-identical), QSA prompt attention 2 rows a block for 8 heads a KV
  head (+3-5%), one-chunk reads split so both GPUs overlap (F16 dense weights only; -5 to -20% to 16K), an F16 GEMV for
  1-3 rows (-1.9% a forward). KV pool 786,432 tokens (768K and six parallel 123K needles found). No gain: draft
  length, expert GEMV lanes, Q8 hc weights. Also: `--no-mtp` now wins over a config's drafter.
* **2026-12-03, v0.6.13: Q8_0 mid-size prompts -15%** (`docs/PP-OVERLAP.md`): prompt passes of up to two chunks
  (follow-ups to ~4K tokens) hand the CPU pool a layer's coldest outside experts, sized per pass, while the copy engine
  streams the rest (`BNK_PF_CPU_SHARE` 0.4 in the flash-q8 config). Paired on identical texts: ~2.5K follow-ups
  8.22 -> 6.99 s (8/8), cold 8K reads and short turns unchanged. Longer groups keep the copy only (the CPU's cost
  grows with every token while each copy serves the group: cold reads lost 8-23% with a share).
* **2026-12-03, v0.6.12: Flash-Next Q8_0 decode ~+20%, DeepSeek decode +6%, long prompts no longer dropped, Inkling
  one engine per GPU** (`docs/CEILINGS.md`: ceilings measured against each engine, every change A/B'd paired):
  * **Q8_0:** the expert cache keeps ~4.6 GiB a GPU more between prompts (a 512-token layout, 256 MiB staging); a
    longer read borrows the rest back cheaply: VMM pieces of 16 MiB and a physical-piece pool (setup 1,020 -> 104 ms,
    give-back 1,950 -> 95 ms), the cache refilled during decode (`grow_async`). The CPU expert pool: the down phase
    blocked over rows and a Q8_0 multi-token dot (bit-identical, 1.75x on 2K-token windows), work claimed in guided
    ranges (8 chunks a thread). Served at temperature 1, one conversation 56.6 -> ~69 tok/s; ~250-token follow-ups
    -27%; CPU misses ~20% -> ~16%.
  * **Fix:** a prompt read longer than a minute (Q8_0: ~85K+ tokens) was dropped as "lost" (telemetry reported the
    request being read as idle); also on master since 21d86ea. 128K and 246K needle reads 3/3.
  * **DeepSeek:** decode attention takes 4 keys a step per warp (+6.1% paired with DSpark). Measured and off: the
    GPU computing missed experts from host RAM over PCIe (`BNK_DS_HOST_SHARE`: 0.76 ms an expert vs ~0.2 on the CPU).
  * **Inkling:** `--ink-split-gpu` (`BNK_INK_SPLIT_GPU=1`) runs one engine per GPU: two agents ~140 tok/s together
    instead of ~104, one agent ~76 instead of ~87, 128K a conversation.
  * Measured and not kept: FlashAttention-V100's D256 kernel for the 27B (9.7 vs bnk's 23-25 TFLOPS), 36 CPU threads
    for DeepSeek, Nsight Compute around DeepSeek (OOM). Parked: a redesigned 27B prompt attention kernel.
* **2026-12-02, v0.6.11: cold starts 5-15x faster, API keys and a Security page** (`docs/COLD-START.md`,
  `docs/SECURITY.md`):
  * **Cold starts:** every load step read the model files through `MADV_RANDOM` mappings (4 KiB faults, ~85 MB/s
    from a cold page cache) and the experts' copy paged the files out after itself. Now read ahead in parallel
    16 MiB reads, experts read from the files (direct when RAM is short, kept in the page cache when not), dense
    uploads through reused pinned scratch on threads. Ready after, cold / restart: IQ3_S 449 -> 54 / 66 -> 31 s,
    Q8_0 609 -> 87 / 120 -> 73, DeepSeek 566 -> 79 / 324 -> 63, Inkling 292 -> 40 / 33, 27B 424 -> 32 / 69 -> 23.
    Outputs byte-identical. The engine log carries a load timeline.
  * **Fix:** every 27B request failed with `topk_rows: scratch` (an allocation inside a CUDA graph capture).
  * **API keys:** off by default; admin and user (API-only) keys, a dashboard sign-in with server-side sessions,
    trusted reverse proxies (Cloudflare Tunnel), CORS origins, request limits; `python -m serve.security` recovers a
    lockout. The usage heat map fills its card at any width.
* **2026-12-02, v0.6.10: prompt reads for Flash-Next Q8 and DeepSeek, a README and quick start that work**
  (`docs/PREFILL-V2.md`):
  * **Flash-Next layer-major groups:** a long read with most experts outside VRAM goes through each layer 16K
    tokens at a time, the layer's experts staged once for the group instead of once a chunk (a 64K Q8 read had
    copied 1,386 GB, 94% of it again). Q8 cold 4K 392 -> 495, 16K 815 -> 1,001, 64K 958 -> 1,606 tok/s; IQ3_S on
    one V100 16K 1,173 -> 1,455; two-GPU IQ3_S unchanged. Cold logits bit-identical.
  * **DeepSeek's prompt helper borrows its VRAM** and is on in `ds-xs`: GPU 1's cost 1.68 -> 0.25 GiB at the same
    read speed, cold 19K 1,233 -> 1,441, 84K 1,002 -> 1,347 tok/s.
  * **The tensor-core expert kernel:** three variants measured (wide tiles, loop interchange, persistent blocks),
    all slower; unchanged, the measurements recorded.
  * **README** rewritten around each model's best numbers and a quick start; `./quickstart.sh` (tested from a
    fresh clone); `setup.sh` no longer stops silently at its last step on a fresh clone.
* **2026-12-01, v0.6.8: your own configs, and two contributed fixes**:
  * **`configs/local/`** (ignored by git): overrides merged over a shipped config, or models of your own
    (`./models.sh add` writes there), so pulling an update no longer conflicts with local edits; shipped configs carry
    no machine-specific paths (`"mtp"` may name a file of the model's download).
  * **#4 (tawek):** two huge prompts sent at once interleaved on the engine's stdin, and the lost requests leaked
    turn slots until the server crawled to one request at a time; a write lock fixes it, and a request is given up
    only when the engine reports serving nothing while it waits (a long prompt read is never cancelled).
  * **#2 (tawek):** a vision placeholder the model emitted as text no longer poisons the conversation (dropped from
    output; orphan placeholders stripped from prompts), Inkling's tokens included.
* **2026-12-01, v0.6.7: Inkling prompts 2x, and its 1M context** (`docs/INKLING-PLAN.md`):
  * **Prompt reads:** the prompt MoE's expert grouping moved to the GPU (the two GPUs took turns waiting on the host:
    busy 58% -> 95%), chunks of 2,048 rows (was 512), and a prompt attention kernel with 32-row blocks and key-split
    scores. Cold 32K 1,076 -> 2,169 tok/s, 128K 880 -> ~1,770; NLL unchanged within summation noise.
  * **`inkling-1m`** (`configs/examples/Inkling-2-Mini-UD-Q8_K_XL-1M.json`): the GGUF's native 1,048,576-token context, one
    slot, replies up to 65,536 tokens, chunks of 1,024. The drafter's full-attention cache (4 GiB at 1M) is split over
    both GPUs by KV heads (`BNK_INK_SPARK_FAR=0` keeps it on GPU 0).
* **2026-11-28, v0.6.5: DeepSeek prompt fix, drafter experts on the GPU, Inkling batching**:
  * **Fix (DeepSeek prompts over 2,048 tokens):** the prompt path's index picks and candidate blocks were chunk-sized,
    so in a group of several chunks the layers that reuse their source's picks used the last chunk's for every chunk
    (earlier rows attended to rows chosen for later ones). 6K prefix, next 1,055 tokens against the exact path: KL
    0.088 -> 0.0041, same top-1 87% -> 97.4%. No speed cost (`docs/PREFILL-SKIP-PLAN.md`).
  * **DeepSeek DSpark:** its 32 hottest routed experts a stage resident on GPU 1 (MXFP4 GEMV on the GPU): CPU expert
    time 6.4 -> 1.2 ms a block, prose +12%, code / math unchanged (`docs/DSPARK.md`; BNK_DS_SPARK_VRAM=0 off).
  * **Inkling:** two conversations' windows in one forward: two agents 76-90 -> 100-105 tok/s together, greedy
    output identical to alone (`docs/INKLING-PLAN.md`; BNK_INK_BATCH=0 off).
  * **DeepSeek prompt helper, off by default:** GPU 1 runs layers 14-19 of a long prompt's skipped groups: cold 84K
    1,027 -> 1,366 tok/s, but decode 2-5% slower, so opt-in for read-heavy work (BNK_DS_PF_HELP=14).
  * Fixed: `DsSpark::step_multi` stepped the last item's slot for every item (latent: rounds never batch drafts).
* **2026-11-26, v0.6.4: top-k scratch fix**: `topk_rows` freed its scratch when a larger call grew it, under the
  Inkling drafter's captured graph (the engine's temperature-1 sampling top-k ran after the capture): an illegal
  access on the first request of most fresh starts. Outgrown buffers are kept now (8 MiB to start).
* **2026-11-26, v0.6.3: Inkling 2 Mini, the fourth engine** (`docs/INKLING-PLAN.md`, `src/inkling`): Unsloth's
  UD-Q8_K_XL (NVFP4 experts, BF16 the rest) tensor parallel over both V100s (half the heads, of every expert and of the
  vocabulary each; two all-reduces a visit by peer pushes; one CUDA graph over both GPUs a decode window), merged kernels
  (1,977 -> 1,274 launches a token), the model's DSpark drafter (2 drafts a round, its head split over both GPUs),
  images (the inkling2v encoder), two conversation slots. Matches llama.cpp (NLL 2.113 vs 2.110 over 2,934 tokens).
  Decode 55 (one GPU) -> prose ~78, code ~101 tok/s at temperature 1; prompts ~1,050 tok/s to 40K. Shared: a two-stage
  top-k, lookup drafts verified without a drafter. Next: two slots' windows in one forward (today they take turns).
* **2026-11-25, v0.6.2: DeepSeek sampling, drafting and two slots** (`docs/PERF-SHARED-PLAN.md`): exact lazy-tail
  sampling (the GPU's head, the whole row only when a draw lands outside it; host sampling 9.4 -> 3.0 ms a round), the
  DSpark Markov step on the GPU, two conversation slots (lanes' window state fixed), warm start of the resident experts
  for both MoE engines, `tools/gpu_busy.py`. One agent ~33 -> ~42 tok/s; two agents 30.5 -> 44.7 tok/s combined.
  Measured and dropped: SMT pool threads, 27B fp16 exchange, GPU 1 in prompt reads, DSpark experts in VRAM.
* **2026-11-25, v0.6.1: DeepSeek conversations parked in RAM and kept on disk** (`docs/DS-PARK-PLAN.md`): two
  agents taking turns at ~115-120K tokens read a later turn in 2.0-5.6 s (was 125-134 s, the whole prompt again),
  whole turns ~145 s -> 28-31 s; after a restart the next turn read in 1.0 s against 132 s cold (the states written at
  quit, `--park-dir`, `BNK_PARK_DISK_GIB`). Fixed on the way: snapshots now keep the window ring (a rollback after a
  long reply read a stale window), the server places DeepSeek snapshots (it looked for `<|im_start|>`, so every new
  user turn re-read the prompt), and SIGINT/SIGTERM let the engine persist before it exits. Decode unchanged.
* **2026-10-26, v0.6.0: the DeepSeek expert cache follows the routing** (`docs/DEEPSEEK-NEXT.md`): adaptive exchange
  of resident experts (the leaving one gets a host copy in a spare blob first; every 4 forwards, 8 in flight a GPU),
  a capped routing-counts file, a teacher-forced verify-window bench (`BNK_ORACLE`). Misses on an essay 79% -> 29%
  within 500 tokens (19.3 -> 29.7 tok/s), on code 52% -> 20% (24.5 -> 32-36 tok/s); quality unchanged. A verified
  window row now costs 0.13-0.19 of a plain round (0.43 static): the DSpark draft head is the next item.
* **2026-10-24, v0.5.2: DeepSeek second pass** (`docs/DEEPSEEK-NEXT.md`): the prompt attention on the tensor cores
  (a fused single pass, 40 -> 9.5 ms per 2,048-token layer-chunk), the CPU tasks' rows copied out compact (a 168 MB
  copy per layer had stalled the compute stream 52 ms), decode's launches fused (48 -> 28 a layer), a PCIe lane that
  pulls the next layer's predicted non-resident experts into spare cache slots while the layer runs (measured 17.6 tok/s against 19-20 with it off, so it ships off by default (`BNK_DS_PULL=1` turns it on)).
  Prompts 467 -> 652 tok/s at 8K, 828 at 16K; decode 19-20 -> 22.4 tok/s with the container on all 48 CPUs and the
  pool pinned one worker a core (the Engram gather on the pool's threads: its 50 ms scheduler mode gone); quality
  unchanged (copy test ppl 1.037, top-1 99.61%).

* **2026-10-24, v0.5.1: DeepSeek prompt path and decode kernels** (`docs/DEEPSEEK-NEXT.md`): the prompt path
  runs layer-major over groups of chunks (each non-resident expert crosses PCIe once per layer per group, the next
  layer's experts prefetched during attention from its router applied a layer early), the compute stream no longer
  queues behind the copy engine, one conversion kernel instead of 16K per layer in the grouped output projection,
  split-K decode attention and spread Sinkhorn mixes, dynamic CPU expert chunking, prompt-lookup drafts. Prompts
  111 -> 279 (2K) / 467 (8K) tok/s, decode 13 -> 17-19.6 tok/s, copy tasks 32 tok/s; quality unchanged.

* **2026-10-24, v0.5.0: DeepSeek-V4.1-Flash** (`docs/DEEPSEEK.md`, plan in `docs/DEEPSEEK-NEXT.md`): a third engine
  for the 763B model with the Engram tables on the NVMe and experts placed disjointly between the two cards and
  host RAM. 13 tok/s decode, ~100 tok/s prompts, exact tokenizer, tool calls.

* **Prompt-path experts on the tensor cores** (2026-10-15, `src/kernels/moe_tc.cu`): nsys on a cold 32K read showed
  61% of GPU 0's busy time in the routed experts' grouped GEMM path: `cublasGemmGroupedBatchedEx` runs one kernel
  per expert (64 us for a 1280 x 2560 x ~40 product, ~4 TFLOPS) after two `dequant_r_k` launches per expert (an
  fp16 copy of every used expert through HBM, ~8 GB per layer and chunk); a 603-token follow-up spent ~70% of its
  GPU time there. Now one launch per layer computes h = silu(gate x) up for every (expert, 64-token tile, 64-row
  tile) and one the down products: the quantized sub-blocks are unpacked once per tile into fp16 `mma.m8n8k4`
  fragments (as the decode GEMV, `kernels/mma.cuh`), the tile's activations are staged in shared memory (double
  buffered, the next step's loaded during the products, the next weights prefetched into L1). The fp16 gate/up,
  int8 activation and fp16 expert copies leave the prompt arena (-~0.5 GiB at 4,096-token chunks, so long reads
  evict fewer experts), and `wexp` (314 MiB) is not allocated. `tests/test_moe_tc.cu` checks every expert format
  against a host reference (relative rms error ~5e-4: the fp16 rounding). `BNK_PF_TC=0` restores the old path.
  Also: a pipelined read now takes chunks of even size (2,100 tokens: 1,050 + 1,050, not 2,048 + 52); splitting a
  one-chunk follow-up in two was worth 14% with the old expert path but not with this one (604 ms whole vs 617-631
  split), so it is opt-in (`BNK_PIPE_PARTS=2`; `BNK_PIPE_SPLIT=0` turns the even sizing off). Long prompts now read in chunks of 4,096 tokens, not 8,192: the bigger layout evicted experts that streamed back
  over PCIe every chunk (35 GB per 64K read) and left a 128K read at 1,375 tok/s. Measured with `bnk pbench`
  (server settings): cold reads 4K 1,289 -> 2,000 tok/s, 32K 1,873 -> 2,752, 64K 2,059 -> 2,901, 128K 1,955 ->
  2,905; 603-token follow-up 775 -> 605 ms; decode unchanged. Not kept: 128-thread blocks (two per SM:
  slower, each block stages its own tile), the dp4a list kernels for every expert (`--gemm-min-tokens 1e6`:
  follow-up +13% but 32K reads -10%), and a variant whose quad pairs split the tokens instead of K (4 accumulator
  tiles per thread, the weights shared by shuffles, two blocks per SM at 128 registers): with the spills its
  cap forces, the IQ2_S / IQ3_XXS layers of GPU 0 ran 3x slower. ncu on the kept kernel: 8 warps per SM, issue
  slots 40% busy, 4.9 cycles per issued instruction (latency-bound, not tensor- or memory-bound), so the next
  step is a register diet without spills.
* **Decode: fewer launches per layer** (2026-10-15): silu(lo / hc), silu(gate) * up and the DeltaNet gated norm
  run inside the quantization pass of the GEMV that follows them (`quantize_act_silu`, `quantize_act_silu_mul`,
  `quantize_gated_norm`), and the shared expert's gate sigmoid inside `moe_reduce` (`raw_gate`): 5 launches fewer
  per layer. Greedy output unchanged token for token.

* **GPU efficiency, part 1** (2026-10-14): (a) the dp4a GEMV at 5-8 rows was bound by instruction issue (the dot
  product and its scales repeated per row): `gemv_mma_k` unpacks each sub-block once into fp16 registers and uses
  the tensor cores (`mma.m8n8k4`), 8 rows per warp, quad pairs on consecutive sub-blocks, K split over a block's
  warps and summed in a fixed order. 8 rows: attn_qkv 79 -> 49 us, ssm_out 67 -> 45, output head 2.0 -> 1.2 ms;
  error vs fp32 5e-3 -> 3e-4; NLL over 4K tokens 1.7245 -> 1.7211. Used from 5 rows (`BNK_GEMV_MMA_MIN`); at 4
  the dp4a kernel is as fast. (b) BF16 matrices (except the router) load as F16 and use the same kernel. (c) The
  expert gate/up kernel read 12.7x its weight bytes through L1 (IQ grid lookups in global memory): tables in
  shared memory, and no activation staging (occupancy). Per forward 16.45 / 14.76 -> 14.75 / 13.21 ms; decode
  78 -> 86-88 tok/s at equal acceptance. Tools: `bench_moe`, `bnk nll`, `bench_gemv` error column.
* **GPU efficiency, part 2** (2026-10-14, overnight; per forward 14.75 / 13.21 -> 11.88 / 10.77 ms, each step
  measured alone, same tokens unless noted):
  * Tensor-core GEMV: no loads for tokens past the window (5 tokens: ssm_out 45 -> 33 us), used from 4 tokens; K
    split so a warp's share is a multiple of 4 sub-blocks (attn_q 45.5 -> 39.9). 16 rows per warp: no faster.
  * Routed experts: a block runs its expert's own token count (packed, a block-uniform switch; the mask test inside
    the loop was predicated, so all NT dot products issued), up to 4 per pass; 8 lanes per row for several tokens.
    IQ2_S layer 196 -> 179 us at 5 tokens.
  * Side streams captured as parallel graph branches: 13.57 -> 13.07, 12.26 -> 11.76 ms.
  * Fusions: norm + quantize, mix + quantize (12.80 -> 12.45), combine into the next norm (-> 12.26), route + plan
    (-> 12.13), wait into reduce. Vectorized norms 9.1 -> 4.3 us, route_topk 12.2 -> 8.1, moe_reduce 8.8 -> 6.7.
  * DeltaNet recurrence over 4 warps per column block: 19.4 -> 12.0 us per layer (NLL 1.7184).
  * Draft head re-quantized to Q4_K: draft step 0.82 -> 0.72 ms, same acceptance.
  * Two lanes on by default (2 / 3 conversations: 83 / 131 -> 106 / 159 tok/s at the time; 137 / 173 now).
  * MoE sums in each token's routing order; `BNK_EXACT=1` for window-size-independent kernels (batched / two-lane
    == alone, token for token).
  * Tried, not kept: 16 rows per warp in the tensor-core GEMV (no faster), a 64-register cap on the expert kernels
    (spills), 8 warps for the recurrence (no faster), the router as F16 (1.2% faster, NLL noise-level worse; opt-in
    `BNK_ROUTER_F16`), the expert activation folded into the down kernel (its recompute costs what the launch
    saves), dropping `volatile` from the mma asm (no change).
* **`top_k: 0` sampling** (2026-10-14): from the GPU's 1,024 candidates and a row normalizer (`row_expsum`); the
  host path sorts only the head it needs. 25.7 -> 65.7 tok/s for such requests.

## Other areas (from the 78K nsys profile, 2026-10-05)

* **DeltaNet recurrence** (`gdn_rec_k`): ~10% of GPU time while reading a prompt.
* **fp16 GEMMs** (cuBLAS / CUTLASS): ~36% of GPU time while reading a prompt: shapes, kernel picks (wmma vs
  s884), fusing the small ones.
* **Decode is expert-miss bound**: CPU experts run at DRAM bandwidth (~50 GB/s) and the GPU waits on them ~29%
  of the time; a PCIe expert prefetch was measured slower (-21%).
* Older open items: HC fusion, int8 KV, faster `moe_plan`, T=8 GEMV (see 6).
* **First-turn reads dominate the multi-agent benchmark** (121 s of ~275 s in the 3-agent run): the prompt path
  (GEMMs, expert streaming) is now the biggest lever there.

## Done

* **Two GPUs as a pipeline** (2026-10-09, branch `dual-v100`): `--gpus 0,1` splits the layers into one stage per
  GPU (balanced by memory, `--split` to override); every expert of IQ3_S fits two 32 GB cards. Prompt chunks
  overlap across the GPUs; `BNK_PIPE_DECODE=1` keeps two batches in flight during decode. Checked as two stages on
  one card (greedy tokens equal to one GPU, park_check, serve_check, `bnk multi --pipe`). A fully resident stage
  (layers 0-19, nsys): 10.8 ms per forward at ~3.5 rows, 17.7 ms at 8 rows, prompts 2,404 tok/s for 20 layers; the
  GPU is then busy back to back, dense GEMVs 46% of it (`gemv_r_k` 33.5%, `gemv_f_k` 12.8%), the experts' gate/up
  and down 27%. Details: `docs/DUAL-GPU.md`.

* **VRAM budget follows the driver** (2026-10-06, v0.1.3): an agent session with more conversations than slots
  (~60 parks/resumes) failed requests with `CUDA VMM create: out of memory`. Cause: forward-graph LRU churn
  (batched layouts vary; 32 kept) refunded each destroyed graph's measured ~18 MiB to the budget, but the driver
  keeps destroyed-graph memory and instantiates the next graph in it (measured ~0): ~1.5 GiB of phantom free
  VRAM, which the expert cache grew into. No refund on destroy; `VramBudget::sync()` re-derives the limit from
  `cudaMemGetInfo` (used + driver free - reserve, below used when under the reserve) on every `make_room` and
  before the cache grows back, reclaiming in up to 4 rounds; `ElasticBuf::ensure` unwinds a partial mapping on
  OOM and retries once. Drift in the same workload: -1,486 MiB -> -134 MiB, no failed requests. Console and
  dashboard show the combined decode rate of all requests in flight (`gen_tps_total`, wall time).
* **Decode while a prompt is read** (2026-10-06, v0.1.2): `bnk serve` runs the other requests' rounds between a
  read's prompt chunks, for `BNK_READ_SHARE` (0.5) of each chunk's time, never after the last chunk (whose logits
  seed the first token). An agent decoding while another agent's 42K-token first turn is read stalled 36.1 s at
  most; now 6.7 s (346 token deliveries during the read), the read itself 36 -> 52 s wall. Closed-loop 3-agent
  throughput unchanged (the GPU is busy either way). Found on the way: the prompt path sized its expert staging
  from the cache's resident count, which misses swaps in flight (old expert unmapped, new one not yet mapped);
  with batching's every-step adaptation that crashed reads ("expert staging too small"). Now sized from the exact
  unmapped count, before every chunk. `tools/serve_check.py`: concurrent serving with interleaved reads == alone.
* **Batched drafting** (2026-10-06, v0.1.2): every conversation's drafter pass of a round in one forward
  (`MtpLayer::run_multi/step_multi`: per-slot drafter KV and sparse attention, shared projections / MoE / head,
  `argmax_prob_rows`). Drafts identical to per-conversation drafting (same forwards, same tokens on the exact
  tier). 3 conversations decoding together: drafting + verify + commit per round 7.99 -> 6.04 ms, 80.8/85.7 ->
  86.9/90.9 tok/s (+6-7%); the closed-loop server benchmark shows no difference beyond noise (rounds there often
  batch fewer conversations).

* **Batched decoding of several conversations** (2026-10-06): the engine holds `--slots` conversations (default 3
  in the server) with their own KV, DeltaNet / PLE state, snapshots and drafter KV; one forward runs every active
  conversation's window (rows concatenated, <= 8): norms, GEMVs, MoE and head once over all rows, attention /
  DeltaNet / PLE per conversation on its own state. `bnk serve` admits up to `slots` requests and decodes them
  together; the rows of a round go first to each pending token, then to drafts round-robin. Exact: each
  conversation's greedy tokens decoded in batched rounds equal its tokens decoded alone (plain and MTP; parking
  checked with 1 and 3 slots). Findings: three conversations mixed in one expert cache miss more (21% vs 14.6%
  one at a time), so with slots > 1 the cache adapts every forward and swaps up to 32 experts (3 conversations:
  72-76 -> 84 tok/s; one conversation: no change); each batched layout is its own CUDA graph (~18 MiB of VRAM:
  slot-ordered layouts, an LRU of 32, charged to the VRAM budget). Measured: engine-level 3 conversations at
  ~40K, 65-68 -> 84 tok/s total (+24%); through the server, 3 agents x 3 turns of up to 1,500 tokens: 31.2 ->
  35.7 tok/s overall (+14%, the same 117 s of first reads in both), ~54 -> ~63 tok/s while decoding (+17%).

* **Drafting and commit overhead** (2026-10-06): an nsys trace grouped by graph launch showed the commit (the
  DeltaNet recurrence replayed over the kept rows, ~0.8 ms of GPU time) hidden inside the drafter's timing, the
  draft argmax on one block (84 us for 144K logits) and 37 small conv-shift launches per commit. Now the commit runs
  on its own stream and overlaps the drafter (joined before anything touches the recurrent state), the argmax
  uses many blocks, the shifts are one kernel, and the drafter no longer waits for the stream before its inputs.
  Drafting + commit per round 2.97 -> 2.46 ms; decode at 78K 61.5 -> 62.3 tok/s (+1.3%, alternating A/B);
  greedy MTP output still identical to plain decoding. `BNK_COMMIT_SAME_STREAM=1`, `BNK_ARGMAX_ONE=1` restore
  the old behaviour.

* **Sampling on the GPU** (2026-10-06): a sampled row cost 3.0 ms of host time (copying 248K logits and an
  nth_element over all of them for top-k 20), ~2 rows per round. `topk_rows` (radix select on order-preserving
  keys, ties to the lowest index, checked against a host reference in `tests/test_topk.cu`) picks each row's
  top-k on the GPU: 0.64 ms for 4 rows, and only k (id, logit) pairs cross PCIe. The host keeps temperature,
  min-p, top-p and the draft acceptance over the k candidates (same code for both paths). 3 agents at ~45-50K:
  time between verify forwards 7.15 -> 3.57 ms (median), decode 54.0 -> 61.9 tok/s (+15%). Used when top_k is
  1..1024 and there are no repetition/presence penalties (those change which tokens are the top k); otherwise,
  or with `BNK_HOST_SAMPLER=1`, the host path as before. Known slow case: top_k 0 on the host (27 ms per row).

* **Batching feasibility** (2026-10-06, `BNK_ROUTE_LOG` + `tools/batch_sim.py`): 3 agents at ~45-50K tokens,
  3,430 verify forwards logged with every row's routing, residency, per-layer GPU timestamps and CPU expert times.
  Per-layer cost model fitted on them (GPU experts R2 0.95, CPU misses R2 0.88) predicts the measured forwards
  within 4.2% (median; bias -2.4%). Merging the 3 conversations' windows round by round: per layer 18.8 resident +
  2.0 missed distinct experts for one conversation become 48.2 + 5.9 for three (the CPU work triples, but runs
  once per step instead of once per conversation). Taking turns 53-54 tok/s total; batch of 2: 69-79 tok/s;
  batch of 3: 75-91 tok/s (the range is per-conversation vs batched drafting). Holding three conversations' KV in
  VRAM costs the expert cache 20-30% of its slots: 74-90 tok/s. Verdict: worth building. Caveats: windows past 8
  rows are extrapolated linearly (the kernels stop at 8 today); the agents were synthetic (repository code).

* **Real multi-agent workload on the parking server** (2026-10-06): 132 requests of the user's coding agent
  (contexts 9-92K): prompt reading 26% of busy time (93% before parking), follow-up turn reads median 1.6 s
  (p90 4.3 s) with 97.8% of each prompt reused, decode median 62 tok/s, 31 requests ran in several time slices,
  no parked conversation dropped. Generation is now the larger share: steps 3a/3b.

* **Sparse prefill attention kernel** (2026-10-05): the attention kernel 88.8 -> 50.1 ms per 8K rows (1.77x,
  `tests/bench_qsa_attn.cu` on real selections); a 78K-token read 63.3 -> 58.8 s (+7.1%, 1,237 -> 1,331 tok/s),
  68.1 -> 63.5 s with MTP. What helped: one launch over the chunk instead of per 64 rows, 8 warps with the output
  kept in accumulator fragments, and loading the next tile's keys/values during the current one. What did not:
  sharing a block between 2-4 neighbouring rows over the union of their selections (the union is 1.9x one row's
  for 4 rows, so loads halve, but the extra masked tensor-core work and lower occupancy made it slower; the
  variant stays in the code, `qsa_attention_prefill_multi(rows=2|4)`, for a later look). `BNK_QSA_PER64=1`
  restores the old per-64-row path.

* **Parked conversations + time slices** (2026-10-05): several agents take turns without re-reading their
  prompts; 3 agents at ~45-50K tokens: turn reads 41 s -> 2.0 s, run 721 s -> 256 s.
* **FlashAttention evaluated** (2026-10-05): upstream needs sm80+; the V100 fork (peisuke, `v100-sm70-support`)
  ties PyTorch SDPA / xFormers in its own report and cannot do QSA's 4-token sparse gather or the output gate. The
  speedup available is in our own kernel (step 1).
