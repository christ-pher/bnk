# Ceilings review and hill-climb (branch `ceilings`, from 2026-12-02)

Each engine's measured speed against its theoretical ceiling, then one change at a time A/B'd with controls on both
sides (control, candidate, control; median of >= 6 decode samples; accept only if the candidate beats both controls
and regresses nothing by more than ~3%). Every experiment, kept or rejected, is logged below with its numbers.

Main model since 2026-12-02: **Flash-Next Q8_0** (`./run.sh flash-q8`), chosen for precision. Quantization changes to
it are out of scope; everything else (placement, drafting, kernels, scheduling) is in.

## Hardware (measured on this machine)

| | measured | notes |
|---|---|---|
| Host DRAM read, 24 threads (AVX2) | 101.8 GB/s | 48 threads (SMT) 93.6; 8 x DDR4-2400 = 153.6 spec |
| V100 HBM2 (PG500-216, memory at 1,107 MHz) | **1,062 GB/s** read stream, 1,029 GB/s copy (read + write) | both cards; `build/bench_hw` |
| Host -> device / device -> host, pinned | 13.1 / 11.8 GB/s | PCIe 3.0 x16, each card |
| Peer copy | 13.2 GB/s; 7.2 us per 9 KiB copy | iommu=pt, no NVLink |
| Clocks under a memory-bound load at 150 W | SM 1,380 MHz flat, 114-116 W | the tensor-core prompt kernels drop to ~1,200 MHz (PREFILL-V2.md) |

## Ceilings (from the GGUFs' tensor sizes)

Bytes per decoded token at short context; the decode ceiling is bytes / 1,062 GB/s (a first pass assumed 800 GB/s:
these boards' HBM2 runs at 1,107 MHz, so every ceiling is a third higher than first estimated).

| Engine | bytes a token | ceiling (no drafts) | measured before this branch |
|---|---|---|---|
| 27B Q8_0, tensor parallel | 26.3 dense + 1.35 head = 27.6 GB, half a card | ~77 tok/s | 46.4 (60%); DFlash2 served 88-91 of ~165 |
| Flash-Next IQ3_S, pipeline | 3.64 dense + 0.98 experts + 0.52 head = 5.1 GB | ~207 | 102.5 greedy prose with draft 7 (~45% of ~230) |
| Flash-Next Q8_0, pipeline | 4.11 dense + 2.51 experts + 0.68 head; 37% of experts in VRAM | see the Q8_0 section | 65 at 4K, 46 at 64K |
| Inkling, tensor parallel | 2.8 dense + 2.45 experts + 0.93 head = 6.1 GB (48 layer visits) | ~346 | 71.9 plain (21%), served prose 78 / code 100 |
| DeepSeek ds-xs | 5.25 dense + 2.33 experts, 29% of them missed to the CPU | ~60 (CPU-bound) | ~26 plain, 42 with DSpark |

## Work list (in order)

1. Hardware ceilings (bench_hw, DRAM).
2. Flash-Next Q8_0: baseline (served c1 / c2, prompts 4K / 16K / 64K, decode at depth) and a decode profile (verify,
   CPU experts, misses, PCIe), then its levers.
3. Inkling: one engine per GPU (two replicas) against tensor parallel, for one and two agents.
4. DeepSeek: the CPU IQ2 expert dot (34 GB/s of the 102 measured).
5. 27B: long-context prompt attention. **TODO (parked 2026-12-03 by the user's choice, DeepSeek first)**: a redesigned
   `attn_tc_k` that keeps less state per warp (O and Q fragments) so each K/V fragment serves more query rows (e.g. 16
   rows a warp, warp pairs splitting the 256 output columns), aiming at ~40 TFLOPS from ~23. Helps only the 27B's long
   reads (64K -16%, 128K -25%, 250K -35% est.); 3-5 days. Measure with `build/bench_dense_attn` (output hash).
   Findings below ("27B long-prompt attention").

Not to repeat (rejected before, see docs/HISTORY.md and the memory of past work): persistent decode kernel,
Flash-Next tensor parallel, chunk pairs, buffer knobs, CPU share, DMA mailbox lane, signed-grid IQ2 table, SMT pool,
requantizing dense weights.

## Log

### 2026-12-02: Flash-Next Q8_0 baseline (served, `./run.sh flash-q8`, master 2aef021)

Skill bench (`bench.py`, temperature 1, seed 1): one conversation 56.6 tok/s (median of 6: 53.4-60.7, 2.1 tokens a
round, 13-27% of expert uses on the CPU), two conversations 83.4 tok/s together; cold prompts 2.8K 261 tok/s
(10.9 s), 10.9K 821, 43K 1,388. Agent turns (`bench/followup.py`, real docs + C++ text): cold 7.9K 13.1 s, then
+43 tokens 0.56 s, +235 1.33 s, +826 2.5 s, +2,648 8.0 s (329 tok/s, flat).

Where it goes:
* **Decode is bound by the CPU misses.** One missed expert is 5.2 MB of DRAM; the pool reads it at ~63 us (83 GB/s of
  the 102 measured), so ~8 misses a layer are ~0.5 ms a layer, ~24 ms of a ~37 ms round. The kernel is at the DRAM
  roofline already: only fewer misses help. From the routing counts (static ranking): 37% of experts in VRAM (today,
  44 GiB) miss 23.0%; 45% (54 GiB) 16.1%; 50% 12.6%. Between prompts ~4.6-4.9 GiB a GPU holds prompt buffers and
  expert staging.
* **Prompts of 512+ tokens stream every outside expert over PCIe**: ~40 GB a stage at 13 GB/s, 3.1 s, and a group
  under 16K runs the two stages one after the other: ~6.2 s of copies in a 2.6K follow-up's 8.0 s.
* **The CPU pool on prompt-shaped work** (`BNK_PROMPT_TOKENS=N build/bench_cpu_experts`): 27 us per (expert, token)
  at 256 tokens, 33 us at 2,048 (24 threads), against ~10 us from the single-thread dot speed.

### 2026-12-02: CPU pool, prompt-shaped windows (kept, bit-identical)

1. **Down phase blocked over output rows** (`BNK_CPU_DOWN_BLOCK=16`, from 64 tasks; 0 = old loop): the old loop took
   one output row at a time over every expert group, re-reading all the window's quantized activations (~14 MB at
   2,048 tokens) for each of the 2,560 rows. Same products, same per-token order: output hashes identical.
   2,048 tokens 672 -> 451 ms a layer, 256 tokens 70 -> 64 ms.
2. **Q8_0 multi-token dot** (`mdot`, `BNK_CPU_MDOT_Q8=0` off): ggml's AVX2 kernel with the weight block's load and
   |w| hoisted out of a 4-token loop, one accumulator and the same horizontal sum: bit-identical (hashes match).
   2,048 tokens 451 -> 384 ms a layer, 256 tokens 64 -> 55 ms.

Together 1.75x at 2,048 tokens (672 -> 384 ms; 33 -> 19 us per expert-token), 1.27x at 256. Phases at 2,048 tokens,
24 threads: gate/up 238 ms, down 140 ms; ~12 GMAC/s a core at 24 threads, 16-19 at 12 (the per-block float
accumulation that bit-exactness keeps). End-to-end effect: short turns (< 512 tokens, the CPU/PCIe split path) and
decode windows with shared experts; to be measured through the server.

### 2026-12-02: Q8_0, a bigger expert cache between prompts (kept: in the flash-q8 config)

Greedy decode A/B through the server (`bench/ab.sh`: 8 prompts x 512 tokens, temperature 0; then the agent turns):

| run | cache (GPU 0 / 1) | decode median | CPU misses | cold ~8K | +~250 | +~2.6K |
|---|---|---:|---:|---:|---:|---:|
| ctl-1 (master) | 37.4% / 35.5% | 62.5 | 17.8% | 13.4 s | 1.38 s | 7.99 s |
| `--prefill-small 512 --stage-small-mib 256` | 44.6% / 42.2% | 69.7 | 12.5% | 15.6 s | 1.20 s | 11.1 s |
| ctl-2 (master) | | 58.8 | 20.3% | 13.3 s | 1.33 s | 7.94 s |
| + 64 MiB prompt-buffer pieces + async give-back | 44.6% / 42.3% | 67.5 | 16.3% | 13.0 s | 1.26 s | 8.98 s |
| + 16 MiB cache pieces | 44.6% / 42.2% | 70.2 | 15.9% | 12.8 s | 1.27 s | 8.41 s |
| ctl-3 (master) | 37.3% / 35.3% | 66.9 | 18.1% | 12.3 s | 1.45 s | 7.85 s |

The small buffers alone (2026-10-16 rejected them on FP4-Local: +1.6% decode at a 7.9% miss rate) buy Q8_0 a
fifth more experts and decode, but a read of 512+ tokens paid it back with interest (`BNK_PF_TIMING=1`, a line a
read in the engine log): **setup 1.0-1.3 s** (borrowing ~4.5 GiB a GPU back from the cache) and **give-back
1.9-2.5 s** (the cache refilled before the turn ends). Both are VRAM bookkeeping, not the read:

* CUDA VMM calls cost per piece, not per byte (`scratchpad vmm.cu`, 4.5 GiB): 2 MiB pieces create 60 / map 3 /
  set-access 207 / unmap 110 / release 97 ms; 16 MiB pieces 8 / 0 / 25 / 13 / 15; 64 MiB 2 / 0 / 6 / 3 / 6.
  `ElasticBuf::reserve(..., piece_bytes)`: the prompt staging, buffers and groups in 64 MiB pieces
  (`BNK_VMEM_PIECE_MIB`), the expert cache's layers in 16 MiB (`BNK_CACHE_PIECE_MIB`; its shrink plans with
  `mapped_after_shrink`, whole pieces only; a slot inside a kept piece costs nothing to grow back).
* The give-back no longer waits for the copies (`ExpertCache::grow_async`, `BNK_GROW_ASYNC=0` restores): the slots
  are mapped empty and `fill_empty` fills up to 16 a decode forward on the copy stream (hottest by the adaptive
  score), the adaptive swaps resuming after.

Setup 1,020 -> 480 -> 270 ms, give-back 1,950 -> 600 -> 236 ms (2.6K follow-up). The controls spread 58.8-66.9
tok/s, so 8 greedy prompts are not enough to call the decode gain: a paired 16-prompt run follows.

Then the physical-piece pool (`VramBudget::begin_pool` / `drain_pool`): `cuMemCreate` on memory another buffer had
just released cost 161 ms (staging) and 140 ms (cache) a read, against 2-8 ms on fresh memory: the driver clears
released memory (~18 ms a GiB). Within a read's setup and its give-back the unmapped pieces are mapped again by the
next buffer (the prompt buffers now use the cache's 16 MiB pieces), and the pool is released at the end of each,
so nothing outside the budget (Plex) ever waits on it. Setup 270 -> 104 ms, give-back 236 -> 95 ms.

**Paired A/B, final** (16 greedy prompts x 512 tokens, master and the branch alternating twice: m, c, m, c; per-prompt
ratios; `bench/ledger.jsonl` m2-A .. c2-B):

| | master | branch | |
|---|---:|---:|---|
| decode, per-prompt geometric mean | | | **+12.8%**, faster on 16/16 (min +3.2%, max +19.7%); master vs master 0.997, branch vs branch 0.978 |
| CPU misses (median) | 21.9 / 18.9% | 16.9 / 15.9% | |
| cold ~7-8K read | 13.38 s | 12.32 s | -8.0% |
| +~40 tokens | 0.59 s | 0.56 s | -5.9% |
| +~250 tokens | 1.81 s | 1.31 s | -27.5% (CPU pool kernels, more residency) |
| +~800 tokens | 2.85 s | 2.96 s | +3.7% (this row swung 2.5-6.9 s between master runs) |
| +~2.6K tokens | 7.97 s | 8.16 s | +2.4% |

**Served** (skill `bench.py`, temperature 1, seed 1; the same harness as the baseline above): one conversation
56.6 -> **64.0 tok/s** (+13%), two together 83.4 -> **96.9** (+16%), cold reads 2.8K 261 -> 302 tok/s, 10.9K 821 ->
868, 43K 1,388 -> 1,433; a 66K-token document's three needles found (3/3), its read at 1,485 tok/s.

### 2026-12-02: BUG (on master too): a prompt read longer than a minute was dropped as "lost"

The long-context gate (`bench.py --long`, a ~128K and a ~250K document with three needles) failed on the branch and
on master alike: `serve.engine.EngineError: the engine is idle but never answered this request (it was lost)` after
65 s, while the engine was still reading. The Python side gives up on a request after 60 s of telemetry with
`active == 0`, and the request being admitted (its prompt read inside `Generator::start`) is only added to `active`
after the read: alone on the server, every read longer than a minute reported 0. On Q8_0 that is any prompt over
~85K tokens. `serve.cpp`'s telemetry now counts the request being admitted. After the fix: 128,089 tokens read in
75 s (1,707 tok/s), 3/3 needles, decode 43 tok/s at that depth; 246,230 tokens in 147 s (1,673 tok/s), 3/3, decode
47.8 tok/s.

### 2026-12-02: checks

* `tools/serve_check.py` (Q8_0, three 4.3-4.9K prompts, MTP): PASS (identical alone and together).
* `tools/park_check.py` (Q8_0): PASS with 1 and 3 slots. With `--cache-gib 20` it fails on master as well
  (pre-existing; GPU and CPU experts round differently, residency differs between the runs); a static cache keeps
  the synchronous give-back regardless.
* DeepSeek ds-xs, paired greedy A/B (16 prompts, master and branch alternating twice): branch/master 1.004 (master
  vs master 1.017): unchanged.

### 2026-12-02: Inkling, one engine per GPU against tensor parallel (measured; needs a decision)

Inkling's decode is bound by its ~1,274 dependent kernels and 96 peer exchanges a token, not by its weights
(2.9 ms of HBM a token on two cards vs ~10 ms measured), so tensor parallel buys little over one card:

| | tensor parallel (inkling, 262K x 2 slots) | one engine per GPU (`BNK_INK_TP=0 --gpus N`, 64K x 1 slot) |
|---|---:|---:|
| greedy decode, 16 prompts (median) | 101.3 tok/s | 84.3 (0.83x) |
| served, temperature 1, one agent | 86.7 | ~77 (two engines decoding at once: 76.7 / 76.1) |
| served, two agents together | 103.7 | **~153 (+47%)** |

Two engines would need a front end that pins each conversation to one of them (today's server drives one engine),
and each conversation's context is bounded by one card (~128K with the drafter; 262K does not fit beside the
weights). One agent loses ~11%. Not built: a serving decision for the user.

### 2026-12-02: IQ3_S smoke test found a grow bug (fixed)

IQ3_S keeps every expert in VRAM (100% of a stage). A grow that ran while slots left empty by `grow_async` were
still unfilled planned new slots for the same non-resident experts on top of them, and a full layer asked for more
slots than it has experts: `expert cache: ... bytes exceed the reservation` on the next prompt. `grow_impl` now
counts empty slots as taken (a layer never plans more than n_expert slots). After the fix (served, temperature 1):
one conversation 96.3 tok/s, two 155.5 together, 10.9K read 2,402 tok/s, a 39.5K needle read at 2,935 tok/s, 3/3.

**Built as a flag (the user's choice, 2026-12-02): `--ink-split-gpu` / `BNK_INK_SPLIT_GPU=1`.** `serve/engine.py`
`EnginePair` drives two engines (`BNK_INK_TP=0`, `--gpus 0` / `--gpus 1`, one slot each, context `--split-ctx`,
default 131,072) behind the single-engine interface; a request goes to the engine whose recent prompts share the
longest prefix with it (>= 1,024 tokens keeps it there), else to the less busy one; cancel goes to the request's
engine. Second engine's log: `engine-<config>-gpu1.log`. Measured through one server (temperature 1):

| | tensor parallel | `--ink-split-gpu` |
|---|---:|---:|
| one agent | 86.7 tok/s | 76.3 (-12%) |
| two agents together (3 runs) | 103.7 | 140.2 / 139.2 / 143.5 (**+35-38%**) |
| two agents' cold ~8K reads at once | one after the other | 4.5 / 5.1 s, in parallel |
| their follow-ups (+30 .. +2.9K tokens) | | 0.59-1.95 s: each stays on its engine |

### 2026-12-02: DeepSeek's CPU experts: what limits the pool (corrected)

`build/bench_ds_cpu` (layer 3, IQ2_XXS, decode shape: 3 experts a call, one fixed slice a thread): 0.29 ms an
expert, 31 GB/s; threads 1 2.9 GB/s, 2 5.7, 4 10.3, 8 21.9, 12 31.3, 24 31.8: linear to ~12, then flat.
`build/bench_iq2xxs` (new: real rows, one token, every variant checked bit for bit against ggml's `vec_dot`):

| one core, rows in cache | ns per 256-weight block | |
|---|---:|---|
| ggml `vec_dot` (AVX2) | 21.6 | 3.05 GB/s |
| signs computed in registers (no sign table) | 27.6 | bit-identical, slower |
| the same, 2 rows sharing the activation loads | 29.0 | bit-identical, slower |
| 4 rows | 31.6 | bit-identical, slower |
| ggml's kernel + software prefetch (512 B - 8 KiB ahead) | | bit-identical, no change from DRAM |

**A first reading was wrong**: `/proc/stat` and the load average inside this LXC come from lxcfs and showed ~10
"busy" CPUs; the container's own cgroup used 3% of a CPU, there were no D-state tasks and CPU pressure was zero, and
the user confirmed the host idle (the LXC has all 48 threads; a CPU limit would not help). Measured instead:

* Topology as reported: CPU k's SMT sibling is k + 24 (a throughput-bound pair test halves only that pair).
* Clocks hold: 24 cores of a throughput-bound loop sustain 84-100% of one core alone over 8 s (~3.1 GHz each), but
  individual cores dip intermittently under all-core load.
* The kernel from DRAM, plain threads (no pool), 24 threads over 850 MB: one fixed slice each 40.6 GB/s, the median
  thread at full speed but a few stragglers taking 1.7x as long; ranges claimed dynamically 51.2 (64 rows) / 53.9
  GB/s (512 rows). Page size makes no difference (4 KiB vs THP: 40.3 / 40.9).

So on this CPU the kernel sustains ~54 GB/s from DRAM when the work is balanced; a fixed split waits for the
slowest cores. The DeepSeek engine already claims 8 chunks a thread (40 GB/s at the decode shape); **guided claims**
(`RangeClaim`, `BNK_CPU_GUIDED`, default on: each claim takes the remaining work / (2 x threads), at least 16 rows)
end each phase together: decode-shaped calls 0.67 -> 0.63 ms (~42 -> ~44 GB/s, noisy), the 4-token verify shape -4%.
What is left to ~54 GB/s is per-call cost (a decode call is ~0.6 ms: three dispatches, every thread restarting its
stream). Flash-Next's pool used one fixed slice a thread; with 8 guided chunks (`set_chunks(8)` as DeepSeek) its Q8_0
experts: decode-shaped layers -9..-13% (8 misses 525 -> 464 us), 256-token prompt windows 54.6 -> 42.7 ms (-22%),
output hashes identical. 48 threads (SMT) collapse with the spinning pool (47 threads: 2 GB/s).


**End to end** (paired greedy A/B, 16 prompts, alternating twice, same binary):

* Flash-Next Q8_0, 8 guided chunks vs one slice a thread (`BNK_CPU_CHUNKS=1`): decode **+7.5%**, faster on 16/16
  (control vs control 0.965, candidate vs candidate 0.988); CPU misses and agent turns unchanged. Kept: on top of the
  cache work above.
* DeepSeek, guided vs equal chunks (`BNK_CPU_GUIDED=0`): 0.998 (9/16; control vs control 0.992): no change end to end:
  its CPU experts partly overlap GPU work, so the shorter calls do not shorten the token. Kept (neutral there).

The DeepSeek CPU side is at ~40-44 GB/s of a ~54 GB/s practical ceiling for this kernel on this CPU (not 102: the
IQ2_XXS dot is compute-bound at ~2.2-2.6 GB/s a core from DRAM under all-core load), and no exact kernel variant is
faster; what is left is structural (fewer or cheaper CPU experts), not the scheduling.

**At temperature 1** (the configs' sampling, fixed seeds; how the models are served): one conversation, 8 prompts,
slice / guided alternating twice: 64.2, **70.1**, 66.6, **68.6** tok/s median; paired per prompt **+6.6%** (7/8;
control vs control 1.013). Two conversations at once, six rounds a leg: 92.6, **90.6**, 87.4, **95.5** tok/s mean
(+3.4% on the means, within the rounds' spread: no regression).

### 2026-12-03: 27B long-prompt attention (measured, nothing changed yet)

Baseline on the branch (served, temperature 1): one conversation 93.8 tok/s (DFlash2), a 33K read 1,231 tok/s, 128K
807 tok/s (159 s). Nsight Systems on a cold 64K read (`bnk pbench`, both GPUs, 105 s of kernels): dense GEMMs 44.5%
(~75 TFLOPS a GPU), **prompt attention `attn_tc_k` 38.2% (~21 TFLOPS a GPU)**, DeltaNet recurrence 7.6%.
Attention grows with the square of the length: ~16% of a 64K read would go at ~40 TFLOPS, ~25% at 128K, ~35% at 250K.

`build/bench_dense_attn` (new; the 27B's per-GPU shape: 12 query heads, 2 KV heads, D 256, a 4,096-row chunk at the
end of N keys, random data, output hash): 22.9-24.6 TFLOPS (25.7 on constant data: no rescales). Nsight Compute
(N 8K): L1/shared "Mem Busy" 75%, compute 35%, issue slots 39%, 168 registers and 38.4 KB of shared a block: 2
blocks of 6 warps a SM (occupancy 18.75%); stalls led by long scoreboard (global K/V loads) and MIO throttle (the
shared-memory queue; 28% of shared wavefronts are bank-conflict replays, mostly the V transpose's 2-byte stores).

* **FlashAttention-V100** (1Cat-vLLM `flash-attention-v100`, BSD-3; its D256 forward kernel built unmodified
  apart from removing the torch includes, after reviewing it: device code only): **9.7 TFLOPS** on the same shape
  (32-row blocks, 512 threads, 96 KB shared, O accumulated in shared fp32); 9.0 with its low-shared variant. Its
  advertised 47-71 TFLOPS belong to other paths (the 4,164-line paged kernel with GQA packing and software
  pipelining; the H3 path is D128 non-causal). Not a base to build from.
* **Batched tile loads** in bnk's kernel (all of a thread's K loads, then its V loads, issued before the stores):
  bit-identical, but 210 registers (1 block a SM: -15%), or 168 with spills under `__launch_bounds__(192, 2)`
  (-4%). Reverted. The kernel sits at the register limit for two blocks a SM: a faster one has to cut per-warp
  state (O, Q fragments) to take more rows per K/V fragment, a redesign rather than a tweak.

### 2026-12-03: DeepSeek decode, where a token goes (production: DSpark, draft 5)

`bnk run` + Nsight Systems (`--cuda-graph-trace=node`), ds-xs on both GPUs, ~900-token prompt:

* Plain decode 29.0 tok/s, 34.5 ms a token: CPU experts 14.6 ms, the CPU waiting for the GPU (mailbox) 17.4 ms, GPU
  serial work ~20 ms. Per layer the GPU runs attention, projections and routing, posts the misses (~1.7 a layer) and
  waits in `moe_reduce_k`; the CPU then computes them: the two take turns, each idle about half the token.
* With DSpark (the served setup): a verify round ~70 ms for ~2.1 tokens, of which CPU experts ~40 ms (228 missed
  expert-token pairs a round, ~5.7 a layer) and the GPU waiting for them ~31 ms. Decode attention (`attention_split_k`,
  a block per token and head, keys one at a time) is ~6.5% of a round (96-106 us a layer at ~1K context).

**Host share (built, measured, off by default):** the GPU computes some of a layer's missed experts straight from the
page-locked host store over PCIe while the CPU computes the rest (`BNK_DS_HOST_SHARE` = fraction of the layer's
missed experts, `BNK_DS_HOST_MIN` = only from this many misses). The plan kernel ranks the missed experts by their
tokens in the window and gives the top ones the slot `2^24 + blob index`; a second `moe_hits` over a ggml-layout
region whose base is the store's device address computes them; the store mirrors its blob index in mapped memory
(`ExpertStore::dev_index`, kept in step by assign / release, which run between forwards). Exact: the output follows
the CPU-only run token for token until GPU rounding moves it (42 of 96 tokens identical, then the same text).

| measured (`BNK_HOST_GPU=1 build/bench_ds_cpu`, layer 3) | |
|---|---|
| the hit kernels on one expert in host memory | 0.763 ms (12.0 GB/s, 92% of the link) |
| a DMA copy of the same blob | 0.699 ms (13.1 GB/s) |
| the same kernels on a VRAM copy | 0.042 ms |
| the CPU pool, one expert in a verify window | ~0.2-0.25 ms |

So over PCIe 3.0 the GPU is ~3.5x slower per expert than the CPU pool, and a layer's whole CPU phase in a DSpark round
is ~1 ms: an expert moved to the GPU only helps where a layer misses >= 5 experts. DSpark rounds: share 0.25 from 3
misses 57-59 -> 70-79 ms a round (slower); 0.2 from 5 and 0.17 from 6: within the run-to-run spread (rounds swing
60-75 ms with DSpark's acceptance). Not a gain on this machine; kept off (it would be on PCIe 4.0 or a slower CPU).
The idle second GPU would add a link but not shorten the 0.76 ms an expert takes.

### 2026-12-03: DeepSeek, three smaller items (in progress)

1. **36 CPU threads in wait mode** (`--threads 36`, `BNK_CPU_WAIT=1`; the pool alone: +6% decode-shaped, +10%
   verify-shaped calls, 44 threads collapse): ds-xs with DSpark, 16 greedy prompts, 24 spinning / 36 waiting
   alternating twice: 36.6 / 36.0 / 36.95 / 35.45 tok/s medians, **paired 0.997** (6/16 faster). Rejected: the extra
   threads compete with the engine's own host threads.
2. **Decode attention** (`attention_split_k`, 96-106 us a layer). Standalone (`BNK_BENCH_ATTN_DECODE=1
   build/bench_ds_attn T`, 64 heads, D 512, 128-key window + 512 selected rows; `BNK_BENCH_ATTN_DUMP` compares outputs):
   * 4 keys a step per warp (`BNK_DS_ATTN_ILP`, default on): T=1 77 -> 60 us, T=4 159 -> 130 us; output within
     2-4e-7 of the old kernel (online-softmax order). **Kept: ds-xs with DSpark, 16 greedy prompts, old / new
     alternating twice: 35.6 / 37.2 / 34.8 / 37.0 tok/s medians, paired +6.1% (15/16; control vs control 0.992,
     candidate vs candidate 0.998).** More than the kernel time alone: the DSpark drafter's attention
     (`ds_attention_block`) runs through the same kernel.
   * A block per (token, 8 heads, key split) sharing each staged 32-key tile (one key per lane for the scores, no
     per-key warp reduction): correct (1e-7) but slower (T=1 94 us, T=4 226 us): ~15-19 us a tile at one 49 KB block
     a SM, dependent load chains unhidden. The current kernel's 512 independent warps a token hide latency better
     than an 8x cut in key traffic saves. Removed.
   * The prompt kernel `attention_tc_k` at decode shapes: a flat 0.16 ms (2 x T blocks), better only from T=6.
   * Nsight Compute around the DeepSeek engine OOM-killed the container (and the session) twice: profile DeepSeek
     kernels in standalone benches only.
3. **Mix dots** (`hc_mix_dots_k`, 25 blocks a token, ~17 us twice a layer): 4 chunks a dot (`BNK_DS_MIX_CHUNKS`):
   17.4 -> 22.6 us, slower: the dots were not the bottleneck (likely the one-thread Sinkhorn finish). Reverted.
