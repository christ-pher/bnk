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
5. 27B: long-context prompt attention (tensor cores 25% busy at 250K).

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
