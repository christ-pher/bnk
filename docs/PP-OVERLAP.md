# Prompt processing on RAM-offloaded MoE: a CPU share and stage overlap (branch `pp-overlap`, 2026-12-03)

Q8_0 Flash-Next reads of 512+ tokens stream every expert outside VRAM over PCIe (~80 GB, ~3.1 s a GPU stage at
13 GB/s); a layer-major group of up to 16K tokens copies each once, and with one group the two stages run one after
the other: ~6.2 s of copies in a 2.6K follow-up's ~8 s (docs/CEILINGS.md). Two ideas:

1. **A CPU share of the prefetch path** (`BNK_PF_CPU_SHARE`): the CPU pool computes a layer's coldest outside experts
   (by the cache's routing frequency) in parallel with the copy engine streaming the rest; the pool is 1.75x faster on
   Q8_0 prompt windows since v0.6.12. The CPU set is chosen when the layer's copies are queued (before its routing).
2. **GPU 1 pre-staging** its first layers while GPU 0 runs stage 0 (VRAM-bound: ~1.7 GB a layer).

## Fixed shares (`bench/followup.py`, flash-q8, two passes a setting; tok/s)

| share | +~2.5K follow-up | cold ~8K | ~1K follow-up |
|---|---:|---:|---:|
| 0 (4 passes, before and after) | 334 / 293 / 309 / 296 (~308) | 588 / 666 / 574 / 682 (~628) | 148* / 307 / 283 / 302 |
| 0.2 | 361 / 322 (~342, +11%) | 574 / 559 (~567, -10%) | 284 / 279 |
| 0.3 | 357 / 368 (~362, +18%) | 504 / 571 (~538, -14%) | 291 / 285 |
| 0.4 | 371 / 354 (~362, +18%) | 489 / 480 (~485, -23%) | 310 / 291 |

(*the slow mode of the bimodal ~1K follow-up.) One-chunk follow-ups gain, multi-chunk groups lose: a group copies each
expert once for all its tokens while the CPU's cost grows with every token, and the host blocks on each chunk's CPU
part before queuing the next chunk. So the share is sized per pass (`BNK_PF_CPU_US`, default 20 us an expert-token):
coldest first while the expected CPU time stays under the copy time left.

## Sized per pass, then limited to short passes

* Sized per pass alone (cap 0.4, `BNK_PF_CPU_US` 20): +2.5K ~+8%, cold ~8K still -15% (4 passes each vs 4 controls).
* **Short passes only** (`BNK_PF_CPU_MAX_CHUNKS`, default 2: a ~2.6K follow-up is a 2-chunk group, a cold ~8K read 4).
  Paired (`bench/followup.py` with `FOLLOWUP_SEED` 1-8, the same texts for every leg; control / share / control /
  share; `bench/pair_followup.py`):

| turn | control | share 0.4 | time ratio | control vs control |
|---|---:|---:|---|---:|
| cold ~8K | 12.67 s | 11.86 s | 0.938 (6/8) | 0.956 |
| +~40 | 0.57 s | 0.57 s | 1.000 | 1.002 |
| +~250 | 1.34 s | 1.34 s | 1.002 | 1.000 |
| +~800 | 2.96 s | 2.95 s | 0.999 | 0.994 |
| **+~2.5K** | **8.22 s** | **6.99 s** | **0.850 (8/8)** | 1.000 |

Kept, in the flash-q8 config (`engine_env` `BNK_PF_CPU_SHARE=0.4`); the engine default stays off (IQ3_S and the
other configs keep nearly every expert in VRAM). Reads under ~1K tokens take the older per-expert CPU/PCIe split and
are unchanged.

**The first read after a start does not gain** (merged build, seed 3's +2.6K follow-up: 8.13 s first after the start,
7.06 s after three other reads; control ~8.2 s). The coldest-first choice uses the cache's adaptive score (recent
routing), which is empty until the first forwards fill it; until then the ranking falls back to the long-term counts,
which match the current text less well, and the CPU gets experts the prompt uses. It is never slower than without
the share. In agent sessions (reads between decoded turns) the score is warm.
