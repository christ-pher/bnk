# Prompt reads, round two (branch prefill-v2, 2026-12-01)

Three items, in order: Flash-Next Q8's repeated expert copies, the tensor-core expert kernel every MoE engine shares,
and DeepSeek's prompt helper without its decode cost.

## 1. Flash-Next: layer-major groups (done)

Details and measurements: `docs/FLASH-NEXT-PREFILL-PLAN.md`, "Layer-major groups". Q8 cold reads 4K 392 -> 495,
16K 815 -> 1,001, 64K 958 -> 1,606 tok/s; IQ3_S on one V100 16K 1,173 -> 1,455; two-GPU IQ3_S unchanged (groups only
when half of a stage's experts are outside VRAM). The cold read's logits are bit-identical.

## 2. The tensor-core expert kernel (`moe_tc.cu`): measured, unchanged

Nsight Compute on IQ3_S's gate/up launch inside a real 8K read: one 8-warp block a SM (255 registers: 12.5%
occupancy), 0.55 eligible warps a scheduler, issue slots 39% busy, the tensor pipe active 29% of the time; 37% of the
issued instructions are mma. Stalls per issued instruction: fixed-latency waits 1.25, long scoreboard 0.94, math
pipe throttle 0.38, short scoreboard 0.29, barrier 0.26. The card draws ~142 of its 150 W while it runs and the
SM clock drops to ~1,200 MHz (of 1,380).

`bench_moe_tc` on each engine's routing shape (layer 3; ms for gate/up + down), against the kernel as it is:

| | as is | wide tiles | loop interchange | persistent blocks |
|---|---:|---:|---:|---:|
| IQ3_S, 8,192 tokens, 512 experts, k 10 | 31.3 | 52.9 | 32.6 | 34.9 |
| IQ3_S, 2,048 tokens | 9.3 | 19.5 | 10.3 | 9.9 |
| Q8_0, 2,048 tokens | 9.2 | 18.5 | 10.2 | 9.7 |
| DeepSeek IQ2_XXS, 8,192 tokens, 384 experts, k 6 | 119 | 194 | 125 | 128 |

* **Wide tiles** (128 tokens a block, one 8-row group a warp, gate and up warps paired through shared memory):
  each unpacked weight serves twice the tokens, but a block covers half the rows, so the fp16 activation tile (far
  larger than the quantized weights) is loaded twice as often per unit of work. About 2x slower.
* **Loop interchange** (K-step pairs outside, the 8 token groups inside: 16 independent accumulator chains instead
  of 4, B fragments read per group): aimed at the fixed-latency stalls; 4-10% slower.
* **Persistent blocks** (a block a SM looping over the tiles in launch order: the IQ tables copied once a block):
  3-9% slower; tiles hold different token counts and a static share leaves blocks waiting on the slowest.
* All three were exact (`test_moe_tc`: the same errors against the host reference as the kernel as it is, on
  IQ2_S / IQ4_NL, Q8_0 and IQ2_XXS layers).

The bound: replacing the weight loads and unpacking with constants makes the kernel only ~30% faster (IQ3_S 8K
31.3 -> 22.0 ms, Q8 9.2 -> 6.5, DeepSeek 119 -> 82), and even then it reaches 31-42 TFLOPS: the mma path itself,
under the power cap, is most of the time. Volta has no asynchronous copies or `ldmatrix`, and the accumulators in
registers bound the tile, so this design sits at a local optimum. The kernel stays as it is; a further gain needs
a different design (warp-specialized loading, or fp16 weight copies for the hottest experts, which the
no-requantization rule excludes).

## 3. DeepSeek's prompt helper without its decode cost (done)

The helper (docs/PREFILL-SKIP-PLAN.md, item 2b: GPU 1 runs layers 14-19 for a long prompt's skipped groups) read
84K cold 33% faster but held layers 14-19's dense weights (0.85 GiB) and their mirror's full context on GPU 1 for
good: 178 fewer resident experts, so it stayed off by default. The DeepSeek cache cannot shrink (a resident expert
has no host copy), so the helper now borrows instead:

* **Weights:** `DsModel::park_prompt_layers` moves layers 14-19's matrices to pinned RAM at load (the stacked
  shared-expert halves stay views inside their allocation); `help_acquire` copies them into `help_arena_` (an
  elastic buffer on the budget) before the skipped groups, `help_release` frees it after them.
* **Mirror:** its compressed KV and index keys are mapped only for the conversation being read (`help_seq_`,
  `ctx_l0()`), and unmapped for every slot after the read.
* **Room:** the cache no longer holds the mirror's full context back. A read borrows from the context's headroom
  (weights + its own mirror + 64 MiB); when that is short it runs without the helper (the console says so).
  `BNK_DS_PF_HELP_HOLD=1` keeps the weights' VRAM out of the cache instead (always room, 0.84 GiB less cache).
* **GEMM workspace:** a weight larger than the workspace now goes by row ranges (`Gemm::run_h`), so the helper
  stage's workspace is sized for its own layers (layer 14's Engram projection had grown it by ~0.2 GiB).
* `BNK_DS_PF_HELP_ELASTIC=0` restores the permanent helper.

`bnk pbench`, ds-xs on two V100s, cold reads then a 200-token follow-up and 256 tokens of decode:

| | GPU 1's expert cache | 19K cold | 84K cold |
|---|---:|---:|---:|
| no helper | 17.06 GiB | 1,233 tok/s | 1,002 |
| permanent helper | 15.38 | 1,467 | 1,353 |
| elastic, weights held back | 15.96 | 1,452 | 1,334 |
| **elastic (default)** | **16.81** | **1,441** | **1,347** |

The helper's VRAM cost on GPU 1 falls from 1.68 to 0.25 GiB (about 26 experts of 1,701 instead of 178) at the same
read speed. Decode in these runs moved 23-33 tok/s with the drafter's acceptance, run to run, so it shows no
difference between the variants either way. First-token logits: every variant's rows within KL 0.007 of each other
with the same top token, the same spread as two runs without a helper (the cache's state differs between runs).
Through the server (ds-xs, now with the helper in its config): a 38K-token prompt read at 1,430 tok/s while a short
request arrived, a follow-up reusing 38,279 tokens; both answers correct.
