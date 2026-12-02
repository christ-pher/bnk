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
