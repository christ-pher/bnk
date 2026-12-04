# Qwen4-35B-A3B hill-climb log (branch qwen4)

Rules: one change at a time; control, candidate, control; medians of >= 6 samples; accept only if the candidate
beats both controls and regresses nothing by more than ~3%. Lossless only (no requantizing; precision first).

## 2026-12-04 baseline (bcb1b2d, config qwen4-256k, test server :8091)

* Greedy decode, bench/ab_decode.py (16 prompts x 512 tokens): MTP 139.8 tok/s median (2.27 tok/round),
  no MTP 95.75 (95-98). (A first "no MTP" run was MTP after all: run.sh let the config's drafter override
  --no-mtp; fixed in bcb1b2d.)
* Cold prompts, bench/prefill_curve.py: 1.3K 2,585 tok/s, 2.5K 3,250, 4.3K 3,638, 8.2K 3,890, 17.6K 4,456,
  33K 4,890, 66K 5,053, 136K 4,970.
* Follow-up turns (followup.py): ~1,790 tok/s on +735 / +2,379 tokens.
* Correctness: llama.cpp CPU over 2,047 tokens NLL 2.1674 vs bnk 2.1636; KL 0.020, same top-1 93.1%;
  bnk vs itself (window 1 vs 5) KL 0.019, 92.8%: at the noise floor.

## Experiments

### E1 MTP draft length x cutoff (temperature 1.0, seeds fixed, 8 prompts x 384, thinking off) -- REJECTED (flat)

Control 3/0.5: 143.6, 143.9, 143.6, 143.9, 143.7, 143.6. Candidates: 1/0.5 144.2, 2/0.5 143.8, 4/0.5 144.7,
5/0.5 140.3, 2/0.0 143.2, 3/0.0 145.7 (mean 140.8), 4/0.0 135.2 (worse), 3/0.8 147.4 (+2.6%, one prompt),
4/0.8 146.1, 6/0.8 143.9. Within noise: acceptance saturates at ~2.3 tokens a round while each extra row costs
verify work. Keep the engine default (3 / 0.5). The lever is the cost of a verified row (E2+).

### E2 F16 GEMV v2 (gemv_fx_k: R rows a warp, KS warps split the columns, uncapped grid) -- KEPT (small)

tests/bench_gemv BENCH_COLD=1 (new: cycles >= 64 MB of copies so L2 holds nothing), Qwen4's F16 matrices, v1 ->
best v2 (R,KS): qkv 8192x2048 T1 39.2 -> 35.1 us (1,8), T4 59.3 -> 46.5 (4,4); gate 4096x2048 T1 22.2 -> 19.5;
ssm_out 2048x4096 T1 20.8 -> 19.5, T4 49.6 -> 29.7 (4,8); shared-expert down T4 9.2 -> 7.0 (4,2); hc up (256
columns) unchanged at T1. Same error vs fp32 (~1e-7). In the engine T >= 4 goes to the tensor-core path
(mma_min_tokens 4), which stays faster: forward of 4 rows mma 16.3 ms vs v2 17.3; 8 rows 22.0 vs 25.3. So v2 runs
for 1-3 rows. Fixed-token forward (bnk nll, BNK_NLL_T=1, 644 windows): v1 10.81 / 10.81 ms, v2 10.61 / 10.60
(-1.9%). Kept (BNK_GEMVF_V2_OFF=1 restores v1). Plain greedy run 95.0/95.2 -> 95.7/96.0 tok/s.

### E3 route plan: an 8-values-a-lane variant for <= 256 experts -- KEPT (tiny, identical results)

tests/bench_moe_plan (new): T=1 9.45 -> 8.88 us a launch, T=4 13.05 -> 12.38. The mailbox in host memory costs
~1.4 us of it (device memory: 8.07 / 11.68), but the CPU service loop waits on every layer's seq_req, so it stays.
In the engine the plan kernel shares the SMs with the shared expert's stream (12.1 us median there).

### E4 expert kernels' lanes a row (BNK_MOE_LPR gate/up, BNK_MOE_DLPR down, new) -- REJECTED (flat)

Forward of 1 row: default 10.53 / 10.53 / 10.57 ms; gate/up 8 lanes 10.48, 4 10.82, 32 10.52; down 8 10.51,
16 10.55. moe_gu_r_k runs at ~690 GB/s and moe_down_r_k ~560 GB/s at T=1, but not because of the row split.

Decode plateau (three levers within ~2%): per layer ~30 dependent kernels of 2-7 us with ~1 us graph gaps between
them; F16 GEMVs at ~860-950 GB/s now. Lookahead pipelining (docs/LOOKAHEAD.md) is on by default.
