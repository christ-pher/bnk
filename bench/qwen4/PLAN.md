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

## Prompt processing

Profile, cold 16K (`bnk pdump`, nsys): sparse attention `qsa_attn_prefill_multi_k<1,1>` 923 ms (15.6%, ~6 TFLOPS),
moe_tc 1.27 s (~26 TFLOPS), dense cuBLAS ~0.97 s (~54 TFLOPS), DeltaNet recurrence 0.54 s, dequant_k<F16> 0.24 s,
indexer scores 0.21 s.

### E5 sparse prompt attention: 2 query rows a block for 8 heads a KV head -- KEPT

The multi kernel fills 16-row tensor-core tiles with R rows x G heads; it was sized for Flash-Next's G = 12 and
always called with R = 1, so with Qwen4's G = 8 half of every tile was padding. New variants R = 2 (1 tile),
R = 4 (2 tiles); R = 8 exceeds a V100 block's shared memory. Default R = 2 when G <= 8 (BNK_QSA_ROWS overrides).
cold reads, ms (control R=1 / R=2 alternating): 4K 1191 1147 1180 1139 1175; 16K 3408 3235 3398 3237 3423;
64K 11712 11146 11741 11170 11744 -> +3.3% / +5.2% / +5.1%. Last-row logits vs R=1: KL 4.3e-5, same argmax
(accumulation order in the tiles).

### E6 hyper-connection projections kept F16 (BNK_HCQ8=none in the Qwen4 configs) -- KEPT (precision, free)

16K read: Q8 5044 / 5044 / 5048 tok/s, F16 5067 / 5046; decode forward of 1 row: Q8 10.53 / 10.54 ms, F16
10.57 / 10.57. Within noise both ways, so the configs keep Unsloth's BF16 weights (as F16) instead of a load-time
Q8_0 requantization. (NLL against llama.cpp was within noise either way, E0.)

### E7 cuBLAS reads plain F16 weights in place (no copy into the workspace per GEMM) -- KEPT (bit-identical)

Gemm::run_h copied every weight into its fp16 workspace (dequant_k<F16>), F16 included: 1.0 s of a 64K read.
Direct (BNK_GEMM_F16_COPY=1: the copy), ms: 4K 1168 1073 1172 1073 1160 (+8.6%); 16K 3246 3116 3236 3129 3263
(+4.0%); 64K 11154 10720 11190 10739 11181 (+4.1%). Last-row logits bit-identical (cmp).

### E8 pipelined short reads: split a one-chunk read so the two GPUs overlap (BNK_PIPE_TARGET, new) -- KEPT

A read of up to 4,096 tokens was one chunk: GPU 1 started when GPU 0 finished (2K cold profile: GPU 1 at +447 ms).
BNK_PIPE_PARTS=2 was rejected on Flash-Next because each chunk paid its dense weights' dequantization; E7 removed
that for F16 weights. (The 2K cold profile's ~130 ms of gaps are first-launch module loads, once a process.)
Warm follow-ups after a 512-token prefix (`pdump`, BNK_SPLIT=512), ms, control / targets:
1K: unsplit 322.7 323.1 321.2; 512: 286.1 287.5; 768: 283.4 283.4; 1024 (= unsplit) 323.3 321.7.
2K: unsplit 639.3 639.6 638.5; 512: 494.3 487.8; 768: 507.0 505.3; 1024: 511.5 528.0.
4K: unsplit 948.5 938.1 936.7; 512: 892.7 886.6; 768: 879.1 878.2; 1024: 852.0 852.2.
(A first BNK_PIPE_PARTS=4 run at 2K gave 1,201 ms once; target 512 = the same 4 x 512 split gave 494 / 488.)
8K: unsplit 1784.2 1797.7 1794.8; 1024: 1565.5 1554.4; 2048: 2222.0 (once) 1593.9.
16K: unsplit 2998.5 3002.0 3001.4; 1024: 2928.8 2932.4; 2048: 2859.7 2846.5.
Default rule: parts of n / 8 tokens, clamped to [1,024, the usual chunk 4,096], at least 2 (BNK_PIPE_TARGET=0:
off). First version capped at 2,048 and lost 3% at 64K (10,748-10,764 vs 10,396-10,440 ms); capped at the usual
chunk, 64K splits as before. Final A/B (off / rule, alternating), ms:
1K 322.0 284.1 322.5 287.2 321.6 289.5 322.4 (-11%); 2K 625.7 510.6 643.3 511.8 639.4 510.4 639.1 (-20%);
4K 936.8 847.2 941.5 835.9 937.6 837.1 937.2 (-11%); 8K 1798.3 1555.2 1786.8 1552.5 1798.3 1571.8 1782.0 (-13%);
16K 3273.4 2869.8 3021.9 2871.5 3011.4 (-4.7%); 64K 10398.8 10419.7 10435.3 10445.9 10408.5 (same split).
Two single runs were much slower than their repeats (1,201 and 2,222 ms) and did not recur.
Gated on F16 dense weights (a quantized model's chunks each pay dequantization: Flash-Next keeps whole chunks).
Served (bench/read_repeat.py, 20 new 2K reads each, fresh server): rule median 664 ms (max 721), off 713 (max
782): -7% served (the server also feeds the MTP layer per chunk on the last stage). The occasional 2x `pdump`
runs (3 of ~40 single-shot processes) did not appear in 40 served reads.

## Memory and stability gates (served, final build)

Idle after load: GPU 0 ~21.1-21.4 GB, GPU 1 ~20.6-20.7 GB (every expert resident; K/V mapped as used,
12 KiB a token on each GPU). bench/needle.py (a vault code at depth D, greedy, thinking off):
* 768K config: 392,727 tokens depth 0.5 FOUND (read 92.9 s); 767,556 tokens depth 0.3 FOUND (240.6 s) and depth
  0.9 FOUND (247.6 s); peak 29.9 / 31.3 GB of 32.5.
* 128Kx6: six 123K-token needles at once, all FOUND (reads 23.2 s each, one after another; 143 s for all six);
  peak 30.7 / 31.7 GB.
So the pool is 786,432 tokens in all; configs: 768K x1, 256K x2, 256K x3 (new), 196,608 x4 (was 200,000 x4:
800,000 exceeds the pool), 128K x6.
* Decode after a 123K-token prompt: 132.1 tok/s (2.52 tok/round) vs 143 at short context.

## Pass 2 (2026-12-04 afternoon, branch qwen4-perf)

Profile of MTP decode (nsys, `bnk run --mtp`): verify windows are 2-4 rows; the F16 GEMVs at 3-4 rows ran at
~690 GB/s for 8192 x 2048 (48.5 us at 4 rows vs 35 us at 1 row) and ~600 GB/s for 2048/4096-column matrices.
Both kernels lose here: the fx kernel's FMA count grows with the rows; the tensor-core kernel (from 4 rows) is
latency bound (ncu: long-scoreboard stalls, 47% occupancy, DRAM 67%) and reads 2x the weight bytes in fp32
activations it converts per warp. On fp16 activations with 16 rows a warp it is flat over 1-8 rows
(tests/bench_gemv, BENCH_F16ACT=1, BENCH_COLD=1):

| matrix | today 3 / 4 rows | fp16 acts, RG 2 |
|---|---|---|
| attn_qkv / attn_q 8192x2048 | 43.6 / 48.3 us | 41.6 |
| attn_gate 4096x2048 | 27.0 / 29.2 | 23.4 |
| ssm_out / attn_output 2048x4096 | 27.9 / 27.4 | 21.1 |
| ffn_gate_shexp, attn_k 512x2048 | 7.1 / 7.8 | 6.0 |

Tried and dropped on the way (bench only): loads of 2-4 steps issued together (BNK_GEMV_MMA_U), coalesced fp16
pieces (the 4 quad pairs on a row's 64 contiguous bytes), two accumulator chains: each within +-2 us.

### E9 fp16 weights on mixact_'s fp16 copy from 3 rows (gemv_mq, BNK_F16ACT_MIN=3; RG 2 from K 2048) -- KEPT

Served ab_decode, ctl / new / ctl / new: 143.15 / **145.35** / 143.0 / **145.2** tok/s (+1.5%); prompts and
follow-ups unchanged. Greedy text moves (3-row windows round the activations to fp16 now, as 4+ rows already did);
4+ rows are bit-identical (same rounding, same k order). Off: BNK_F16ACT_MIN=0 BNK_GEMV_MMA_RG=1.

### E10 the same for the fp32-input sites (hc up, ssm_out, wo, sh_down through their quantize passes) -- REJECTED

145.2 / 144.15 / 145.2 / 144.35 tok/s: rounds ~2% faster but 2.27 -> 2.205 tokens a round on the changed greedy
text; does not beat the controls. Reverted.

### E11 DeltaNet recurrence: the next token's inputs prefetched into registers (BNK_GDN_PF, default on) -- KEPT

gdn_rec4_k at 16K (nsys): 543 -> 383 ms (-29%); prompt logits bit-identical (4K, 16K). pdump 4K 3,986 / 4,065 ->
4,135 / 4,150 tok/s, 16K 5,413 -> 5,548 / 5,474. 8 warps a block with the prefetch: 461 vs 434 ms, not faster.

### E12 prompt path: hc combine + norm + fp16 copy in one pass, hc_mix writes f16(mixed) -- KEPT

The prompt path ran hc_combine, hc_norm, f32_to_f16(xn), ..., hc_mix, f32_to_f16(mixed) as separate passes over
the N x 4 x 2048 residual (64K: 1.85 s of 18.7 GPU-s). Now the norm takes the pending combine (the attention /
DeltaNet output always; the MoE output too in the single-chunk loop, flushed before the PLE layer and at the stage
end) and writes xn's fp16 copy, and hc_mix writes mixed's (`__float2half`, as f32_to_f16). Logits bit-identical
(4K, 16K, 64K). pdump paired against 423e857, ctl / new x3: 2K 3,112 / 3,180 / 3,131 / 3,135 / 3,103 / 3,188;
4K 4,207 / 4,214 / 4,030 / 4,226 / 4,149 / 4,263; 16K 5,518 / 5,608 / 5,507 / 5,634 / 5,494 / 5,619; 64K 6,159 /
6,276 / 6,131 / 6,250 (+1.5-2.5%). BNK_PF_HC_FUSE_OFF=1: the norm's separate passes.

### E13 indexer scores: the pass's block count as the row stride, up to 1024 rows a launch (BNK_QSA_SCORE_ROWS) -- KEPT

qsa_score_tiled_k scored 64 rows a launch into a 64 x max_blocks scratch (max_blocks for the whole context): at
32K ~128 CTAs. A pass's rows need at most (pos0 + N) / r + 1 blocks, so the same scratch holds 64 x max_blocks /
that many rows. Same scores (logits identical, 4K / 16K / 64K, ctx 70000 and 262144). pdump ctx 262144, 64 rows /
new x2: 16K 5,577 / 5,738 / 5,619 / 5,712; 64K 6,275 / 6,351 / 6,259 / 6,338 (+1.3-2.5%); 4K flat (few sparse
rows). Larger contexts (768K) get more rows a launch.

### E14 DeltaNet recurrence with three barriers a token instead of five -- REJECTED (flat)

q / k double-buffered, separate kv / o partial arrays; bit-identical. Kernel 444 -> 422 ms at 16K (-5%), pdump
16K 5,721 / 5,718 / 5,713 / 5,720, 64K flat within noise: ~0.3% of a read. Removed. (Also fixed: BNK_GDN_REC1
fell through to the 4-warp kernel since E11.)

Chunked (WY) DeltaNet, worked out on paper: ~164 KFLOP a token-head against the sequential 65 K. In fp32 on the
V100's CUDA cores that is ~1.5 ms a 2K-token layer against ~1.6 ms now: no gain. It pays only on fp16 tensor
cores, which round the state to fp16 inside its products: a precision trade, not taken.

Served, branch (4fe4b7e) against master (78180b0), x2: prompts 2.5K 3,825 / 3,798 -> 3,953 / 3,905, 8K 4,575 /
4,590 -> 4,812 / 4,808, 33K 5,310 / 5,296 -> 5,564 / 5,581, 136K 5,297 / 5,283 -> 5,490 / 5,496 tok/s (+3-5%);
decode 142.9 / 143.0 -> 142.55 / 145.15 (E9's clean A/B: +1.5%).

## STATUS (2026-12-04, after pass 2)

| metric | baseline (bcb1b2d) | v0.6.14 | qwen4-perf | ceiling |
|---|---|---|---|---|
| decode greedy, MTP, ab_decode median of 16 | 139.8 tok/s | 143.1 | ~145 (+1.5%, E9) | ~380 (2.3 tok/round at 4.75 ms) |
| cold prompt 2.5K / 8K / 33K / 136K (served) | | 3,812 / 4,583 / 5,303 / 5,290 | 3,929 / 4,810 / 5,573 / 5,493 | ~12K practical |
| pdump 64K (one read, no server) | | 6,068 | 6,345 | |

Decode: a forward on one GPU is ~28 kernels a layer, 596 in all, with 233 us of gaps in 6.27 ms (nsys): the
hops between kernels are ~4%, so fusing small kernels saves their own ramp only (E10: no gain). The time is in
the F16 GEMVs (42%; at 3-4 rows now ~41.6 us for 8192 x 2048 against 35 us at 1 row, DRAM-latency bound),
the experts (20%) and ~1.7 ms of small kernels (route plan 12.6 us a layer, norms, mixes, QSA, DeltaNet steps).

Prompts at 64K (nsys, 18.7 GPU-s): expert GEMM moe_tc 28% (~25 TFLOPS), sparse attention 16% + indexer 7% +
top-k 1.4%, cuBLAS dense 21%, DeltaNet recurrence 9.5%, elementwise ~7%.

Remaining levers, by payoff / cost:
1. Sparse prompt attention as a block-sparse kernel (iterate key blocks, gather the query rows that chose each):
   each K/V tile is read once per 16 rows now (R = 4 measured slower: -2.5-4%). ~5-8% at 64K; days.
2. moe_tc at ~25 TFLOPS of ~60 practical: three variants measured slower on 2026-12-02 (prefill-v2); a fresh
   look at its tile shape for 256 experts of 512 rows. ~5-9%; days.
3. Chunked DeltaNet on fp16 tensor cores: ~5% at 64K, but rounds the state inside its products (precision trade;
   in fp32 it does not pay, see E14).
4. Decode: a fused per-layer expert path (gate/up/act/down) and route plan trimming: ~2-3%; a day.

## Gates, qwen4-perf (f6e6c12)

* 768K config: 392,875 tokens depth 0.5 FOUND (read 90.0 s; 92.9 before), 767,815 tokens depth 0.9 FOUND (235.4 s;
  240.6 before); peak 29.9 / 31.3 GB (unchanged).
* 128Kx6: six 123K needles at once, all FOUND (22.4 s reads; 23.2 before); peak 30.7 / 31.7 GB (unchanged).
* 384Kx2 (replaces 256Kx2, 2026-12-04): two 385K-token needles at once, both FOUND (88 s reads); peak 30.2 /
  31.5 GB.

## Possible later: full precision (BF16 -> F16), not started

Routed experts 35.8 -> 66.0 GB, head 0.54 -> 1.03 GB (attention / DeltaNet / shared experts / hyper-connections
are BF16 in UD-Q8_K_XL already; the n-gram table 22 -> 42 GB in RAM, or keep Q8_0). ~71 GB for the GPUs against
~58 usable: 13-15 GB of experts in RAM, context 128-256K. Estimated decode ~70-90 tok/s with MTP, prompts
~3-4K tok/s at length. First step if wanted: KL of Q8_K_XL against BF16 on the llama.cpp CPU reference. Needs
~71 GB free (47 GB on 2026-12-04).

### E-MTP1207 Qwen's updated MTP weights (2026-12-07, Qwen/Qwen4-35B-A3B commit e45bb95) -- KEPT (+9% greedy, +14% temp 1.0)

Qwen retrained the MTP layer only (shards 31-33; all 31 mtp.* tensors changed, same names/shapes; main weights
unchanged, so Unsloth's GGUF stays valid). Rebuilt with the same tools/build_mtp.py command (fresh --cache: the tool
reuses cached tensors by name). Config qwen4 (768K), old / new / old / new on :8091:
greedy ab_decode median 148.2 / 161.1 / 148.2 / 161.0 tok/s (2.27 -> 2.42 tok/round);
temp 1.0 draft_sweep 3/0.5 median 157.3 / 179.4 / - / 179.2 (2.52 -> 2.90 tok/round). Output is the target model's
either way (lossless speculation). Installed at the same path ~/.cache/bnk/mtp/mtp-qwen4-35b-a3b-q8_0.gguf; the old
file kept as mtp-qwen4-35b-a3b-1204-q8_0.gguf.
