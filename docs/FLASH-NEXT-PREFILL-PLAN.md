# Flash-Next prefill on two V100s

The goal is lower time to first token for Qwen3.8-Flash-Next on two 32 GiB V100s. Test Unsloth Q8_0 and ISTA GSQ-RCO IQ3_S separately. Q8 has a large host expert tier. IQ3_S can fit its routed experts in VRAM at short context, so its bottlenecks may change as KV grows.

## Starting evidence

- In a matched Q8 follow-up with 524 fresh tokens, BNK transferred 28.7 GB of expert weights over PCIe in 2.20 seconds. Scheduling CPU inputs before staging reduced the turn from 3.27 to 2.74 seconds with identical transfer volume.
- Forcing whole-layer prefetch on that same suffix transferred about 82 GB and took 6.76 seconds.
- The matched Q8 4K cold read took about 10.8 seconds. The existing short trace cannot establish where the cold run spends its time.

## Baseline and acceptance

1. Save the binary and each model's routing counts and resident ranking. Give every variant its own copy. Record layer split, context, KV precision, MTP, chunk layout, GPU cache occupancy, and n-gram residency.
2. Use fixed 4K and 16K prompts with zero prefix reuse, a 524-token continuation at both depths, and a longer depth to check context scaling. Record fresh tokens, prefill time, time to first token, decode throughput, and MTP acceptance. Use at least three unprofiled repetitions per candidate and separate CUDA traces from throughput runs.
3. In CUDA traces, measure expert-copy bytes and exposed copy time per GPU, GPU kernel time, routing synchronization, and the drafter tail. For cold runs count staged, used, and repeated expert transfers per layer and chunk. Segment any measurements that include parking or competing work.
4. Validate unchanged math with a deterministic token and logits comparison, including a reused prefix and MTP enabled. If operation order changes, report the numerical differences and check greedy output and draft decisions. Keep a change only after the paired results show a repeatable gain and quantify any cold, follow-up, decode, or memory regressions.

Run the paired inputs through `bnk pbench` with `BNK_PB_FILES`. Use `BNK_PB_TOKENS=1` and `BNK_DUMP_LOGITS` for the correctness comparison. For diagnostic runs, `BNK_PREFILL_EXPERT_TRACE=1` reports staged expert IDs per layer and chunk. Each row uses `+` for a staged expert that ran, `-` for one copied without a routed pair, and `.` for an expert that was never staged in that chunk. Sum the flagged IDs for copy volume and count recurring IDs at the same layer across chunks for transfer reuse opportunities. Capture CUDA activity with `BNK_PB_PROF=cold` for cold reads and `BNK_PB_PROF=follow` for continuations.

## Implementation order

1. **Q8 expert traffic.** Measure repeated and unused transfers before changing the staging policy. Test selective layer-ahead staging with an exact fallback for misses. Compare bytes saved against newly exposed waits. Evaluate reuse across neighboring chunks only where traces show repeated transfers justify the VRAM cost.
2. **IQ3_S resident routing.** Measure the per-layer host routing barrier on the fully resident path. Prototype GPU-side grouping for resident experts while preserving the host path for offloaded experts. Include a long-context case where the KV cache can displace experts.
3. **MTP cache feed.** Measure the drafter tail at 4K, 16K, and long context. Test removing the unused query projection from cache-only updates first. Batch cache updates beyond eight rows only if the sync and launch measurements justify it.
4. **GPU math.** If the remaining trace identifies expert GEMM, DeltaNet, or QSA as a leading cost, benchmark that operation at actual prefill shapes before changing kernels. Rerun both model sweeps after any retained change.

## First candidate

`BNK_PREFILL_SELECTIVE=1` uses the previous chunk's routed expert IDs to choose which nonresident weights to stage early. The first chunk still stages the full set. After routing, any newly needed experts are appended to the current stage buffer before their kernels run. The experiment keeps the existing resident, staged, and CPU dispatch policy and leaves the default unchanged while the paired measurements are pending.

## Paired baseline

The controlled Q8 baseline uses two slots, FP16 KV, a 262,144-token context limit, and the existing MTP weights with the full draft vocabulary. It uses a fixed token corpus and copied routing state. Each depth has three runs.

| Q8 prompt depth | Median cold prefill | Median 524-token follow-up | Median decode | Draft acceptance |
|---|---:|---:|---:|---:|
| 4,096 | 10.752 s | 2.148 s | 65.5 tok/s | 73.4% |
| 16,385 | 23.807 s | 2.273 s | 56.7 tok/s | 64.0% |

The paired runs use the same corpus, starting cache rankings, and drafter settings. Measure time to first token from the start of prefill through the first greedy token.

The independent `BNK_MTP_KV_ONLY=1` candidate bypasses the draft query and residual inject projections while feeding the prompt into the drafter's KV cache. It runs the same K/V normalization, position encoding, and indexing. Benchmark it separately from selective staging so the measurements can attribute each effect.

| IQ3_S prompt depth | Median cold prefill | Median 524-token follow-up | Median decode | Draft acceptance |
|---|---:|---:|---:|---:|
| 4,096 | 2.028 s | 0.518 s | 153.6 tok/s | 76.5% |
| 16,385 | 6.408 s | 0.530 s | 113.1 tok/s | 62.3% |

The IQ3_S baseline reported all routed experts resident. `BNK_PREFILL_GPU_ROUTE=1` is an independent candidate that builds the pair permutation and tensor-core tile list on the GPU for fully mapped, single-format layers. It falls back to the existing planner when a layer has any offloaded experts or cold bands. Pair placement within an expert can differ, so validation checks the resulting logits, greedy IDs, and draft acceptance. The Q8 reference itself shows up to 0.565 absolute logit drift among repeated follow-ups, with identical greedy output, so compare against the measured reference envelope.

## Q8 cold traffic

The 16,385-token trace staged 424.61 GB across the two V100s. Of that, 339.69 GB was copied for a layer that had already staged the same expert earlier in the read, and 30.08 GB was staged without any routed pair. These two measurements can overlap. Applying the previous-chunk predictor to the recorded routes would reduce traffic to 411.86 GB and put 13.16 GB of copies on the prediction-miss path. This is a trace replay estimate, and the measured runtime determines whether the trade is worthwhile.

Test a 4,096-token normal chunk and 8,192-token maximum separately from selective staging. Larger chunks can reduce repeated copies at the cost of larger temporary buffers and less pipeline overlap. Keep the 2,048-token layout between reads, and compare cold throughput, follow-up latency, logits, and decode before retaining the larger layout. If this improves Q8, evaluate whether its memory cost leaves room for grouping multiple chunks at a layer, which could share staged weights without requiring one large attention batch.

The 65,536-token Q8 trace confirms the same pattern at longer depth. Prefill took 72.06 s and staged 1,385.65 GB across 48 layers. Repeated layer/expert copies accounted for 1,299.05 GB, and 72.57 GB was unused. The previous-chunk predictor would stage 1,349.75 GB with 30.47 GB of prediction misses, so its potential byte saving is much smaller than the repeated-copy volume.

Nsight's 16K capture attributes 16.35 s and 16.62 s of expert-sized H2D activity to GPU 0 and GPU 1 respectively. On each GPU, about 14 s of that copy activity ran without concurrent CUDA kernels. The GPUs overlap with one another, so the per-device times cannot be added to estimate wall time. The trace includes expert-sized copies outside the staging diagnostics, which accounts for the small difference between their byte totals. Pairing adjacent chunks in a trace replay gives a 254.76 GB weight union at 16K and a 692.82 GB union at 64K, compared with 424.61 GB and 1,385.65 GB observed. Those are estimates at the original resident sets. The actual larger-chunk run also changes workspace pressure and pipeline occupancy.

In the 64K CUDA capture, expert-sized transfers ran for 52.8 s on GPU 0 and 53.8 s on GPU 1. Of those intervals, 42.8 s and 44.2 s respectively showed no concurrent CUDA kernel on the same GPU. The larger-chunk experiment includes a 64K read and follow-up after its three matched 4K and 16K repetitions. The 64K CUDA trace is the depth-scaling reference, with profiler overhead kept in mind for timing comparisons.

The IQ3_S 16K trace took 6.49 s with no expert-weight staging across the 48 layers. Its 524-token continuation at 16K likewise copied no expert weights and took 0.534 s. Run the resident planner and MTP experiments on this fully mapped workload while the model files are warm, then switch to Q8 for chunk size, selective staging, and MTP. This avoids unrelated model reloads between paired configurations.

IQ3_S starts with all experts resident, but the 64K run staged 11.17 GB as KV and prompt workspace displaced some experts. The 64K cold computation took 22.70 s. Both IQ3_S candidates include a 64K read and follow-up so the resident planner runs alongside the existing offload path in the same request.

Nsight identifies the expert tensor-core kernels as IQ3_S's largest named GPU kernel family. Their durations sum to 3.53 s at 16K and 13.78 s at 64K across both GPUs. QSA sums to 1.64 s and 7.31 s, and DeltaNet to 0.83 s and 3.41 s. These are per-kernel sums and overlap across GPUs. CUDA recorded about 2,057 drafter graph launches at 16K and 8,208 at 64K.

The focused IQ3_S CUDA test passed. GPU-planned routing produced bit-identical expert output for all 137 unevenly routed pairs against host planning on a real mixed IQ2_S/IQ4_NL layer. The full resident-routing sweep ran on both cards.

### Resident routing result

The IQ3_S GPU planner produced identical prompt logits (all 13 rows), greedy tokens, and draft decisions in the matched 4K and 16K repetitions. It did not produce a repeatable speedup. At 4K, median cold prefill was 2.026 s versus 2.028 s baseline, follow-up was 0.519 s versus 0.518 s, and decode was 153.2 versus 153.6 tok/s. At 16K the corresponding numbers were 6.412 versus 6.408 s, 0.531 versus 0.530 s, and 112.9 versus 113.1 tok/s. At 64K it completed correctly in 22.45 s and processed the new suffix in 0.556 s. The single-run 64K reference was traced and is not comparable enough to infer a speedup. Do not enable this path by default. Relatively little time is recovered by removing the host barrier in these runs, so the next IQ3_S investigation focuses on GPU math.

### MTP cache-only result on IQ3_S

All 13 matched prompt-logit rows, all generated tokens, and all draft decisions were bit-identical. The cache-only candidate reduced 4K median cold prefill from 2.028 to 2.020 s and the follow-up from 0.518 to 0.513 s. At 16K, cold improved from 6.408 to 6.374 s and the follow-up from 0.530 to 0.523 s. Decode medians were unchanged at the displayed precision. At 64K, the continuation succeeded and matched the resident-routing run's generated IDs and draft decisions. This is a small exact reduction in work. The Q8 comparison below tests the same removal.

The Q8 layer test also passed the per-pair GPU planner comparison with bit-identical results on all 137 unevenly routed pairs. The paired inference runs showed no speedup on the resident model, so the router prototype is archived with the benchmark artifacts and excluded from the final source. The other isolated experiments used the frozen candidate build with GPU routing disabled.

### Larger Q8 chunks, initial paired measurements

| Depth | Cold baseline | Cold 2K/4K/8K | Follow-up baseline | Follow-up 2K/4K/8K | Decode baseline | Decode 2K/4K/8K |
|---|---:|---:|---:|---:|---:|---:|
| 4,096 | 10.752 s | 8.746 s | 2.148 s | 2.100 s | 65.5 tok/s | 71.1 tok/s |
| 16,385 | 23.807 s | 19.523 s | 2.273 s | 2.444 s | 56.7 tok/s | 51.2 tok/s |

The larger layout cuts median cold latency by 18.7% and 18.0% respectively. At 16K it also raises median follow-up latency by 7.5% and reduces median decode throughput by 9.7%. Greedy generated tokens and first-token argmax agree for all matched cases. Changing chunk boundaries alters the prefill math order, however, and the maximum observed absolute logit deviation is 0.7863. Two of the six follow-ups also have different draft-acceptance statistics. This candidate fails the strict default-change parity gate. Keep the existing defaults and use the larger layout only as an explicit override.

The larger-chunk Q8 run finished its 65,536-token case in 45.44 s (1,442 tok/s), compared with 72.08 s (909 tok/s) in the traced reference. The single long-context comparison includes different profiler settings, so use the three matched 4K and 16K repetitions for the supported gain. The 64K follow-up took 2.53 s and decode ran at 42.3 tok/s. For all matched cases, the maximum KL divergence between the first-token distributions was 1.86e-6, despite the larger raw logit deviation. The strict test still flagged logit and draft-decision drift.

To reproduce this workload-specific tradeoff without changing the normal Q8 preset, pass the engine arguments explicitly.

```bash
./run.sh flash-q8 --gpus 0,1 -- --prefill-chunk 4096 --prefill-chunk-max 8192
```

The opt-in chunk configuration is useful for long cold prompts. Keep the normal chunk sizes for throughput-sensitive follow-ups and decode.

### Selective staging result on Q8

| Depth | Cold baseline | Cold selective | Follow-up baseline | Follow-up selective | Decode baseline | Decode selective |
|---|---:|---:|---:|---:|---:|---:|
| 4,096 | 10.752 s | 10.419 s | 2.148 s | 2.143 s | 65.5 tok/s | 69.0 tok/s |
| 16,385 | 23.807 s | 22.940 s | 2.273 s | 2.268 s | 56.7 tok/s | 53.7 tok/s |

All 13 initial logit vectors, all generated IDs, and all draft-acceptance measurements matched exactly. Cold latency fell 3.1% and 3.6%. The paired short decode medians moved in opposite directions, including a 5.3% decrease at 16K, so the combined rerun should check that tradeoff. The production option is `--prefill-selective 1`. The captured standalone timings used the original prototype flag and the same staging logic.

The standalone Q8 MTP check also matched all 13 logits, all generated IDs, and all draft decisions exactly. Median cold times were 10.706 s at 4K and 23.592 s at 16K, with follow-up times of 2.129 s and 2.251 s. Recorded decode medians were 63.7 and 56.2 tok/s, versus 65.5 and 56.7 for baseline. Removing the unused cache-feed operations is now the candidate default. The independent validation uses that rebuilt binary and passes `--prefill-selective 1` only for Q8.

### Focused CUDA checks

The cache-only attention preparation produced bit-identical K and V cache bytes for FP16 and 8-bit KV at a nonzero token position, including prior cache cells. This exercises the same attention kernel's full-query and zero-query paths directly.

On the actual IQ3_S layer-3 dimensions (2,560 input rows, 640 hidden rows, top-10 over 512 experts), the standalone tensor-core benchmark measured 5.78 ms at 512 tokens, 9.49 ms at 2,048, and 17.91 ms at 4,096. That is 8.7, 21.2, and 22.5 TFLOPS. The low occupancy at the short shape makes the expert kernel a stronger future target than replacing host routing. No expert kernel changes are required for the retained MTP or staging optimizations.

## Combined verification

The rebuilt worktree binary runs the cache-only MTP optimization unconditionally. The Q8 experiment adds `--prefill-selective 1`, with normal chunk sizes. IQ3_S keeps the existing staging policy. The final 4K and 16K sweeps have three repetitions each. The 64K Q8 reference runs without Nsight.

| Model and depth | Cold baseline | Cold combined | Follow-up baseline | Follow-up combined | Decode baseline | Decode combined |
|---|---:|---:|---:|---:|---:|---:|
| Q8 4,096 | 10.752 s | 10.368 s | 2.148 s | 2.134 s | 65.5 tok/s | 65.0 tok/s |
| Q8 16,385 | 23.807 s | 22.773 s | 2.273 s | 2.261 s | 56.7 tok/s | 54.9 tok/s |

The combined Q8 run reduced cold latency by 3.6% and 4.3%. All 13 paired prompt-logit vectors and six sets of generated tokens and draft statistics were identical. The 16K decode median was 3.2% lower in this run, compared with 5.3% lower in the selective-only run. Keep selective staging explicit for workloads that favor cold prefill. The normal Q8 preset continues to use the existing staging policy.

With the normal chunk sizes, the combined Q8 64K case took 66.19 s (990.1 tok/s), its 524-token continuation took 2.492 s, and decode ran at 45.7 tok/s. An unprofiled baseline with the original binary is required for the final comparison. To opt into selective prefetch without enabling the larger-chunk override, run the worktree build with:

```bash
./run.sh flash-q8 --gpus 0,1 -- --prefill-selective 1
```

The unprofiled initial-cache 64K reference completed in 70.88 s at 924.7 tok/s. The combined run completed in 66.19 s, 6.6% faster in this preliminary comparison. Cold logits were bit-identical. The continuation produced the same first-token argmax with KL divergence 6.56e-10, but the generated sequence and draft decisions differed. The initial-cache reference went directly to 64K, while the combined process first ran six shorter cases and adapted its cache. A new reference repeats the same sequence before 64K to test the optimization without that confound. The standalone comparison does not establish a long-context decode gain or regression.

The worktree and initial-cache 64K reference both peaked at 31,726 and 31,728 MiB on GPUs 0 and 1 respectively, at three-second sampling resolution. Peak process RSS was 180.18 GiB for the combined run and 180.20 GiB for the reference.

The final IQ3_S build reduced median cold prefill to 2.010 s at 4K and 6.381 s at 16K, from 2.028 and 6.408 s. Median follow-up latency fell to 0.513 s and 0.524 s, from 0.518 and 0.530 s. Median decode was 153.3 and 112.9 tok/s, versus 153.6 and 113.1. The 64K run took 22.39 s cold, 0.549 s for the follow-up, and decoded at 115.4 tok/s. All matched logits, generated tokens, and draft decisions were bit-identical at 4K and 16K. At 64K, the final build matched both logit vectors, generated IDs, and draft decisions from the independent MTP experiment.

### Matched 64K result and disposition

With the same six preceding cases and starting cache rankings, the Q8 reference took 69.64 s cold versus 66.19 s for selective staging plus the new MTP cache feed. That is a 5.0% latency reduction (941 to 990 tok/s) in one unprofiled pair. The 524-token follow-up took 2.504 versus 2.492 s, and decode was 43.2 versus 45.7 tok/s. Both 64K logit vectors, the generated sequence, and draft statistics were bit-identical. This matched comparison resolves the output discrepancy from the standalone reference. The 16K decode regression remains a reason to keep selective staging opt-in.

The IQ3_S 64K final run matched both logit vectors from the resident-routing experiment, which used the original MTP cache feed, as well as the independent cache-only experiment. The IQ3_S final process peaked at 31,726 and 31,100 MiB on the GPUs and 81.87 GiB RSS. These are sampled peaks from that run.

Retain the cache-only MTP change for both quants. Retain selective staging as an explicit Q8 option and the larger chunks as a separate documented override. The resident planner had no repeatable gain and was removed from the worktree. The full tests are specific to these two V100s, the fixed corpus, and the tested model builds. Raw timing logs, Nsight captures, logits, binary hashes, and the benchmark inputs are under `/tmp/bnk-prefill-goal.5ftysF` on the benchmark VM.

## Layer-major groups (2026-12-01, branch prefill-v2)

The repeated copies above have one cause: a long read went chunk by chunk through all 48 layers, and with whole-layer
staging every chunk copied each layer's non-resident experts again. `Engine::prefill_group_here` (prefill.cpp) takes
a group of chunks (up to `BNK_PF_GROUP_TOKENS`, default 16,384 tokens) through each of a stage's layers in turn: the
layer's non-resident experts are staged once (one layer ahead, as before) and every chunk of the group runs against
them. Per chunk it keeps its own residual rows (`pf_group_`, an elastic arena on the VRAM budget, given back after
the read), its own parameters (`d_gpar_[c]`) and first position (`pf_pos0_`, for the n-gram rows and the attention);
the KV cache, the recurrent states and the n-gram history advance chunk by chunk within a layer, exactly as before.
Stages hand a group on whole (pinned rows `pf_gxfer_*`, allocated at first use), so the two GPUs overlap group by
group instead of chunk by chunk. Groups run only when at least half of a stage's experts are outside VRAM
(`BNK_PF_GROUP_MIN_OUTSIDE=0.5`): IQ3_S keeps nearly all of them and loses the overlap for nothing.

| `bnk pbench`, cold reads | chunk by chunk | groups |
|---|---:|---:|
| Q8, two V100s, 4K | 392 tok/s | **495** |
| Q8, 16K | 815 | **1,001-1,013** |
| Q8, 64K | 951-958 | **1,606** (32K groups: 1,595; 8K: 1,355) |
| IQ3_S, one V100 (58% outside), 16K | 1,173 | **1,455** |
| IQ3_S, two V100s, 64K (3% outside: no groups) | 2,948 | 2,942 |

Served (Q8, a 38K-token prompt read while a short request arrives 3 s later): the read 844 -> 1,212 tok/s, the short
request done in 31 s instead of 44.5 (other conversations decode between groups, not chunks, but the read ends
sooner). Exact: the cold read's first logits are bit-identical with and without groups (Q8 16K and 64K, IQ3_S 64K on
two GPUs, 16K on one). A follow-up read after the cold one drifted (KL 0.005, same top token): the group rows borrow
VRAM from the expert cache, so the follow-up meets a slightly different resident set (CPU and GPU experts round
differently). Images in a read keep the chunk path.
