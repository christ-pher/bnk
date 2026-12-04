# Qwen4-35B-A3B UD-Q8_K_XL on 2 x V100 (bnk, branch qwen4): ceilings

Hardware (docs/CEILINGS.md, measured): HBM2 1,062 GB/s read a card; peer copy 13.2 GB/s, 7.2 us a small copy;
SM 1,380 MHz flat at 150 W under memory-bound load; 72 SMs a card (PG500-216).

## Decode (one conversation, short context)

Bytes a token as loaded (BF16 dense -> F16 at load, hyper-connection down/inject -> Q8_0 at load, experts Q8_0):

| part | GB |
|---|---|
| DeltaNet 30 x (qkv 8192x2048 + gate 4096x2048 + ssm_out 2048x4096), F16 | 2.01 |
| attention 10 x (q 8192x2048, k/v 512x2048, o 2048x4096, indexer), F16 | 0.57 |
| each of 40 layers: shared expert, hc up (F16) + down/inject (Q8_0), router (F32) | 0.85 |
| routed experts 8 of 256 x 40, Q8_0 | 1.07 |
| output head 248,320 x 2048 Q8_0 | 0.54 |
| **total** | **~5.0** |

Layer pipeline over the two cards: one conversation has one card working at a time, so the ceiling is
5.0 GB / 1,062 GB/s = 4.75 ms a token = **~210 tok/s** without drafts. Measured 95.8 (10.4 ms): 46%.

Where the 10.6 ms of GPU time a token goes (nsys, plain decode, both stages, `bnk run --gpus all`):
F16 GEMVs 4.3 ms (~670 GB/s, 63% of HBM), routed experts 1.4 ms (~740 GB/s), Q8_0 GEMVs 0.9 ms, head 0.54 ms
(~1,000 GB/s), ~2.8 ms of small kernels (router plan 0.47 ms, rmsnorm 0.33, hc mix 0.25, DeltaNet recurrence
0.22, MoE reduce 0.2, QSA 0.35, ...). Wall time = GPU time: the gaps between kernels are not the problem.

Drafting (MTP, draft 3): 2.34 tokens a round at 16.3 ms a round (1.57 x a plain step).
Ceiling with drafts at that acceptance: 2.34 / (4.75 ms x ~1.3 for a 4-row verify + draft) ~ 380 tok/s.

## Prompts

Active compute ~2 x 3 B = ~6 GFLOP a token plus attention (10 layers, sparse at 2,048 tokens beyond the budget).
V100 FP16 tensor cores at the 150 W cap: ~75 TFLOPS a card measured on dense GEMMs (CEILINGS.md, 27B),
pipelined over two cards: ~150 TFLOPS -> ~25K tok/s at 100%, ~12K at a practical 50%.
Measured cold: 2.6K tok/s (1.3K tokens) -> 5.0K (33K-136K): ~40% of the practical ceiling at length.
