# Third V100 for DeepSeek V4.1 Flash

2026-12-14 · original planning note (**implemented 2026-12-25 – 2026-12-31**: the 3×V100 96 GB / 256 GB RAM upgrade,
3-GPU pipelines across DeepSeek, Qwen4, Mistral 5 Nano, and Flash-Next Q8, native MXFP4 `DeepSeek-V4.1-Flash-1214`
via `tools/convert_deepseek41.py`, triple-PCIe hybrid EP3 / 3-stage elastic prefill, and 2-block DSpark are now
shipped; see `README.md`, `docs/DEEPSEEK.md`, and `configs/examples/README.md`).

## Summary

A third 32 GB V100 should lift DeepSeek V4.1 Flash decode by roughly 30–45% on its own (IQ2_XS), by keeping ~49% of
the routed experts in VRAM instead of ~30%. Three further ideas use the card for more than capacity and could add to
that. Every gain in this document is an estimate from recorded measurements; nothing here has been built or run on
three GPUs yet.

Recommended order:

1. Port the DeepSeek engine to three GPUs and take the residency gain (the baseline).
2. Use the third PCIe link for prompt reads (largest expected single jump for cold long prompts).
3. Draft with resident-only routing while verification stays exact (decode, on top of DSpark).
4. Compute idea 5's miss reduction offline from the counts file before deciding to build it.

With the upgrade to 96 GB VRAM and 256 GB RAM, the full FP4 release (~299 GB of weights) also fits, which gives us a
real quality reference for the first time.

## The 1214 release and the memory budget

Of the 510 GB release, ~299 GB has to sit in VRAM or RAM; the 203 GB of Engram tables are read 24 rows per token per
table and stay on disk, as they do today.

Sizes from the safetensors headers of all 48 shards of `deepseek-ai/DeepSeek-V4.1-Flash-1214`, summed by tensor:

| Part | Size | Share | Where it lives |
| --- | --- | --- | --- |
| Routed experts (FP4, 40 layers × 384) | 288.8 GB | 56.6% | VRAM / RAM |
| Engram tables (FP8, layers 1 and 14) | 202.8 GB | 39.7% | disk |
| MTP / DSpark drafter (3 layers, 128 experts each) | 7.9 GB | 1.5% | optional |
| Attention, norms, router, hyper-connection mixers | 5.5 GB | 1.1% | VRAM |
| Embedding + head (BF16) | 2.6 GB | 0.5% | VRAM / RAM |
| Shared experts | 1.4 GB | 0.3% | VRAM |
| Vision encoder + aligner | 1.0 GB | 0.2% | optional |
| Engram projection and gate | 0.3 GB | 0.1% | VRAM |
| **Total** | **510.3 GB** | | |

The routed experts already ship as FP4 (MXFP4: two 4-bit values per byte, an E8M0 scale per 32 values;
`"expert_dtype": "fp4"` in the config). The rest is FP8 with 32×32 block scales, and the embedding and head are BF16.
A lossless GGUF repack of the experts is therefore the full-precision model.

After the upgrade (3 × 32 GB V100, 256 GB RAM on a physical host), the native FP4 model fits:

| | VRAM (3 × 32 GiB) | RAM (256 GiB) |
| --- | --- | --- |
| Usable after CUDA context, 0.75 GiB reserve per GPU, OS | ~91 GiB | ~245 GiB |
| Backbone, drafter, vision, KV, staging buffers | ~27 GiB | ~1 GiB (embedding) |
| Engine overhead, RAM parking, Engram page cache | | ~30 GiB |
| Room left for routed experts | ~64 GiB | ~210 GiB |

The FP4 experts are 269 GiB: about 64 GiB in VRAM and 205 GiB in RAM, with ~10 GiB to spare.

## Baseline: more experts in VRAM

With the current IQ2_XS model, the third card raises the share of experts held in VRAM from ~30% to ~49%. That should
cut misses roughly in half and lift plain decode from 22.4 to ~28–32 tok/s.

| | Now (2 GPUs) | With a third V100 (estimate) |
| --- | --- | --- |
| Experts in VRAM (~10 MB each) | ~4,650 of 15,360 (~30%) | ~7,500 (~49%) |
| Steady-state misses | 20–30% | ~10–15% |
| CPU expert time per token | ~26 ms | ~11–14 ms |
| Plain decode | 22.4 tok/s | ~28–32 tok/s |
| DSpark decode (average) | ~37 tok/s | ~50–55 tok/s |
| Prompts, 8K–16K | 650–830 tok/s; ~1,200–1,400 with skip | maybe +25–50% |

- **Why misses fall that far:** routing is skewed and the adaptive exchange keeps the hottest experts resident, so the
  extra ~2,900 slots go to the next-hottest experts.
- **Why the gain is capped:** one token still passes through the cards in sequence, and a third stage adds a hop. The
  ~18 ms of GPU and host work per token stays about the same.
- **Why DSpark gains more:** drafted tokens are cheap to verify only when they land on resident experts, and more of
  them will.
- **The physical host alone** does not change IQ2 speed (the model already fits in RAM). It removes the LXC
  memory-limit stall at load and the lxcfs measurement quirks.

## Ideas beyond residency, ranked

Three ideas could add to the baseline: drafting from resident experts only, splitting misses with the third card, and
using its PCIe link for prompts. All payoffs are estimates; none of these has been built.

| # | Idea | Speeds up | Why the third GPU matters | Expected payoff | Main risk |
| --- | --- | --- | --- | --- | --- |
| 1 | Resident-only drafting, exact verification | Decode | At ~49% residency the restricted routing is close to the real one | +20–40% on top of DSpark | Acceptance rate lower than hoped |
| 2 | Split misses between CPU and GPU 2 | Decode | A card idle during decode can pull experts without slowing GPUs 0 and 1 | +10–15% | DMA reads compete with the CPU for RAM bandwidth |
| 3 | Three PCIe links for prompt reads | Prompts | A third link for streaming non-resident experts | +40–60% on cold long prompts | Groups must balance across three cards |
| 4 | Three-stage pipeline, three agents | Throughput | Each stage serves a different sequence | Up to ~2.5× one agent | No single-agent gain |
| 5 | Experts placed by global hotness | Decode | Any GPU holds any layer's expert; hidden state hops over P2P | Fewer misses at the same VRAM | ~1 ms per token of hops; latency already sank dense TP |

### 1. Resident-only drafting

Draft with the full model, but let the router pick only experts already in VRAM, so drafting never touches the CPU.
The verify pass keeps exact routing, so output is unchanged token for token. Xolotl's residency-biased routing changes
the output; used only for drafting, it cannot. Verified rows cost 0.13–0.19 of a plain round today when they hit
resident experts.

### 2. Miss sharing with GPU 2

The earlier decode pull lane failed because copies into GPUs 0 and 1 slowed the kernels running there (17.6 vs 19–20
tok/s). GPU 2 would pull part of each token's misses over its own link and compute them; the hidden state it needs is
10 KB a layer. PCIe gen3 (~12 GB/s) alone is slower than the CPU for misses, so this works only as a share, like the
CPU share that sped up Q8_0 prompt reads. Expected CPU expert time: ~12 ms to ~8 ms per token.

### 3. Three PCIe links for prompts

Prompt reads are bound by PCIe: non-resident experts cross once per layer per group. GPU 2 can stage and compute a
share of each layer's non-resident experts (peer share), or take a pipeline stage of its own. This is the largest
expected single gain for cold long prompts.

### 4. Three agents through three stages

With one sequence, a layer-split pipeline keeps one GPU busy at a time. With three slots in flight, each GPU works on a
different sequence. Two agents already gave +46% on two GPUs; DeepSeek already runs two slots, so this extends what
exists.

### 5. Global expert placement

Today each GPU caches experts only for its own layers. Expert parallelism would let a layer with skewed routing borrow
slots from a layer with flat routing. The miss reduction can be computed offline from the existing counts file before
anything is built.

### Smaller ideas

- **Dedicated prompt helper:** the split-14 helper costs 178 resident experts and 2–5% decode; on GPU 2 it would cost
  decode nothing, but it competes with residency.
- **Sidecar model:** a 4-bit Qwen4-35B (~20 GB) on GPU 2 as a fast second endpoint for subagents. Useful, but it gives
  the card away.
- **Parked states in VRAM:** faster restores, but restores already take 2–5 s and are rarely the bottleneck.

## Quantization options from the FP4 release

A homemade 3-bit build is a mild loss; a homemade 2-bit build is likely worse than the GSQ-RCO IQ2_XS we run now. Only
the experts are cut: they already sit at ~4.25 bits a weight, and the ~10 GB backbone stays at Q8_0 or its source
format. The quality figures below are expectations from other large MoE models, not measurements on this one.

| Expert format | Total size (excl. Engram) | Expected quality vs the FP4 release |
| --- | --- | --- |
| MXFP4, lossless repack | ~299 GB | Identical |
| IQ3_S (3.44 bpw) | ~244 GB | NLL roughly +1–3%; benchmarks mostly within noise |
| IQ3_XXS (3.06 bpw) | ~218 GB | Roughly +2–5% |
| IQ2_M (2.7 bpw) | ~193 GB | Noticeable slips in code, tool calls, long reasoning |
| IQ2_XS (2.31 bpw) | ~167 GB | Clearly worse; a homemade one likely below today's GSQ-RCO build |

- **Double-quantization error:** the FP4 values sit on a 16-level grid that the IQ3/IQ2 grids don't line up with, so
  each weight picks up rounding error on top of DeepSeek's own.
- **Why 2-bit should come from a community build:** GSQ is a calibrated, GPTQ-style method that adjusts remaining
  weights to absorb each rounding error. llama.cpp's imatrix quantizer only weights the error, which matters little at
  3-bit and a lot at 2-bit.
- **Importance matrix:** IQ2/IQ3 need one, which means running the ~300 GB FP4 model over calibration text: here after
  the upgrade, or on the archive server if it has the RAM. A 1017 imatrix is a weaker fallback.
- **Tooling:** `tools/requant_experts.cpp` requantizes expert tensors in our layout. A converter from DeepSeek's
  safetensors (packed FP4 + E8M0 scales) to our `deepseek41` GGUF layout is missing.
- **Measurement:** after the upgrade the MXFP4 model fits, so `bnk_score` can score each quant against the real
  reference.

Recommendation: build IQ3_S (or IQ3_XXS) from the 1214 release on three GPUs. It should run at roughly today's speed
with clearly better quality than IQ2_XS; keep MXFP4 as the reference.

## Prerequisites and next steps

The DeepSeek engine assumes two GPUs, so the three-GPU port comes before any of the ideas above.

- [ ] Install the third V100 in a slot that runs at full x16
- [ ] Set `iommu=pt` again on the physical host and confirm P2P works across the EPYC root complexes
- [ ] Port the DeepSeek engine to three GPUs: layer split, expert exchange, prompt helper, VRAM budget
- [ ] Measure the residency baseline on three GPUs (decode, DSpark, 8K and 16K prompts)
- [ ] Compute idea 5's miss reduction offline from the counts file
- [ ] Free disk for the 1214 conversion: the root volume has 109 GB free; source plus output needs ~810 GB unless
      converted shard by shard
- [ ] Write the safetensors to `deepseek41` GGUF converter (MXFP4 experts)
- [ ] Build IQ3_S from the 1214 release and score it against MXFP4 with `bnk_score`
