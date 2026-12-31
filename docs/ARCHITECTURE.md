# How the Flash-Next engine works

The design of bnk's first engine (`src/engine`, Qwen3.8-Flash-Next & Qwen4-35B-A3B: `qwen4exp`), moved from the
README (2026-12-01). The other engines: `docs/DENSE.md` (Qwen3.8-27B), `docs/DEEPSEEK.md` (DeepSeek-V4.1-Flash),
`docs/INKLING-PLAN.md` (Inkling 2 Mini), `docs/NEMOCHONK.md` (Mistral 5 Nano), `docs/MUSE.md` (Muse-Glimmer-1.5-30B),
`docs/DUAL-GPU.md` (multi-GPU 2–3 V100 pipelines), `docs/VISION.md` (images).

```
                 ┌──────────────────── 1–3 × V100 32 GB ───────────────────┐
  tokens ──────► │ dense weights (attention, DeltaNet, hyper-connections)  │
                 │ VRAM expert cache: hottest experts, adaptive  ◄─┐ elastic budget
                 │ KV + indexer keys per conversation slot        ◄┤ (CUDA VMM)
                 │ prompt buffers: borrowed for long prompts      ◄┘
                 └──────┬───────────────────────────────▲──────────────────┘
               misses   │ mapped-memory mailbox          │ PCIe streaming (prompts)
                        ▼                                │
                 ┌───────── host: 192–256 GB RAM, 24 threads ─────────────┐
                 │ every expert, page-locked · AVX2 expert kernels         │
                 │ parked conversations (pinned)                           │
                 └─────────────────────────────────────────────────────────┘
```

**Decoding.** Each step runs the whole layer stack as one captured CUDA graph. The router's choices are
deduplicated on the GPU; experts resident in VRAM run there, and the misses for the layer are posted to a
host-mapped mailbox that a pool of 24 CPU threads answers while the GPU carries on. The CPU kernels are bnk's own
AVX2 code (bit-identical to ggml's dot products) that decode each weight row once for all the tokens of a
speculative window. The expert cache starts from the routing counts learned in earlier sessions and keeps
adapting: it swaps the hottest non-resident experts in, asynchronously, on a copy stream. Sampling (temperature,
top-k, top-p, min-p) picks each row's top-k candidates on the GPU, so only k values per row cross PCIe.

**Weights on the GPU.** Quantized matrices (Q4_K-Q8_0, IQ2_XXS-IQ4_XS, Q2_0, BF16) are repacked at load into an
"R layout": a lossless struct-of-arrays rearrangement of each row's blocks so every warp issues coalesced 16-byte
loads. GEMVs use dp4a, with activation sums that fold in the zero offsets; small batches use split-K.

**Speculative decoding.** The model's multi-token-prediction layer drafts up to four tokens per step, stopping
early when its confidence drops below a cutoff. The main model then verifies the whole window in one pass, and
the DeltaNet recurrent state is replayed for the accepted prefix, on a second stream while the drafter prepares
the next window. With several conversations decoding together, every conversation's drafter pass runs in one
forward (each on its own drafter KV, the projections, MoE and head shared). Sampled requests use exact rejection sampling, so the output distribution is the model's own.
The drafter scores only a ~145K-token subset of the vocabulary (Latin scripts, code, symbols, emoji) and, like the
main model, attends sparsely through its own indexer.

**Several conversations at once.** The engine holds `--slots` conversations on the GPU (3 in the server by
default), each with its own KV cache, indexer keys, DeltaNet state, snapshots and drafter KV. One forward runs
every active conversation's verify window together: the row-wise work (norms, projections, the MoE, the head) once
over all rows, attention, DeltaNet and PLE per conversation on its own state. The rows of a step (8 at most) go
first to each conversation's pending token, then to drafts in turn. Mixed conversations share one expert cache and
miss more, so with several slots the cache adapts every step. Each batch layout is its own CUDA graph (~18 MiB),
kept in a small LRU charged to the VRAM budget.

**Long context.** The full-attention layers use the model's QSA sparse attention: a learned indexer scores
compressed 4-token blocks and each query attends to its top 2,048 tokens. bnk computes the block scores as a tiled
fp32 product over 64 queries at a time; the attention then runs on tensor cores in one launch over the whole
chunk, one block per (row, KV head) serving the twelve query heads that share it, with the next tile's gathered
keys and values loaded while the current one computes. Every query sees a fixed number of keys, so prompt
processing does not slow down as the context fills; streaming experts over PCIe dominates it, with attention
about 10% of the GPU time of an 80K-token read (`tests/bench_qsa_attn.cu` times the kernels on real selections).

**Elastic VRAM.** The KV caches, the indexer keys, the drafter's KV and the prompt-processing buffers each reserve
address space for their maximum and map physical memory in 2 MiB pages only as needed. All of them draw on one
budget whose remainder is the expert cache. When a conversation grows or a long prompt arrives, the cache gives up
its coldest slots (moving hot experts out of the freed pages first); afterwards it grows back. A 256K context
therefore costs nothing until it is used. `BNK_KV8=1` stores the K/V cells in 8 bits (a fp16 scale per 32 values,
as q8_0) instead of fp16: 9 instead of 14 KiB per token per GPU, so 256K tokens take 2.2 rather than 3.6 GiB of
each card's expert cache, and a parked conversation 25-40% less RAM. Its effect on the output is within what
reordering the kernels' sums does (`bnk nll` with `BNK_NLL_REF`: KL 0.015 from fp16 at 64K tokens, against
0.011-0.012 for the older attention and expert kernels).

**Prompt processing.** Prompts are processed in chunks (2K tokens, or 8K for long prompts) with tensor-core
GEMMs: resident experts run as grouped GEMMs, non-resident ones stream over PCIe one layer ahead into
double-buffered staging, and the CPU takes the experts that are cheaper to compute there.

**Conversations.** Chat clients re-send the whole conversation each turn and usually re-render earlier turns
(Qwen's template drops a previous answer's reasoning), so a new prompt shares only part of what the engine has
already processed. The KV cache is stored per position and stays valid, but the DeltaNet layers carry running
state, so bnk snapshots that state where each prompt's last turn begins; the next request rewinds to the latest
snapshot inside the shared prefix and processes only what is new. When more conversations take turns than there
are slots, the engine **parks** a conversation's whole state (history, KV, indexer keys, recurrent state,
snapshots, the drafter's KV: 28 KiB per token) in pinned host RAM and brings it back in ~0.15 s for its next turn,
instead of reading its prompt again (`--park-gib`, 24 GiB by default, least recently used dropped first). A
request that has generated for `--slice` seconds (10) while others wait for a slot gives its turn up and continues
where it was, so one long answer does not hold the other agents up.

**Several GPUs.** `--gpus` (the server's default: every GPU) splits the layers into contiguous ranges, one per GPU,
balanced by the memory each needs and has. Each GPU holds its layers' dense weights, experts, KV and recurrent
state; the first one embeds the tokens, the last one holds the head and the drafter; only the residual rows
(40 KiB per token) cross between them, through pinned host memory. While one GPU reads a prompt chunk, the next
GPU reads the previous chunk. One copy of the experts in host RAM and one CPU pool serve both. Details,
projections and how it was checked on one card: `docs/DUAL-GPU.md`.

**Thinking-loop guard.** Reasoning models occasionally loop. The server watches the thinking tokens and, when
most of a recent 4K-token window repeats earlier 12-token stretches, lets the model finish its sentence, closes
the reasoning with a short note, and lets the model answer within the remaining token budget. The hand-over
reuses the engine's state, so it costs ~0.3 s regardless of the conversation's length. Real reasoning traces stay
under 5% repetition, well below the 55% trigger.

