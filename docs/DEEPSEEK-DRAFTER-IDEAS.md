# DeepSeek drafter and expert prefetch ideas

Two follow-up experiments for BNK’s DeepSeek V4.1 Flash IQ2_XS deployment on two 32 GiB V100s. Try expert prediction with the existing DSpark drafter first. Evaluate a custom token drafter independently.

## Predict target experts during DSpark

Use recent per-conversation routes to predict which nonresident target experts the next verification round will need. Begin prediction while DSpark drafts, then refine it when proposed token IDs become available. Stage only high-value candidates in a small pool of spare VRAM slots. DeepSeek’s router remains authoritative, and the existing CPU path handles any expert that is missing or late.

First capture routing traces, residency, transfer and repack costs, and when each prediction would become available. Replay recent-route heuristics, BNK’s current next-layer decode pull, and a predictor conditioned on draft tokens under the same staging budget. Include a perfect-knowledge replay with realistic transfer deadlines as an upper bound. Count late and unused copies, including experts staged for verification rows that never execute. Measure how many costly misses could be avoided and how much PCIe traffic each strategy adds.

If replay shows useful headroom, prototype asynchronous prefetch into spare slots without evicting hot residents. Measure committed tokens per second, p95 turn latency, useful bytes, and exposed CPU expert time under one and two concurrent sessions. Verify routed expert IDs are unchanged and compare logits against ordinary decode to detect numerical differences when execution moves from CPU to GPU.

References: [MoE-Infinity](https://arxiv.org/abs/2401.14361) and [SpecPrefetch](https://arxiv.org/abs/2607.24787).

## Build a compact token drafter

Start with a small dense model conditioned on target hidden states and trained against the exact IQ2_XS checkpoint used by BNK. Try short draft blocks and focus first on code edits and tool-result turns. Keep DSpark available for other workloads. Preserve the proposal probabilities the sampled verifier needs to maintain the target distribution.

Before training, compare tuned DSpark, lookup-only drafting, and draft-off with the freed VRAM assigned to target experts. The audited DSpark setup used about 2.9 GiB of VRAM, and sampled drafting took about 6.8 ms per round versus 105 ms for target verification. A student should earn its place through better use of expensive verification rounds, increased target residency, or both.

Compare committed tokens per second, p95 turn latency, acceptance by draft position, and resident target experts on held-out code, prose, and math cases at one and two concurrent sessions. Consider combining the token and expert predictors if each demonstrates an independent end-to-end gain.

References: [DSpark](https://arxiv.org/abs/2607.05147) and [DFlash](https://arxiv.org/abs/2602.06036).
