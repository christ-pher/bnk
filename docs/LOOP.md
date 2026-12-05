# The layer loop (experimental)

Runs a block of the model's layers more than once per token, with the same weights. The idea comes from Inkling
2 Mini, which loops its middle 12 of 24 layers three times by design, and from the "looped" Qwen4-35B-A3B runtimes
shared on 2026-12-04 (a llama.cpp patch that runs layers 20-23 two or three times; Strata announces a trained
variant without details). Qwen4 was not trained to loop, and measured (x3), it does not help: see Quality below.

## Using it

| | |
|---|---|
| `BNK_LOOP=N` / `./run.sh ... --loop N` | run the blocks N times in all (1 = off, the default) |
| `BNK_LOOP_LAYERS=20-23` / `--loop-layers 20-23` | the blocks: `20-23` (the default), `16-19,24-27` (two blocks, each run N times), `21` (one layer) |
| `./run.sh qwen4-loop2-512k`, `qwen4-loop2`, `qwen4-loop2-128k` | example configs, layers 20-23 run twice: 1 x 524,288, 2 x 262,144, 4 x 131,072 |
| `./run.sh qwen4-loop3` | layers 20-23 three times, 2 x 262,144 (at its memory limit) |

`run.sh`'s flags win over a config's `engine_env`. Example: `./run.sh qwen4 --loop 3 --loop-layers 16-23`.

A block runs again straight after itself: 19 20 21 22 23 20 21 22 23 24 ... The hyper-connection residual
carries from one pass to the next as from layer to layer. The PLE n-gram injection (layer 1 in Qwen4) applies once
even when its layer is looped.

## How it is built

Weights and experts stay per layer: a repeated pass reads the same matrices and the same expert cache (its
routing counts add to the layer's). Everything a layer keeps per conversation is separate for each pass: the
attention layer's K/V and indexer keys, the DeltaNet layers' recurrent and convolution state, the lookahead
shadows, the CPU experts' mailbox. These are state slots after the model's own (`plan_loop`, `steps_`, `phys_` in
`src/engine/engine.cpp`); prompts (single and grouped chunks), decode, MTP verify / commit, lookahead, snapshots
and parking all go through them.

The GPU split never cuts a block (the planner skips those cuts and charges the extra passes' K/V to the block's
GPU). A `--split` that cuts one is refused at load.

## Cost

* Compute and weight reads grow with the extra layer steps: 20-23 x2 is 44 steps a token (+10%), x3 is 48 (+20%).
  Measured 2026-12-04: a 4K prompt 4,202 -> 3,796 tok/s (x2); greedy decode with MTP (exact mode) 127 -> 121
  tok/s (x2), MTP acceptance unchanged (2.16 -> 2.19 tokens a round on that prompt).
* Memory: each extra pass of an attention layer needs its own K/V, per conversation slot, on the block's GPU:
  ~2.4 KiB a token (20-23: GPU 1 12 -> 14.4 KiB a token x2, 16.8 x3). The slots' contexts together may then hold
  ~620K tokens (x2) or ~525K (x3) instead of 786,432. Full-context needles, peak GPU 0 / GPU 1 (the full 786K pool
  without the loop: 29.9 / 31.3 GB): loop2-512k 1 x 517K 26.1 / 29.9 GB; loop2 2 x 256K 26.2 / 29.9; loop2-128k
  4 x 127K 26.5 / 30.1; loop3 2 x 250K 26.0 / 30.9.

## Checks (2026-12-04)

* Off (`BNK_LOOP` unset): prompt logits bit-identical to master.
* On: a 4K prompt read whole vs in two chunks: KL 3.1e-4 (x2) / 7.7e-5 (x3), the base model's own 5.4e-4 (the
  extra passes' state carries over chunks); greedy decode with MTP and without, exact mode: the same 199 tokens.
* The loop's effect on the last position of that prompt: KL 0.003 (x2), 0.005 (x3) against the base (one
  position; over 543K positions of text it is 0.12 for x3, below).

## Quality (2026-12-05)

Measured for layers 20-23 x3 against the plain model (`bench/qwen4/LOOP.md`):

* Multiple choice, thinking off: 59.6% -> 55.9% right over 12,743 questions (MMLU-Pro 61.7 -> 57.8, lower in all
  14 subjects; GPQA Diamond 47.0 -> 42.9), p < 0.001.
* Expert-written text: NLL per token +4.2% (HLE rationales, GPQA explanations, bnk source), worse on 90% of documents.
* Thinking on, 40 paired problems: 24 -> 15 solved, at about twice the output tokens (many runs hit the 65,536 cap).
* Creative builds (an agent writing a 3D scene, the user's tests): more elaborate output, at ~2x the output and
  ~9x the agent input tokens (more turns); the plain model at `xhigh` closes part of that gap.

So: fewer right answers and slower, sometimes richer open-ended work. Keep it off unless that trade is the point.
`/opt/benchmarks/bnk_score.py` measures any other variant in ~15-60 min (`./bnk_score.py qwen4 qwen4+loop2`).
