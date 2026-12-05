# Does the layer loop help Qwen4? (2026-12-05)

The question behind `docs/LOOP.md`: running Qwen4-35B-A3B's layers 20-23 more than once per token, with the same
(untrained) weights, as the llama.cpp patch shared on 2026-12-04 does. Measured: layers 20-23 x3 (`qwen4-loop3`)
against the plain model (`qwen4`), both UD-Q8_K_XL with `BNK_HCQ8=none`, same engine build.

**Verdict:** on everything that can be checked, the loop costs quality: fewer right answers, worse prediction of
expert text, and with thinking on about twice the tokens for fewer solved problems. In open-ended creative builds
(a scene written as code by an agent) its output was more elaborate, at ~2x the output tokens and ~9x the agent
work; part of that gap closed with the plain model at `xhigh` instead of `high`. Keep it as an experiment, not a
default. A *trained* loop (an adapter that learns to use the extra passes) is a different thing and is not measured
here.

## Stage A: teacher-forced (`bnk score`)

13,761 items, every one from a clean engine state, identical for both arms (`build/bnk score`, driven by
`/opt/benchmarks/bnk_score.py`; 40 items repeated at the end scored bit-identically in both arms). ~53 min (plain)
and ~63 min (x3) on the two V100s.

Multiple choice, thinking off, the answer slot pre-filled (`The answer is **`); the answer is the option letter
with the most probability:

| | questions | plain | loop x3 | | only plain right / only x3 right | p (sign test) |
|---|---|---|---|---|---|---|
| MMLU-Pro | 12,032 | **61.7%** | 57.8% | -3.9 | 1,122 / 649 | < 0.001 |
| GPQA Diamond | 198 | **47.0%** | 42.9% | -4.0 | 22 / 14 | 0.24 |
| HLE text-only multiple choice | 513 | 14.6% | 16.6% | +2.0 | 21 / 31 | 0.21 (near chance for both) |
| **All** | **12,743** | **59.6%** | **55.9%** | **-3.7** | 1,165 / 694 | < 0.001 |

Lower in all 14 MMLU-Pro subjects (-0.8 to -6.4 points; biology, business, economics, psychology most).

Expert-written text, NLL per token (lower is better), paired per document with a bootstrap 95% interval:

| | docs | tokens | plain | loop x3 | difference [95%] | x3 better on |
|---|---|---|---|---|---|---|
| HLE rationales | 700 | 377,590 | **1.179** | 1.224 | +0.045 [+0.043, +0.048] | 10% of docs |
| GPQA explanations | 198 | 47,949 | **1.565** | 1.628 | +0.063 [+0.055, +0.071] | 13% |
| bnk source chunks (newer than the training data) | 80 | 117,185 | **0.990** | 1.048 | +0.058 [+0.054, +0.062] | 0% |
| **All** | 978 | 542,724 | **1.172** | 1.222 | **+0.050 (+4.2%)** [+0.047, +0.052] | 10% |

How far the loop moves the model: the same top-1 token on 88.9% of the text positions (73.6% at the multiple-choice
answer slot), KL(plain || x3) 0.12 per token (a lower bound from the top 64). The 0.005 in `docs/LOOP.md`'s checks
is one position of one prompt and understates it.

## Stage B: generation with thinking on (stopped early)

Real problems, the server's sampling, `xhigh`, 65,536 output tokens, the two arms on the same items in alternating
blocks (`/opt/benchmarks/loopbench/gen.py`). Stopped by choice after the first block of 40 paired items (the result
was clear, and the full plan was ~3 days of GPU time):

| 40 items, one sample each | plain | loop x3 |
|---|---|---|
| solved | **24** | 15 |
| solved by this arm only | **10** | 1 (sign test p = 0.012) |
| output tokens per item | 18.5K | 35.7K |
| runs cut at 65,536 tokens | 7 | 16 |
| GPU time | 1x | ~2.5x |

By category (plain / x3): GPQA 13 / 10 of 16, LiveCodeBench 5 / 1 of 9, HLE 2 / 1 of 9, pentest 2 / 1 of 2, math
1 / 1 of 2, agentic 1 / 1, bnkfix 0 / 0. The loop's runs do not repeat themselves (the loop guard never fired);
they keep reasoning without converging.

## Creative builds (the user's own tests, not blind)

Agent sessions writing 3D scenes as code (voxel worlds, a solar system, Japanese pagoda scenes): the loop x3 output
was more detailed (a larger landscape with water, more accurate buildings, fish with animation). Usage for one
pagoda scene: plain at `xhigh` 1.7M input / 84K output tokens, loop x3 at `high` 15M / 170K. The large input means
many more agent turns: the loop keeps iterating on its work where the plain model stops. The plain model at `xhigh`
closed part of the gap seen at `high`. Untested: the plain model asked for several refinement rounds at a similar
token budget.

## Reproducing

```bash
cd /opt/benchmarks
./bnk_score.py qwen4 qwen4-loop3 -v          # Stage A (cached results print at once; --rerun scores again)
./bnk_score.py qwen4 qwen4+loop2 qwen4+loop3@16-19 --quick   # other loop counts / blocks, ~15 min an arm
```

Not measured: x2, other layer blocks, a trained loop.
