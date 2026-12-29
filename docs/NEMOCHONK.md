# Mistral 5 Nano (NemoChonk) port (branch `nemochonk`)

## Optional Q8 attention cache

`./run.sh nano-q8` selects the three-slot example in `configs/examples/`.
It reuses the optional `nano` vision encoder and uses 1024-token prefill chunks to leave
room for image processing. For text only, `BNK_VISION=0 BNK_CHONK_CHUNK=2048 ./run.sh nano-q8`
uses larger chunks. Both settings were tested on two 32 GiB V100s.
`./run.sh nano` uses the normal two-slot profile. Both use the same binary and GGUF.
Set the mode before engine startup; changing it requires restarting the engine.
The process environment overrides `engine_env` in the profile.
To change only the cache format, use `BNK_CHONK_Q8=1 ./run.sh nano`.

`BNK_CHONK_Q8=1` enables packed main and MTP caches. The default is FP16. Dense attention still uses
the first 2048 K/V rows as contiguous FP16. Subsequent K/V rows and every indexer key store one signed
byte per component and one FP16 scale per 32 components at the end of the row. The fused DSA kernels
unpack eight values per lane. Q8 requires the 4x128 fused indexer, even if `BNK_CHONK_DSA_FUSED_IDX=0`.
The checkpoint itself is unchanged. At 262144 tokens with 2 MiB mapping granularity, each attention layer
maps 70 + 70 + 34 MiB, or 1566 MiB per slot including MTP (2880 MiB in FP16).
These figures exclude recurrent state and scratch buffers. Run `build/test_chonk_dsa` with and without
the flag to check the indexer and both single- and multi-split sparse attention.

### KV cache types

The standard `--kv-type` options apply to nemochonk: `f16`, `q8`, `bnkv`, `bnkv3`, `bnko`, `bnkv6`, and
`bnkv5`. The nemochonk engine handles each type in its own way. For `q8`, the options `--kv-type q8`,
`--kv8`, and `BNK_CHONK_Q8=1` all select the packed cache described above. The first 2048 rows stay in
FP16, and the indexer keys and the MTP cache use the same packed layout. The engine rejects `fp8` and
`nvfp4` at load. Those cell formats have no reader in the nemochonk kernels. The bnkv modes use the
bnkv store and decode paths in the nemochonk engine.

The table gives the VRAM use in the main model, for one slot. The size per token counts all 8 attention
layers, with the K cache, the V cache, and the indexer cache. The size at 262144 tokens is the size per
token times 262144. The prefill column gives the speed for one 65536-token prompt. All modes stay within
5% of the f16 speed. The decode column gives the speed for 4095 greedy tokens at 65536 tokens of depth.
The test uses no MTP and no lookup drafts. Each token takes one decode step. The q8 decode speed equals
the f16 speed. The bnkv decode speeds are 6% to 12% below the f16 speed. The KL columns give the mean KL
divergence from f16 at 8192 and at 32768 tokens of depth, measured on 2047 scored tokens. Same-top1 stays
between 97% and 99% for all modes at both depths.

| Mode | VRAM (B/token) | VRAM (GiB) @262144 | Prefill (tok/s) | Decode (tok/s) | KL @8k | KL @32k |
|---|---|---|---|---|---|---|
| f16 | 10240 | 2.50 | 4991 | 102 | reference | reference |
| q8 | 5440\* | 1.33 | 4992 | 102 | 0.00099 | 0.00125 |
| bnkv6 | 5280† | 1.29 | 4958 | 95 | 0.00167 | 0.00158 |
| bnkv5 | 4896† | 1.20 | 4942 | 95 | 0.00162 | 0.00213 |
| bnkv | 4128† | 1.01 | 4898 | 89 | 0.00093 | 0.00112 |
| bnkv3 | 3872† | 0.95 | 4884 | 89 | 0.00103 | 0.00132 |
| bnko | 4128† | 1.01 | 4771 | 95 | 0.00067 | 0.00093 |

\* The first 2048 q8 rows stay in FP16. Later rows use this size. † The indexer cache is in FP16 in the
bnkv modes. Set `BNK_CHONK_Q8=1` with a bnkv mode to pack the indexer keys too. The VRAM then drops to
4320 B/token (1.05 GiB) for bnkv6, 3936 (0.96) for bnkv5, and 3168/2912 (0.77/0.71 GiB) for bnkv/bnko
and bnkv3. The sizes exclude the MTP cache, the fixed bnkv refined-cache buffers, and 2 MiB mapping
granularity. Bnkv, bnkv3, and bnko also keep a host-RAM archive. That archive is not in the VRAM numbers.

The native q8 cache matches f16 exactly below 2048 tokens. At larger depths, bnko and bnkv have the
smallest KL values. Bnkv6 and bnkv5 have a KL value close to q8. They also use less VRAM than q8.

## Hybrid VRAM/RAM MXFP4 expert offloading (e.g. dual 16 GiB V100s)

When all routed MXFP4 experts fit in VRAM (such as two 32 GiB V100s), the engine stays on its untouched
all-resident CUDA-graph path with zero overhead. When free VRAM cannot hold all 48 GB of routed experts
(or when `--cache-gib` / `BNK_CHONK_OFFLOAD=1` is passed), `src/chonk/chonk_offload.cpp` activates
hybrid offloading automatically:

* **Full MXFP4 precision preserved:** All 14,336 routed experts live in one page-locked host-RAM arena
  (~45 GiB, R-layout MXFP4, zero runtime conversion). Both VRAM hits and CPU/PCIe misses read the exact
  same MXFP4 blocks.
* **Adaptive hot/cold VRAM cache:** Non-expert trunk weights (~5.8 GiB total across GPUs), optional
  built-in MTP (`2.13 GiB`, auto-disabled if GPU 0 lacks headroom), and elastic KV reserve stay in VRAM;
  the remaining VRAM on each GPU holds the hottest routed experts (~40% resident on 2 × 16 GiB V100s).
  Routing counts persist via `--counts` (saved on exit) so restarts warm-start with the hot expert set.
* **Overlapped decode & tensor-core prefill:** During decode, VRAM-resident hits run on the GPU side
  stream while missed experts run on a multi-threaded AVX2 CPU pool (`--threads`), overlapped with the
  mixer and shared expert via NemoChonk's latent shortcut. During prefill, missed experts stream in
  double-buffered PCIe waves (`BNK_CHONK_PF_STAGE`, default 16 experts = 103 MiB/GPU) straight into the
  V100 tensor-core MXFP4 kernel (`k_chonk_moe_tc`).
* **Usage & per-GPU control (no special config required):**
  * Plain `./run.sh nano` (or `./run.sh /path/to/model.gguf`) auto-detects when routed experts don't fit in VRAM and enables hybrid offloading automatically.
  * Override cache size, CPU threads, K/V format, or MTP directly via CLI flags on any config:
    ```bash
    ./run.sh nano --kv8 --cache-gib 7.5,10.5 --threads 22
    ./run.sh nano --kv8 --no-mtp --threads 22        # frees ~2.1 GiB on GPU 0 for more resident experts
    ./run.sh nano --offload --cache-gib 0            # 100% RAM/CPU expert offload
    ```
  * `./run.sh nano-16gb` is an optional convenience preset in `configs/examples/` with Q8 K/V and 1,024-token chunks pre-selected. Run `build/test_chonk_offload` to verify hybrid decode and prefill wave accuracy against the all-resident reference.

Mistral 5 Nano Preview, `mistralai/NemoChonk-Nano-95B-A7B-Preview` (released 2026-12-17, Mistral 5 Ecosystem
Open-Weight License): 95.2B parameters, 6.7B active, pretrained with NVIDIA (Nemotron Coalition). No GGUF exists
and no llama.cpp support, so bnk converts the consolidated safetensors itself (`tools/convert_nemochonk.py`) and runs
it through a fifth engine, `src/chonk` (GGUF architecture `nemochonk`). The reference for the model's semantics
is the Mistral vLLM fork (`github.com/mistral/Mistral5-NemoChonk-Preview`, `vllm/models/mistral/mistral_large5/nvidia`).

## The model

72 sublayers in the pattern `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`: a block is a
mixer (`M` Gated DeltaProduct, `*` sparse MQA) and optionally an FFN (`-` dense, `E` MoE), so 40 blocks: 32 GDP and
8 attention mixers, 4 dense FFNs and 28 MoE. E = 3072, vocabulary 262,144 (tekken v15), context 1M.

* **Wide residual**: three residual streams, all the embedding at the start. Every sublayer reads its input as
  `rms_norm(sum_s sigmoid(read_s) S_s) * norm` and writes its output `u` as
  `S_s = S_s (1 - 0.1 sigmoid(-retention_s)) + 2 sigmoid(write_s) u` (per-stream scalars: 3 floats each). The head
  reads the streams once more (`out_read`, the final norm).
* **Gated DeltaProduct** (32 blocks): 24 heads, keys 128, values 64, three Householder steps. q | k | v (k and v
  three per head) through a causal convolution of 4 taps and silu, q and k L2-normed; per token and head the state
  `[128][64]` decays by `exp(-exp(A_log) softplus(decay + dt_bias))` once, then takes three delta-rule updates
  `S += beta_j k_j (v_j - S^T k_j)^T` (beta a sigmoid), and the output `S^T q / sqrt(128)` goes through
  `rms_norm(o * silu(z)) * w` per head (the gate before the norm) and the output projection.
* **Sparse MQA** (8 blocks): 16 query heads of 256 over one K/V head, no RoPE, softmax scale 1/16. DSA: a lightning
  indexer (4 heads of 128: LayerNorm'd queries, LayerNorm'd keys, per-head weights scaled by 1/sqrt(128 * 4))
  scores `sum_h w_h relu(q_h . k)` and each query attends to its top 2,048 keys.
* **Latent shortcut MoE** (28 blocks): the routed experts take their input at the block's *start* (a third read of
  the streams, before the mixer runs), the shared expert after the mixer. Router F32, sigmoid; the top 10 of
  `sigmoid + bias`, weights `sigmoid / sum * 3.16`. The routed input is projected to a 768-wide latent; 512 experts
  (MXFP4: 768 -> 4096 -> 768, no gate, `relu(16 tanh(x / 16))^2`); the sum is RMS-normed and projected back up. The
  shared expert and the dense FFNs use the same clamped squared ReLU (3072 -> 4096 / 12288 -> 3072).
* **MTP drafter (`chonk_mtp.h/.cpp`)**: built-in single-stream MQA + DSA + Latent-Shortcut MoE block (all 27 `mtp.*` tensors, depth 3), resident on the last stage's GPU. Shares stage 0's BF16 `token_embd.weight` directly over P2P (zero duplicate embedding VRAM) and runs a Q4_K R-layout draft head (over `--draft-vocab` or full 262K vocab) while the main model verifies against the exact Q8_0 head. Captured as CUDA graphs with side-stream overlap between the shared expert and routed MoE; supports both greedy and 100% lossless stochastic speculative decoding (`--temp 1.0`, calibrated draft temperature scaling `{0.95, 0.85, 0.75}`). Prompts populate MTP's KV/IK cache via aligned cuBLAS HGEMM (`feed_prefill`).
* Vision: a Pixtral-style encoder (below).
* Chat format (mistral_common 2.0.0rc1, `InstructTokenizerV15`): `<s>[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]
  [AVAILABLE_TOOLS][..][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]..[/INST]`,
  answers `[THINK]..[/THINK]text[TOOL_CALLS]name[ARGS]{json}</s>`, results `[TOOL_RESULTS]..[/TOOL_RESULTS]`.
  Effort low / high / max (default high); there is no off. Earlier turns keep their reasoning.

## Size

The release is 63.3 GB (4 shards): the routed experts 47.9 GB in MXFP4, everything else BF16 (the trunk's values
are MXFP8-representable: the checkpoint was trained in MXFP8 and ships the block scales beside them), plus the
vision encoder 3.3 GB and the MTP layer 1.9 GB.

The converted GGUF is 55.95 GB (52.1 GiB):

| Part | Size | Share | Format |
| --- | --- | --- | --- |
| Routed experts (28 layers x 512) | 47.92 GB | 85.6% | MXFP4, bit-exact |
| Mixers (GDP / MQA), norms, residual mixes | 2.36 GB | 4.2% | Q8_0 (vectors, decay / beta F32) |
| MTP experts | 1.71 GB | 3.1% | MXFP4 |
| Embedding | 1.61 GB | 2.9% | BF16 (exact) |
| Head | 0.86 GB | 1.5% | Q8_0 |
| Shared experts | 0.75 GB | 1.3% | Q8_0 |
| Dense FFNs, router, latent projections, indexers, MTP rest | 0.75 GB | 1.3% | Q8_0 / F32 |

The vision encoder is a separate 3.34 GB F16 mmproj. On the two V100s every weight is resident: 25.6 GiB on GPU 0
(blocks 0-19 and the embedding) and 24.9 GiB on GPU 1 (blocks 20-39 and the head), leaving ~5.5 GiB a card. The
cache is small: 8 attention layers x (one 256-wide K/V head + 128 index-key halves) = 10 KB a token, so 128K tokens
cost 1.25 GB over both cards (the GDP state is 25 MB a conversation, whatever its length). A token reads ~5.3 GB of
weights (6.7B active).

## Converting

```
pip install --target ~/.cache/bnk/mc2 "mistral_common[image]==2.0.0rc1"   # the template / tokenizer checks only
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/.cache/bnk/nemochonk/src
~/.cache/bnk/convert-venv/bin/python -I tools/convert_nemochonk.py --src ~/.cache/bnk/nemochonk/src \
    --out ~/.cache/bnk/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0.gguf \
    --mmproj ~/.cache/bnk/nemochonk/mmproj-NemoChonk-Nano-F16.gguf --template templates/nemochonk.jinja [--delete-src]
```

The experts' OCP MXFP4 rows become ggml MXFP4 blocks by reordering nibbles only (same codes, same E8M0 byte).
Tensor data are written in source-shard order, so `--delete-src` removes each shard once its tensors are written
and read back: about 75 GB of free disk at the peak instead of 120. The read-back check decodes a sample of every
shard's tensors from the output (MXFP4: identical values; Q8_0: within half a step plus the fp16 rounding of the
scale). The embedding stays BF16 because Q8_0's fp16 scale goes subnormal on ~165 rare tokens' tiny rows.

## The engine (`src/chonk`)

* `chonk_model`: the config from the GGUF and one pipeline stage's weights (q | k | v | z and q | k | v stacked,
  Q8_0 in the R layout, experts MXFP4 as stored). The split balances the bytes (`BNK_CHONK_SPLIT=b` overrides).
* `chonk_ops.cu`: the wide read / write (a block's write is applied by the next block's read, one pass for up to
  two reads), the GDP convolution, L2 norm, gates, recurrence (a block per head and 32 value columns, four warps
  splitting the 128 key rows) and gated norm, the clamped squared ReLU, the K/V store, and the MoE: routing (a warp
  per token), the pairs grouped by expert on the device, MXFP4 x int8 dp4a GEMVs per expert (`unpack_sub<QT_MXFP4>`),
  the weighted sum. Decode windows and prompt chunks use the same path.
* `chonk_dsa.cu`: the indexer's LayerNorms, its scores, a radix top-k per query (ties to the lower index, a parallel
  ordered scan), and MQA over the selected keys (a warp per head, keys in tiles of 32, split-K for decode). The
  indexer keys of every token are cached (fp16); while a query sees at most 2,048 keys, every key is selected and
  the dense tensor-core attention runs (`dense/dense_attn.cu`, now with 16 heads per KV head and no gate).
* `chonk_engine`: supports `N >= 2` GPU pipeline splits (`--split` or `BNK_CHONK_SPLIT` overrides), multiple
  conversation slots (`--slots`), elastic FP16 KV/IK caches (`ElasticBuf` + per-stage `VramBudget`), batched
  multi-slot decode (`forward_batch`), and CUDA-graphed two-lane pipelined decode on 2 GPUs (`forward_pipe`).
  Checkpoints of the GDP states live on the host (server snapshots), and partial verify windows commit directly
  from per-step GDP snapshots saved during the verify pass.
* Server: `templates/nemochonk.jinja`, `MistralParser` (serve/chat.py), the tekken pre-tokenizer (serve/tokenizer.py),
  effort mapping, snapshots before the first `[INST]` and at the prompt's end (serve/server.py).
* Config: `configs/Mistral-5-Nano-MXFP4-Q8_0.json` (`./run.sh nano`): 2 slots × 256K elastic FP16 context, built-in depth-3 MTP (`draft=4, min_p=0.5`), the card's sampling, and the vision encoder (`BNK_VISION=0` serves text only).

## Images

The mmproj (`mmproj-NemoChonk-Nano-F16.gguf`, projector `nemochonk`, 3.34 GB) holds a Pixtral-style encoder
(`vllm/model_executor/models/pixtral.py`: VisionTransformer, PatchMerger, VisionLanguageAdapter): 14 x 14 patches,
the patch embedding RMS-normed, 30 blocks of width 2048 (16 heads, RMSNorm, SwiGLU 6144, no biases, 2D RoPE on
interleaved pairs: the first half of the frequencies on the patch's row, the second on its column, theta 10000),
full attention over the image, then an RMSNorm, every 2 x 2 block of patches merged by one matrix (8192 -> 2048,
torch unfold order) and Linear (2048 -> 3072), tanh GELU, Linear (3072 -> 3072).

* Sizing (mistral_common's ImageEncoder, `serve/vision.py` `mistral_size`): the longer side at most 1,540 px, the
  merged grid `ceil(side / 28)`, the image stretched to fill it exactly (cv2 INTER_AREA in the reference; PIL box
  filter shrinking, bilinear growing here: same sizes, pixel mean difference 0.01-0.04 of 255); transparency over
  white; CLIP mean / std. A 1,540-px square is 55 x 55 cells.
* Prompt: each row of cells is followed by `[IMG_BREAK]`, the last by `[IMG_END]`; the template writes one `[IMG]` per
  image (mistral_common's rule kept: text chunks then one image put the image first) and the server expands it to
  the span's placeholder ids (rows x (columns + 1)). The encoder returns the whole span; the markers' rows are the
  language model's own embeddings of the two tokens.
* Runs on GPU 0 (`src/vision`, `encode_nemo`): weights fp16 in page-locked host memory streamed a layer ahead,
  activations in a temporary allocation (~0.5 GB for the largest image). A 1064 x 756 diagram (1,026 cells) encodes
  in ~0.57 s.
* Checked: `tools/chonk_vision_ref.py` (fp32 torch from the mmproj) vs `tests/test_chonk_vision`: mean 0.95% per
  cell, cosine 0.9997; the same reference with BF16 products (how vLLM serves it) is further away (mean 4.2%), the
  same few low-norm cells being the most sensitive in both. `tools/chonk_template_check.py --image A --image B`:
  14 image layouts give mistral_common's ids. End to end: the shapes, colours and text of a test card, the labels of
  a diagram, follow-up questions about it (the prefix with the image reused).

## Verification (2026-12-17)

* Reference: `tools/chonk_ref.py`, a plain fp32 torch forward from the BF16 safetensors (CPU). It writes coherent
  text (`[THINK]I need to ...`); ablations on a 300-token text pick each ambiguous detail: next-token NLL 3.08 as
  built vs 8.17 with the convolution taps reversed, 10.90 with the norm before the gate, 3.26 with the decay after
  the updates.
* `tests/test_chonk` + `tools/chonk_cmp.py` against the reference's dumps (`~/.cache/bnk/nemochonk/ref`):
  27-token chat prompt: top-1 100%, every block's streams within 0.4% (first blocks) to 2.5% (last); 1,100-token
  markdown text, prompt chunks / decode / verify windows (8 rows, 1-7 kept): top-1 98.2 / 98.1 / 98.3%, mean KL
  0.003, NLL 2.644 vs the BF16 reference's 2.640 (+0.1%).
* `tests/test_chonk_dsa`: the selection identical to a CPU top-k (ties included) on 12 queries past 3,000 keys,
  the sparse attention within 1e-6.
* `tools/chonk_template_check.py`: the template (through the server's message handling) and the tokenizer give
  mistral_common's ids on ten conversations (system, effort, multi-turn, kept reasoning, tools, parallel calls,
  results, unicode) and a text corpus.
* End to end: greedy answers are correct (a palindrome function; a 10.8K-token document question answered from the
  middle of the document through DSA); the server separates reasoning, parses parallel tool calls, streams the
  answer after tool results, and a second turn reuses 4,418 of 4,429 prompt tokens.

## Speed (two V100s, 150 W)

* **v0.7.2 (MTP enabled, `--mtp builtin --draft-vocab`, `--draft 4 --min-p 0.5`):**
  * Decode (coding/reasoning chat, greedy, 512 tok): **189.3 tok/s** (`2.84 tok/round`, `13.13 ms` verify + `1.87 ms` draft + `0.02 ms` commit — **2.72x** over v0.7.0's `69.5 tok/s`, **1.66x** over v0.7.1's `114.1 tok/s`).
  * Decode (coding/reasoning chat, model-card stochastic `T=1.0, min_p=0.005`, lossless): **169.4 tok/s** (`2.50 tok/round`, **2.53x** over v0.7.0's `67.0 tok/s`, **1.57x** over v0.7.1's `108.0 tok/s`).
  * Decode (DSA-active `3.3K` ctx, greedy, non-repeating): **151.0 tok/s** (`2.27 tok/round`, **2.28x** over v0.7.0's `66.3 tok/s`).
  * Decode (high-entropy raw prose `1.1K` ctx, greedy): **148.4 tok/s** (`1.97 tok/round`, **2.19x** over v0.7.0's `67.6 tok/s`).
  * Decode (copy-heavy `10.8K` ctx, lookup ON, `T=16` verify): **500.4 tok/s** (`16.0 tok/round`, async `!draft` MTP KV feed `0.03 ms/round`).
  * Prompts (2-stage pipelined, `chunk=2048`, MTP KV feed included): **2,269 tok/s** at 1.1K, **3,991 tok/s** at 10.8K (`4,507 tok/s` without MTP), **4,571 tok/s** at 20.5K (`4,961 tok/s` without MTP; steady-state MTP prefill overhead ~2.4%).
  * Accuracy (`long1100.npz`, prefill / decode / verify): top-1 `98.09 / 97.55 / 98.36%`, mean KL `0.0025 / 0.0032 / 0.0024`, NLL `2.6441 / 2.6374 / 2.6387` (ref `2.6403`).

* **v0.7.3 (multi-slot + elastic FP16 KV + two-lane pipelined decode + N-GPU split):**
  * 2 concurrent slots (`--slots 2 --ctx 262144` + `mmproj` + MTP, `--pipe` two-lane CUDA graphs): **239.3 tok/s** aggregate greedy (**119.6 tok/s** per conversation; `7.09 ms`/fwd), **238.7 tok/s** stochastic (`T=1.0, min_p=0.005`), **234.1 tok/s** mixed DSA (`3.3K` ctx) + dense — **100% bit-for-bit identical** to solo decoding on both dense and DSA slots (with deterministic warp-ballot top-k in `k_topk_3pass`).
  * Elastic FP16 KV/IK caches (`ElasticBuf` + `VramBudget`) map physical VRAM lazily in 2 MiB pages as conversations grow and unmap on reset/rollback, enabling `2 × 256K` with full FP16 precision, MTP, and vision encoder headroom (`900 MiB` GPU 0 reserve) on 2× V100 32GB (and automatic 3+ GPU splitting when more GPUs are present).

* **v0.7.6 (host-RAM conversation parking, prefix forking, periodic checkpoints):**
  * Host-RAM conversation parking (`--park-gib`, pinned reusable DMA buffers): parks idle/displaced conversations (~1.5 GiB for 130K tokens) in ~150 ms across both GPUs concurrently and restores them on return, plus automatic idle-slot VRAM eviction to RAM when two large conversations exceed combined VRAM.
  * Prefix forking (`can_fork()`, `BNK_FORK_MIN=64`): new conversations and subagents sharing a system prompt fork the prefix from a live or parked slot via D2D/H2D copy (~2 ms) without rewinding the parent conversation; the earliest (system-prompt) checkpoint stays pinned across long sessions (`kCkpts=16`).
  * Periodic mid-prompt checkpoints (`snap_every()=8192`, `BNK_SNAP_EVERY`): long prompts drop evenly spaced snapshots so mid-conversation edits resume near the divergence point instead of re-reading from the start.

## Not yet

(Feature-complete for multi-slot agentic serving.)
