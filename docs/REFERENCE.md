# Reference: options, environment, configs, CLI

Moved from the README (2026-12-01). The README's "Using it" has the everyday options.

## Server and engine

**run.sh**

| | |
|---|---|
| `./run.sh` | on a terminal: pick a model (configs that download the same weights are one), then one of its configs: the default, the variants in `configs/examples/` and your own in `configs/local/`, shown as slots x context or by their `"variant"` text (a model not downloaded yet is offered for download) |
| `./run.sh iq3_s` | a model by its config name or alias, or a path to a model's first `.gguf` shard |
| `--port 8080` | HTTP port |
| `--ctx 262144` | maximum context (256K is the model's native length; memory is only used as needed) |
| `--slots 3` | conversations decoded at once (batched); `1` serves one at a time |
| `--no-mtp` | no speculative decoding |
| anything else | passed to the server (`.venv/bin/python -m serve.server --help`); to keep an option, put it in the model's `server_args` |

| Environment | |
|---|---|
| `BNK_SLOTS=3` | conversations decoded at once |
| `BNK_KV8=1` | 8-bit K/V cache instead of fp16 (40% less VRAM and parking RAM per token; output within kernel-reordering noise) |
| `BNK_PARK_GIB=24`, `BNK_SLICE_S=10` | host RAM for parked conversations, and the time slice when requests wait for a slot; `0` turns either off |
| `BNK_READ_SHARE=0.5` | while a prompt is read, the other requests decode for this share of each chunk's time (`0`: reads block them) |
| `BNK_DRAFT_BATCH=0` | draft for each conversation on its own instead of in one batched pass |
| `BNK_LOG_LEVEL=quiet\|info\|debug` | terminal output: `info` prints a line per request and a live status line |
| `BNK_VRAM_LOG=1`, `BNK_VMEM_LOG=1` | log to the engine log when the VRAM budget corrects itself against the driver / when the expert cache shrinks or grows |
| `BNK_THINK_GUARD=0`, `BNK_CONTENT_GUARD=0` | turn the thinking-loop guard off / the answer's loop guard off (it ends an answer that repeats itself verbatim as `length`, dropping a tool call that was being repeated) |
| `BNK_VISION=0`, `BNK_IMAGE_MAX_TOKENS=4096`, `BNK_IMAGE_URLS=0` | serve text only (no vision encoder) / the largest image in tokens (Qwen: one per 32x32 pixels; DeepSeek: at most 1,024 cells, its own cap) / refuse image URLs (data URLs only) |
| `BNK_DRAFT_VOCAB=` | draft over the whole vocabulary (e.g. for chats in non-Latin scripts) |
| `BNK_MODELS`, `BNK_MTP` | a models folder (instead of the Hugging Face cache) and the MTP layer (`setup.sh` and `models.sh` save them to `bnk.env`) |
| `BNK_SERVER_API_KEY` | require keys, with this one accepted as an admin key besides the ones in `~/.cache/bnk/security.json` (Security page, `python -m serve.security`; `docs/SECURITY.md`) |
| `BNK_FAST_READ=0`, `BNK_KEEP_CACHE=0/1` | load through the file mappings as before (no read-ahead, no direct reads) / force the expert files out of (0) or into (1) the page cache at load (default: kept when RAM allows; `docs/COLD-START.md`) |
| `BNK_MAX_BODY_MB=64` | the largest request body (images included); larger ones are refused with 413 |
| `BNK_CPU_PIN=1`, `BNK_CPU_CHUNKS=3` | pin the CPU expert workers to cores / split their work dynamically (no measurable gain on this machine, so off by default) |
| `BNK_DS_ADAPT=4`, `BNK_DS_ADAPT_SWAPS=8` | DeepSeek: the adaptive expert exchange, every N decode forwards up to M exchanges in flight a GPU (`0` keeps the placement from the start static); `BNK_COUNTS_CAP=268435456` caps the routing-counts file (halved past it, so the ranking follows the recent workload) |
| `BNK_DS_SPARK_ROUND_MS=40`, `BNK_DS_SPARK_ROW_MS=10`, `BNK_DS_SPARK_PMIN=0` | DeepSeek's DSpark drafter (`docs/DSPARK.md`): the schedule's plain-round and verify-row costs, and a floor on a draft's survival probability; `BNK_DS_SPARK_TRACE=1` prints every drafted position |

**Per-model configs** - `configs/<name>.json` (your overrides and own models: `configs/local/`, see `configs/local/README.md`).
`"mtp"` names the model's drafter: a file of its download (`"dspark-Inkling-2-Mini-Q8_0.gguf"`), a path in
`~/.cache/bnk`, or an absolute path:

```json
{
  "notes": "free text",
  "aliases": ["iq3_s"],
  "source": {
    "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
    "revision": "ed59f92082b1e93c0e96d60a8b11aab089b52f09",
    "files": ["IQ3_S/...-00001-of-00002.gguf", "IQ3_S/...-00002-of-00002.gguf"]
  },
  "sampling": { "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0 },
  "speculation": { "draft": 4, "draft_min_p": 0.8 },
  "thinking_loop_guard": true,
  "content_loop_guard": true,
  "server_args": ["--model-id", "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S", "--max-tokens", "32768", "--slots", "3"],
  "engine_args": ["--threads", "24"]
}
```

This is where a model's persistent settings go; the file's name is the model's name, and `run.sh` takes it or
one of its `aliases`. `source` says what `./models.sh download` fetches (every shard, the first one first, at the
pinned `revision`; or `"path"` for a model already on disk). For a `.gguf` path, `run.sh` loads the config named
after the file if there is one. `server_args` are any server options (port, context, slots, model id,
completion budget, API key ...) and are read as if typed before the command line, so options given to `run.sh`
still win. `engine_args` go to the engine (`--threads`, `--cache-gib`, ...; see `tools/bnk_main.cpp`). Sampling
values are defaults; a request's own fields take precedence. The shipped speculation settings come from sweeps on
this machine: drafting up to 4 tokens with a 0.8 confidence cutoff was 13-18% faster than the engine's defaults
(3 tokens, 0.5 cutoff). Sampling with repetition or presence penalties, or with `top_k` 0, runs on the CPU (slower,
especially `top_k` 0); everything else picks its candidates on the GPU.
`"ple_gguf"` (an absolute path) loads the PLE n-gram table from another GGUF: for a model without one, or in place of
the model's own (e.g. Qwen4's lossless BF16 table, Unsloth's `engram/Qwen4-35B-A3B-engram-BF16.gguf_file`, instead of
the Q8_0 one in UD-Q8_K_XL: 38 GiB of locked RAM instead of 20; the full `bnk_score` set measured no difference).

**APIs** - OpenAI `POST /v1/chat/completions` and `/v1/completions` (streaming, tools, `reasoning_content`),
OpenAI Responses `POST /v1/responses` with `GET` / `DELETE /v1/responses/{id}` (`docs/RESPONSES-API.md`),
Anthropic `POST /v1/messages`, `GET /v1/models`. Thinking is on by default; turn it off per request with
`"chat_template_kwargs": {"enable_thinking": false}`, or set a level with `reasoning_effort` (`none`, `minimal`, `low`,
`medium`, `high`, `xhigh`, `max`, or a number 1-100), translated to the model's own levels (Qwen3.8 and its
post-trains: low / medium / xhigh; Qwen4: low / high / xhigh, high when none is given; DeepSeek-V4.1: low / high /
max or a budget 1-100). A config sets the defaults the same way, e.g. `"chat_template_kwargs": {"reasoning_effort":
"low"}` or `{"enable_thinking": false}`, and `--effort LEVEL` (or `BNK_EFFORT`) at start sets the level over the
config's (`./run.sh qwen4-384k --effort xhigh`: for clients that send none, like pi with `"reasoning": false`); a
request's own level or `enable_thinking` beats them (`tests/test_thinking_default.py`). Requests may also set `draft` and
`draft_min_p`.

```bash
curl localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

**Dashboard** - live analytics built with [shadcn/ui](https://ui.shadcn.com/): decode and prompt-processing
speeds, speculation, expert-cache hit rates per layer, GPU / PCIe / CPU / memory, **conversations** (who is
generating, who waits, which are on the GPU or parked in RAM, each one's turns), requests, the engine log, and a
chat panel for testing. The sidebar lists the OpenAI and Claude API base URLs and the served model id. Data arrives
over server-sent events (`GET /api/stream`); `GET /api/stats` returns a snapshot.

**Several agents.** Up to `--slots` requests (3) run at once, decoded together; more wait in line and take turns
by time slice. Every conversation keeps its state between turns, on the GPU while it fits a slot and parked in
host RAM otherwise, so a follow-up turn reads only its new tokens. While one request's prompt is read, the others
keep decoding between its chunks (half of each chunk's time by default, `BNK_READ_SHARE`): a long first turn no
longer freezes every other agent.

**Engine CLI** - `build/bnk` also runs on its own:

```bash
build/bnk run   --model M --tokens-file ids.csv --max-new 200 --mtp mtp.gguf   # generate, with timings
build/bnk multi --model M --slots 3 --tokens-file a.csv,b.csv,c.csv --max-new 200 [--solo]
                                                                               # several conversations batched
build/bnk check --model M --tokens-file ids.csv --ref ref/prefix              # vs llama.cpp, layer by layer
build/bnk pdump --model M --tokens-file ids.csv --ref out.bin                 # process a prompt, write its logits
build/bnk score --model M --tokens-file items.txt --ref out                   # teacher-forced scoring, many items
```

`score` reads one item a line, each from a clean state: `n S t0 .. tN-1` (read the first S tokens, then the
log-probability of every following token) or `c K k1 .. kK t0 ..` (read the tokens, then the log-probabilities of the
K candidate tokens at the last position: a multiple-choice question's option letters); it writes `out.jsonl` (one
line an item) and `out.top` (every scored row's top 64, for KL between runs). `/opt/benchmarks/bnk_score.py` builds
the items (MMLU-Pro, GPQA, HLE, expert solutions, bnk's source) and compares configs with paired statistics
(`bench/qwen4/LOOP.md`).
`BNK_SPLIT=N` makes `pdump` time only the tokens after the first N (a follow-up turn at depth),
`BNK_NLL_SKIP=N` makes `nll` read the first N tokens as a prompt and score the rest, `BNK_NLL_DUMP=file` /
`BNK_NLL_REF=file` save a run's top-64 log-probabilities / report another run's KL divergence from them,
`BNK_PROFILE_DECODE=1` limits an `nsys --capture-range=cudaProfilerApi` profile of `bnk run` to decoding, and
`BNK_ROUTE_LOG=file` records every decode step's routing and timing for `tools/batch_sim.py`.

**Tools and tests:** `tools/multi_agent_bench.py` and `tools/agent_bench.py` (agent workloads against a running
server), `tools/park_check.py` (parking exactness), `tools/serve_check.py` (concurrent serving exactness, reads
interleaved with decoding), `tools/llama_ref.cpp` (llama.cpp reference dumps for `check`),
`tests/` (kernel tests: `test_dequant`, `test_cpu_kernels`, `test_topk`; benchmarks: `bench_qsa_attn`,
`bench_sampler`, `bench_gemv`, `bench_cpu_experts`).

