# Reference: options, environment, configs, CLI

Moved from the README (2026-12-01). The README's "Using it" has the everyday options.

## Server and engine

**run.sh and server CLI flags** (all flags below work directly with `./run.sh MODEL [FLAGS...]` or `.venv/bin/python -m serve.server`; no custom config file required):

| Flag | Default / Env | Purpose |
|---|---|---|
| `./run.sh` | interactive | Pick a model and config (`configs/`, `configs/examples/`, `configs/local/`) |
| `./run.sh NAME\|PATH` | `iq3_s` | Start a model by config name, alias (e.g. `nano`, `qwen4`, `inkling`), or raw `.gguf` path |
| `--host`, `--port` | `0.0.0.0`, `8080` | HTTP bind host and port |
| `--ctx N` | `262144` | Maximum context length per conversation slot (elastic; memory mapped as needed) |
| `--slots N` | `3` (`BNK_SLOTS`) | Concurrent conversation slots decoded in one batch (`1` = one at a time) |
| `--max-tokens N` | `8192` | Default completion token budget per request |
| `--slice SEC` | `10` (`BNK_SLICE_S`) | Time slice before yielding a slot to waiting requests (`0` = never yield) |
| `--park-gib G` | `24` (`BNK_PARK_GIB`) | Host RAM budget for parked conversations (`0` = off) |
| `--gpus SPEC` | `all` (`BNK_GPUS`) | CUDA devices to use, e.g. `0`, `0,1`, or `0,1,2` (`all` = every GPU) |
| `--split SPEC` | auto (`BNK_SPLIT_LAYERS`) | Pipeline split layer(s) for multi-GPU runs, e.g. `19` (2 GPUs) or `15,28` (3 GPUs) |
| `--cache-gib SPEC` | auto (`BNK_CACHE_GIB`) | Per-GPU VRAM expert cache budget in GiB for tiered MoE engines (e.g. `8`, `7.5,10.5`, or `0` for 100% RAM/CPU offload; overrides auto-sizing) |
| `--threads N` | auto / `24` (`BNK_CPU_THREADS`) | CPU worker threads for offloaded/missed experts |
| `--offload` | auto (`BNK_CHONK_OFFLOAD=1`) | Force hybrid VRAM/RAM expert offloading (NemoChonk auto-enables offload whenever routed experts don't fit in VRAM) |
| `--kv8` | off (`BNK_KV8=1` / `BNK_CHONK_Q8=1`) | Enable 8-bit Q8 K/V attention cache instead of FP16 (works across Qwen, dense, Muse, and NemoChonk) |
| `--kv-type TYPE` | `f16` (`BNK_KV_TYPE`) | K/V cache cell format: `f16`, `q8`, `fp8`, `nvfp4`, `bnkv`, `bnkv3`, `bnko`, `bnkv6`, `bnkv5` (`docs/BNKV.md`; NemoChonk supports `f16`, `q8`, and `bnkv*`) |
| `--vram-reserve-gib G` | `0.75` | Physical VRAM to leave free per GPU beyond the expert cache |
| `--adapt-every N` | `4` | Decode forwards between adaptive expert cache updates (`0` = static cache) |
| `--adapt-swaps N` | `16` | Maximum expert swaps started per adaptive cache update |
| `--no-graphs` | off | Disable CUDA graph capture for decode |
| `--no-mtp` | off | Disable speculative decoding / built-in MTP drafter |
| `--mtp PATH`, `--draft N`, `--draft-vocab FILE` | config | Speculative drafter GGUF (or `builtin`), max draft tokens per round, and draft token subset |
| `--counts FILE`, `--profile FILE` | cache | Routing counts file for adaptive warm-start (`BNKC`) / static initial expert ranking |
| `--mmproj PATH`, `--image-max-tokens N` | config, `4096` | Vision encoder GGUF and max image token budget (`BNK_VISION=0` disables vision) |
| `--ple-gguf PATH` | config | External PLE / Engram n-gram table GGUF |
| `--loop N`, `--loop-layers A-B` | off (`run.sh`) | Layer looping for the main engine (`docs/LOOP.md`) |
| `--ink-split-gpu`, `--split-ctx N` | off, `131072` | Inkling: run one independent engine per GPU instead of tensor parallel |
| `--effort LEVEL` | config (`BNK_EFFORT`) | Default thinking effort (`none`/`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `on`, or `1–100`) |
| `--no-think-guard`, `--no-content-guard` | off | Disable thinking-loop / verbatim answer-loop guards |
| `--ablit-vec PATH`, `--ablit-alpha F`, `--ablit-preload`, `--ablit-model-id ID` | config | Hot-loadable rank-1 abliteration vector options (`docs/ABLIT-HOTLOAD.md`) |
| `--model-id ID`, `--config FILE`, `--cache-dir DIR`, `--api-key KEY` | auto | Served model ID, explicit config JSON, cache directory, and admin API key |
| `--log FILE`, `--log-level quiet\|info\|debug`, `--verbose` | `info` | Engine log path, terminal verbosity, and HTTP request logging |
| `-- [ENGINE_ARGS...]` | none | Forward any extra low-level flags directly to `build/bnk` (see Engine CLI below) |

| Environment | |
|---|---|
| `BNK_SLOTS=3`, `BNK_GPUS=all`, `BNK_SPLIT_LAYERS=` | Default slots, CUDA devices, and pipeline split layers |
| `BNK_KV8=1`, `BNK_KV_TYPE=f16\|q8\|fp8\|nvfp4\|bnkv\|bnkv3\|bnko\|bnkv6\|bnkv5` | K/V cache cell format (FP16 default; `q8` saves ~40–46% K/V VRAM; `bnkv*` saves 2.5–4.5×, `docs/BNKV.md`) |
| `BNK_CACHE_GIB=`, `BNK_CPU_THREADS=24` | Per-GPU VRAM expert cache budget (`8` or `7.5,10.5`) and CPU worker thread count |
| `BNK_CHONK_Q8=1`, `BNK_CHONK_CHUNK=1024` | NemoChonk: Q8 K/V/IK attention cache (dense `<2048` prefix stays FP16) and prefill chunk size |
| `BNK_CHONK_OFFLOAD=1`, `BNK_CHONK_PF_STAGE=16`, `BNK_CHONK_KV_RESERVE_MIB=1536`, `BNK_CHONK_PIN_HOST=1` | NemoChonk hybrid MXFP4 offload: force offload, prefill PCIe staging wave size (experts/buffer), KV headroom reserved when auto-sizing expert cache, page-locked host arena (`0` = unpinned) |
| `BNK_CHONK_SPLIT=`, `BNK_CHONK_MTP_GPU0=1`, `BNK_CHONK_RESERVE_MIB=` | NemoChonk: manual stage split block, place built-in MTP on GPU 0, override VRAM reserve |
| `BNK_PARK_GIB=24`, `BNK_PARK_DISK_GIB=32`, `BNK_SLICE_S=10` | Host RAM / disk budgets for parked conversations and turn time slice (`0` turns off) |
| `BNK_READ_SHARE=0.5` | While a prompt is read, other requests decode for this share of each chunk's time (`0`: reads block them) |
| `BNK_DRAFT_BATCH=0`, `BNK_LOOKAHEAD=0`, `BNK_PIPE_DECODE=0` | Disable batched drafting, single-slot 2-GPU lookahead, or two-lane pipelined decode |
| `BNK_LOG_LEVEL=quiet\|info\|debug` | Terminal output: `info` prints a line per request and a live status line |
| `BNK_VRAM_LOG=1`, `BNK_VMEM_LOG=1` | Log when the VRAM budget corrects itself against the driver / when the expert cache shrinks or grows |
| `BNK_THINK_GUARD=0`, `BNK_CONTENT_GUARD=0` | Turn the thinking-loop guard / answer-loop guard off |
| `BNK_VISION=0`, `BNK_IMAGE_MAX_TOKENS=4096`, `BNK_IMAGE_URLS=0` | Serve text only / largest image in tokens / refuse remote image URLs |
| `BNK_DRAFT_VOCAB=` | Draft over the whole vocabulary (e.g. for non-Latin scripts) |
| `BNK_MODELS`, `BNK_MTP` | Models folder (instead of Hugging Face cache) and default MTP layer (`bnk.env`) |
| `BNK_SERVER_API_KEY` | Require API keys, with this key accepted as an admin key (`docs/SECURITY.md`) |
| `BNK_FAST_READ=0`, `BNK_KEEP_CACHE=0/1` | Disable read-ahead / force expert files out of (`0`) or into (`1`) OS page cache (`docs/COLD-START.md`) |
| `BNK_MAX_BODY_MB=64` | Maximum HTTP request body size in MiB |
| `BNK_CPU_PIN=1`, `BNK_CPU_CHUNKS=3` | Pin CPU expert workers to cores / dynamic chunk count |
| `BNK_DS_ADAPT=4`, `BNK_DS_ADAPT_SWAPS=8`, `BNK_COUNTS_CAP=268435456` | DeepSeek adaptive exchange cadence / swaps and routing-counts sliding-window cap |
| `BNK_DS_SPARK_ROUND_MS=40`, `BNK_DS_SPARK_ROW_MS=10`, `BNK_DS_SPARK_PMIN=0` | DeepSeek DSpark drafter tuning (`docs/DSPARK.md`); `BNK_DS_SPARK_TRACE=1` traces drafts |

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
Anthropic `POST /v1/messages`, `GET /v1/models`. Thinking is on by default. `GET /v1/models` and `GET /api/stats`
dynamically advertise a `reasoning` object (`supported`, `can_disable`, `default`, `levels`, and optional numeric
`range`) matching the loaded model's chat template (Inkling 2: `none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`
or `0–99`; Mistral 5: `low`/`high`/`max`; Muse-Glimmer 1.5: `low`/`medium`/`high`/`xhigh`; DeepSeek-V4.1:
`none`/`low` (`50`)/`high` (`75`)/`max` (`100`) or `1–100`; Qwen4: `off`/`low`/`high`/`xhigh`; Qwen3.8:
`none`/`low`/`medium`/`xhigh`). Turn thinking off per request with `"chat_template_kwargs": {"enable_thinking": false}`,
or set a level with `reasoning_effort` (`none`/`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `on`, or a
number `1–100`), translated to the model's own levels. A config sets the defaults the same way, e.g.
`"chat_template_kwargs": {"reasoning_effort": "low"}` or `{"enable_thinking": false}`, and `--effort LEVEL` (or
`BNK_EFFORT`) at start sets the level over the config's (`./run.sh qwen4-384k --effort xhigh`: for clients that send
none, like pi with `"reasoning": false`); a request's own level or `enable_thinking` beats them
(`tests/test_thinking_default.py`, `tests/test_models_endpoint.py`). Requests may also set `draft` and `draft_min_p`.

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
build/bnk serve --model M --slots 2 --ctx 262144 --cache-gib 7.5,10.5 --kv8 1  # JSON-line server mode
build/bnk multi --model M --slots 3 --tokens-file a.csv,b.csv,c.csv --max-new 200 [--solo] [--pipe]
                                                                               # several conversations batched
build/bnk check --model M --tokens-file ids.csv --ref ref/prefix              # vs llama.cpp, layer by layer
build/bnk pdump --model M --tokens-file ids.csv --ref out.bin                 # process a prompt, write its logits
build/bnk score --model M --tokens-file items.txt --ref out                   # teacher-forced scoring, many items
```

Key `build/bnk` flags (all also usable via `./run.sh` directly or after `--`): `--model`, `--gpus 0,1,2|all`,
`--split L[,L...]`, `--tp 0|1`, `--ctx N`, `--slots N`, `--threads N`, `--cache-gib G[,G...]`, `--offload`,
`--vram-reserve-gib G`, `--kv8 0|1`, `--kv-type f16|q8|fp8|nvfp4|bnkv|bnkv3|bnko|bnkv6|bnkv5`, `--mtp PATH|builtin`, `--draft N`,
`--min-p F`, `--draft-vocab FILE`, `--counts FILE`, `--profile FILE`, `--adapt-every N`, `--adapt-swaps N`,
`--park-gib G`, `--park-min N`, `--park-dir DIR`, `--park-disk-gib G`, `--mmproj PATH`, `--ple-gguf PATH`,
`--cold-experts FILE`, `--lora PATH`, `--lora-scale F`, `--ablit PATH`, `--ablit-alpha F`, `--no-graphs`,
`--temp F`, `--top-k N`, `--top-p F`, `--sample-min-p F`, `--seed N`.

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

