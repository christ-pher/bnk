# 2+1 GPU Split: `bnk` (GPUs 0,1) + `LLaDA3.0-Live` Voice (GPU 2)

Runs any 2-GPU `bnk` model (**Qwen4-35B-A3B**, **Swift-Qwen4**, **Mistral 5 Nano**, **Inkling 2 Mini**,
**Qwen3.8-Flash-Next**, **Muse-Glimmer-1.5**, **Qwen3.8-27B**) on **GPUs `0,1`** alongside
[inclusionAI/LLaDA3.0-Live](https://huggingface.co/inclusionAI/LLaDA3.0-Live) (GGUF / native GGML CUDA `sm_70`)
on **GPU `2`** — with full-duplex speech-to-speech on GPU 2 and automatic background task delegation wired
directly to your local `bnk` server on GPUs `0,1`.

## Layout on 3× V100 32 GB

| GPUs | Service | Default Port | Memory |
|---|---|---:|---|
| **GPUs `0,1`** (64 GB) | `bnk` (`qwen4-384k-ple16`, `qwen4-bnkv-896k-ple16`, `nano`, `inkling`, `swift-ple16`, `iq3_s`, ...) | `8080` | 100% VRAM-resident MoE/dense weights + KV; minimal CPU load |
| **GPU `2`** (32 GB) | `LLaDA3.0-Live` (`Q8_0` Thinker 8.4 GB + `original` Audio 1.3 GB + `original` Talker 5.0 GB) | `18884` | ~15 GB weights + working buffers (~15+ GB headroom on GPU 2) |

Because `bnk` runs strictly on `--gpus 0,1` and `LLaDA3.0-Live` runs under `CUDA_VISIBLE_DEVICES=2`, there is
zero GPU/PCIe contention between the two stacks and ~180–200 GB of RAM remains free.

## One-time setup

`./setup-voice.sh` clones `inclusionAI/LLaDA3.0-Live` + pinned `llama.cpp` (`cf8334daa`), builds `liblive.so`
for Volta (`sm_70`, CUDA 12.8), runs GGML self-tests, and downloads the GGUF weights into
`$BNK_MODELS/LLaDA3.0-Live-GGUF` (on NVMe, keeping the OS root disk clean):

```bash
./setup-voice.sh            # Q8_0 Thinker + original Audio + original & Q8_0 Talker (recommended on 32 GB V100)
./setup-voice.sh --compact  # Q4_K_M Thinker + original Audio + Q5_0 Talker (~9.4 GB)
```

## Quick start (2+1 split)

```bash
# Default: Qwen4 (qwen4-384k-ple16 if present in configs/local/, else qwen4-384k) on GPUs 0,1 + Voice on GPU 2
./run-2plus1.sh

# Qwen4 with 2x896K bnkv + BF16 PLE on GPUs 0,1 + Voice on GPU 2
./run-2plus1.sh qwen4-bnkv-896k-ple16

# Other smaller MoE / 2-GPU models
./run-2plus1.sh swift-ple16
./run-2plus1.sh nano
./run-2plus1.sh nano-uncensored
./run-2plus1.sh nano-bnkv
./run-2plus1.sh inkling
./run-2plus1.sh inkling-split
./run-2plus1.sh iq3_s
./run-2plus1.sh muse
```

Extra `bnk` flags (e.g. `--effort high`, `--slots 2`, `--ctx 262144`) forward straight to `./run.sh`:

```bash
./run-2plus1.sh qwen4-384k-ple16 --effort high --talker-profile Q8_0
```

`run-2plus1.sh` automatically guards against 3-GPU-only configs (`ds-mxfp4-3gpu`, `*-3xV100*`) so GPU 2 is never
double-booked.

### Running each side independently

```bash
# Start only the 2-GPU LLM on GPUs 0,1 (leaving GPU 2 free)
./run-2plus1.sh qwen4-384k-ple16 --llm-only

# Start only the voice server on GPU 2 (auto-detects bnk on http://127.0.0.1:8080)
./voice.sh
# Or test GPU 2 real-time 400 ms timing budget before a call:
./voice.sh --self-check
```

## Browser microphone access

Browsers only grant `navigator.mediaDevices.getUserMedia` (microphone capture) on **HTTPS** or **`localhost`**.
When opening the voice UI from another machine, either put it behind HTTPS (e.g. Cloudflare Tunnel / Tailscale
Serve, passing `--public-origin voice.example.com`) or forward port `18884` over SSH:

```bash
ssh -L 18884:127.0.0.1:18884 <user>@<server>
```

Then open `http://127.0.0.1:18884/` in your browser.

## Live task delegation (`LLaDA3.0-Live` → `bnk`)

`tools/voice_bridge.py` wraps LLaDA3.0-Live's native GGML runtime and browser UI (without modifying the upstream
clone):
- Polls `GET <BNK_URL>/v1/models` so the Voice UI shows the active `bnk` model (e.g. `Qwen4-35B-A3B`,
  `Mistral-5-Nano`, `Inkling-2-Mini`) as an active delegation worker (`worker_ready: true`,
  `automatic_delegation: true`).
- When LLaDA emits `<delegation>...</delegation>`, the bridge runs the request asynchronously against
  `POST <BNK_URL>/v1/chat/completions` (default `--delegation-effort low` for snappy voice turnaround), updates
  the UI task card, and injects the completed result into the next 400 ms duplex step so LLaDA speaks the answer
  back to you without blocking listening or interruptions.
- Pass `--no-delegation` to keep delegations in preview-only mode, or `./voice.sh --upstream --web` to run
  upstream `gguf/run.py` directly.

For building an application client or handing off integration specs to another coding agent, see
**[`docs/VOICE-INTEGRATION-GUIDE.md`](VOICE-INTEGRATION-GUIDE.md)** (complete HTTP/WebSocket wire protocol,
16 kHz / 24 kHz audio framing, mandatory `playback` acknowledgments, and custom app delegation hooks).

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `BNK_LLM_GPUS` | `0,1` | GPUs passed to `bnk` by `run-2plus1.sh` |
| `BNK_VOICE_GPU` | `2` | Dedicated GPU pinned via `CUDA_VISIBLE_DEVICES` for `LLaDA3.0-Live` |
| `BNK_VOICE_PORT` | `18884` | Voice Web UI / WebSocket port |
| `BNK_VOICE_HOST` | `0.0.0.0` | Voice Web UI bind host |
| `BNK_VOICE_PROFILE` | `Q8_0` | Thinker GGUF profile (`Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, ...) |
| `BNK_VOICE_TALKER` | `original` | Talker profile (`original`, `Q8_0`, `Q5_0`, `Q4_0`, `Q4_0_MTP`) |
| `BNK_VOICE_AUDIO` | `original` | Audio encoder profile (`original`, `Q8_0`) |
| `BNK_VOICE_THREADS` | `6` | CPU threads for LLaDA audio framing / GGML host ops |
| `BNK_VOICE_DELEGATION_EFFORT` | `low` | `reasoning_effort` sent to `bnk` for delegated voice tasks |
| `BNK_VOICE_DIR` | `$BNK_MODELS/voice-runtime` | Location of `LLaDA3.0-Live`, `llama.cpp-live`, and `.venv-gguf` |
| `BNK_VOICE_MODELS` | `$BNK_MODELS/LLaDA3.0-Live-GGUF` | Location of downloaded GGUF weights |
