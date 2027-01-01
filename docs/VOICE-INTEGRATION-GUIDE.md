# Voice + LLM Integration Guide (for Coding Agents)

> **Purpose:** Hand this document directly to a coding agent building or extending an application that integrates
> with this host's **2+1 GPU split** (`bnk` LLM server on GPUs `0,1` + `LLaDA3.0-Live` full-duplex voice server on
> GPU `2`). Everything below reflects the exact live wire protocol, constraints, and gotchas verified on this stack.

---

## 1. Architecture & Endpoints

This server runs two cooperating services on one machine with strict GPU isolation:

| Service | GPUs | Default Base URL | Protocol | Role |
|---|---|---|---|---|
| **bnk LLM server** | `0,1` | `http://<host>:8080` | OpenAI `/v1/chat/completions`, `/v1/responses`, `/v1/models`; Anthropic `/v1/messages` | High-intelligence text/code/vision/tool LLM (e.g. `Qwen4-35B-A3B` 2×384K, `Mistral-5-Nano`, `Inkling-2-Mini`, `Swift-Qwen4`) |
| **LLaDA3.0-Live Voice Bridge** (`tools/voice_bridge.py`) | `2` | `http://<host>:18884` | HTTP (`GET /health`, `GET /api/status`, built-in UI `/`) + **WebSocket** (`WS /api/conversation`) | Real-time full-duplex speech-to-speech (listens while speaking, supports barge-in/interruptions, 24 kHz streaming speech, and delegates hard tasks to `bnk`) |

### How full-duplex voice + delegation work together
1. Your app opens a WebSocket to `ws://<host>:18884/api/conversation` (or proxies `/api/conversation` & `/api/status` through your app's own HTTPS backend — **strongly recommended** for browser mic permissions and origin safety).
2. Every **400 ms**, your client sends one binary frame of **16 kHz mono float32 little-endian PCM** (`6,400` samples = `25,600` bytes).
3. On GPU 2, LLaDA3.0-Live encodes the audio, decides its turn state (`listen`, `silence`, `response`, or `backchannel`), streams text + **24 kHz mono float32 PCM** audio packets (`80 ms` = `1,920` samples each) back over the same WebSocket.
4. When the user speaks over the assistant (barge-in), LLaDA detects `state: "listen"` and immediately sends `cancel_audio` with an incremented `epoch` so your client stops playback immediately.
5. **Background delegation to `bnk`:** When LLaDA emits `<delegation>...</delegation>` (for deep analysis, coding, multi-constraint planning, etc.), `voice_bridge.py`:
   - Emits a `task` event (`status: "running"`) to your WebSocket client.
   - Calls `POST http://127.0.0.1:8080/v1/chat/completions` on the loaded `bnk` model (GPUs `0,1`) asynchronously without blocking audio listening.
   - Emits `task` (`status: "completed"`, with `result` and `foreground_summary`) to your WebSocket client **and** injects the summary into LLaDA's next 400 ms step so LLaDA speaks the answer aloud.

---

## 2. HTTP Endpoints (Voice Bridge `:18884`)

### `GET /health`
```json
{"ok": true, "busy": false}
```
Note: the GGUF runtime serves **one active call at a time** (`busy: true` while a WebSocket session is open; a second connection receives `{"type": "error", "message": "Another call is already active"}`).

### `GET /api/status`
Returns server capabilities, default system prompts, and live `bnk` delegation models:
```json
{
  "frontend": "LLaDA3 Live · GGUF · Q8_0 / original / original",
  "tts": "LLaDA-Live Talker (MTP) · GGML",
  "chunk_ms": [400],
  "playback_lead_ms": 400,
  "worker_ready": true,
  "automatic_delegation": true,
  "backend_models": ["Qwen4-35B-A3B"],
  "default_model": "Qwen4-35B-A3B",
  "bnk_url": "http://127.0.0.1:8080",
  "silence_gate_default": true,
  "silence_threshold_range_db": [-80, -20],
  "input_settings_default": {
    "silence_gate": true,
    "silence_threshold_db": -60,
    "silence_auto": true,
    "silence_auto_min_db": -30
  },
  "supports_custom_system_prompt": true,
  "default_system_prompt": {"text": "..."},
  "system_prompt_presets": {"delegate": "...", "para": "...", "gui": "..."},
  "ready": true
}
```

### `GET /v1/models` (on `bnk` `:8080`)
Your app can also inspect the active LLM's context window and native reasoning levels directly:
```json
{
  "data": [{
    "id": "Qwen4-35B-A3B",
    "context_length": 393216,
    "reasoning": {
      "supported": true,
      "can_disable": true,
      "default": "high",
      "levels": [
        {"id": "off", "label": "Off"},
        {"id": "low", "label": "Low"},
        {"id": "high", "label": "High"},
        {"id": "xhigh", "label": "XHigh"}
      ]
    }
  }]
}
```

---

## 3. WebSocket Protocol (`WS /api/conversation`)

### Step A — Handshake (`start` → `ready`)
Immediately after `ws.onopen`, the client **must** send a JSON `start` message (server timeout: 10 seconds):

```json
{
  "type": "start",
  "chunk_ms": 400,
  "delegation_mode": "execute",
  "backend_model": "Qwen4-35B-A3B",
  "system_prompt": "",
  "silence_gate": true,
  "silence_threshold_db": -60,
  "silence_auto": true,
  "silence_auto_min_db": -30
}
```

- `chunk_ms`: **must be `400`**.
- `delegation_mode`: `"execute"` (run delegations on `bnk`), `"preview"` (emit preview `task` events only), or `"disabled"`.
- `backend_model`: optional; one of `backend_models` from `/api/status` (defaults to `default_model`).
- `system_prompt`: optional custom system prompt string; empty/omitted uses the model's default full-duplex prompt.
  - **Tip for English apps:** The default prompt in `config.json` is Chinese. Pass an English system prompt if you want English-first responses, e.g. telling LLaDA to speak concisely in plain spoken English without markdown, and to emit `<delegation>...</delegation>` after a short spoken acknowledgment whenever a request requires deeper reasoning, coding, or backend work.

Server responds with `ready` once the system prompt is prefilled:
```json
{
  "type": "ready",
  "session_id": "a1b2c3...",
  "chunk_ms": 400,
  "sample_rate": 16000,
  "delegation_mode": "execute",
  "backend_model": "Qwen4-35B-A3B",
  "preview_only": false,
  "playback_lead_ms": 400,
  "input_settings": { ... },
  "system_prefill_ms": 180.4,
  "system_prompt": { "text": "...", "source": "default", "prefix_tokens": 115 }
}
```
Do **not** send binary audio frames until `ready` is received.

### Step B — Client → Server Messages

1. **Binary Audio Frame** (every 400 ms):
   - Raw `Float32Array` buffer, little-endian (`<f4`), mono, **16,000 Hz**, **6,400 samples** (`25,600` bytes).
   - Values must be finite (`[-1.0, 1.0]`).
   - Shortcut for a silent frame (e.g., when muted): send a 1-byte binary frame `new Uint8Array([0])` (`b"\x00"`), which the server expands to 6,400 zeros.

2. **Playback Acknowledgment** (**CRITICAL — DO NOT SKIP!**):
   ```json
   {
     "type": "playback",
     "speech_id": "<from audio_packet>",
     "epoch": 0,
     "played_samples": 1920
   }
   ```
   **Why this is mandatory:** The server enforces a `400 ms` `PlaybackWindow` lead (`5` packets of `80 ms` = `9,600` samples ahead of `played_samples`). If your client does not send `playback` acknowledgments as each `AudioBufferSourceNode` finishes playing (`onended`), the server will **pause sending further audio packets** until acknowledged!

3. **Manual Interrupt (Barge-In button):**
   ```json
   {"type": "interrupt"}
   ```

4. **Update Silence Gate Live:**
   ```json
   {
     "type": "input_settings",
     "silence_gate": true,
     "silence_threshold_db": -60,
     "silence_auto": true,
     "silence_auto_min_db": -30
   }
   ```

5. **Keepalive / End Call:**
   ```json
   {"type": "ping"}
   {"type": "stop"}
   ```

### Step C — Server → Client Events

| `type` | Key fields | How your app should handle it |
|---|---|---|
| `accepted` | `seq`, RMS/gate stats | Confirms upstream 400 ms audio frame `seq` was queued (use for mic VU meter) |
| `chunk` | `seq`, `state` (`listen`/`silence`/`response`/`backchannel`), `attributes`, `delegations`, `turn_eos`, `latency_ms` | Per-tick model state; good for live status indicator ("Listening...", "Speaking...") |
| `text` | `text`, `audio_seq`, `state`, `turn_eos` | Streaming assistant caption fragment; append to current bubble until `turn_eos: true` |
| `speech_started` | `speech_id`, `epoch` | New TTS utterance started |
| `audio_packet` | `packet`: `{type: "audio", speech_id, epoch, sample_rate: 24000, samples, audio_samples_end, pcm_f32_base64}` or `{type: "done", speech_id, epoch}` | Decode base64 → `Float32Array` (LE), schedule contiguously on Web Audio API at `24000 Hz`, and send `{"type": "playback", ...}` in `node.onended` |
| `speech_finished` | `speech_id`, `epoch` | TTS utterance finished |
| `cancel_audio` | `epoch`, `reason` (`"model_listen"` or `"manual"`) | **Immediately stop & disconnect all queued `AudioBufferSourceNode`s**, reset `playAt = 0`, and store `currentEpoch = event.epoch`; drop any stale `audio_packet` with `packet.epoch < currentEpoch` |
| `task` | `task`: `{task_id, revision, status, goal, backend_model, message, foreground_summary?, result?}` | `status` is `"running"`, `"completed"`, `"failed"`, or `"preview"`. Render a live task card showing the delegated `bnk` (Qwen4/etc.) result |
| `error` | `message` | Surface error to user and close/reset call state |

---

## 4. Reference Browser Audio Implementation Notes

### 1. HTTPS / `localhost` Requirement (Browser Security)
Browsers block `navigator.mediaDevices.getUserMedia({ audio: true })` on plain HTTP unless the origin is `http://localhost` or `http://127.0.0.1`.
- **Production / LAN app:** Serve your app over **HTTPS** and reverse-proxy `/voice/api/conversation` (WebSocket) and `/voice/api/status` to `http://127.0.0.1:18884` (or pass `--public-origin your-app.example.com` to `run-2plus1.sh` / `voice.sh` if connecting directly).
- **Local dev:** Tunnel via `ssh -L 18884:127.0.0.1:18884 <user>@<host>` and point your dev app at `http://127.0.0.1:18884`.

### 2. Microphone Capture (16 kHz Resampling + Echo Cancellation)
Enable browser acoustic echo cancellation so the assistant's own speaker output doesn't constantly trigger `model_listen` barge-in:
```js
const stream = await navigator.mediaDevices.getUserMedia({
  audio: {
    channelCount: 1,
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
  },
});
```
Use an `AudioWorkletNode` (see `/mnt/pve/nvme/models/bnk/voice-runtime/LLaDA3.0-Live/web/static/audio-worklet.js` for the exact 67-line reference processor) that linearly resamples from `AudioContext.sampleRate` (usually 48 kHz) down to **16,000 Hz**, buffers **6,400 float32 samples**, and posts the `ArrayBuffer` every 400 ms directly to `ws.send(buffer)`.

### 3. Contiguous 24 kHz Playback + Mandatory Acks
```js
let currentEpoch = 0;
let playAt = 0;
const activeNodes = new Set();

function cancelAudio(newEpoch) {
  currentEpoch = Math.max(currentEpoch, newEpoch);
  for (const node of activeNodes) {
    try { node.stop(); node.disconnect(); } catch {}
  }
  activeNodes.clear();
  playAt = 0;
}

function handleAudioPacket(packet, audioCtx, ws) {
  if (packet.epoch < currentEpoch) return;
  if (packet.epoch > currentEpoch) cancelAudio(packet.epoch);
  if (packet.type !== "audio") return;

  const raw = atob(packet.pcm_f32_base64);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  const pcm = new Float32Array(bytes.buffer);

  const buf = audioCtx.createBuffer(1, pcm.length, packet.sample_rate); // 24000 Hz
  buf.copyToChannel(pcm, 0);
  const node = audioCtx.createBufferSource();
  node.buffer = buf;
  node.connect(audioCtx.destination);

  const now = audioCtx.currentTime;
  const start = playAt > now ? playAt : now + 0.15;
  playAt = start + buf.duration;
  activeNodes.add(node);

  const segEpoch = packet.epoch;
  node.onended = () => {
    activeNodes.delete(node);
    if (segEpoch === currentEpoch && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({
        type: "playback",
        speech_id: packet.speech_id,
        epoch: segEpoch,
        played_samples: packet.audio_samples_end,
      }));
    }
  };
  node.start(start);
}
```

### 4. Host / Origin Guard on the Voice Bridge
`tools/voice_bridge.py` validates `Host` and WebSocket `Origin`:
- `localhost`, `127.0.0.1`, private LAN IPs (`10.x`, `172.16-31.x`, `192.168.x`), Tailscale CGNAT IPs (`100.64.0.0/10`), `.local`, and `.ts.net` (Tailscale) are allowed automatically when bound to `0.0.0.0`.
- Native clients (e.g. iOS `URLSessionWebSocketTask`, Python/Node backend proxies) that omit the `Origin` header are accepted automatically.
- For any custom domain (e.g. behind Cloudflare Tunnel / Nginx / Caddy), either pass `--public-origin voice.mydomain.com` to `run-2plus1.sh` / `voice.sh`, OR have your app's reverse proxy rewrite `Host: 127.0.0.1:18884` and `Origin: http://127.0.0.1:18884`.

### 5. Native iOS App + Agent VM Topology (Recommended)
For an iOS app whose agent backend runs on a VM in the same LAN (`10.0.75.0/24`) or Tailscale tailnet:
- **Network reachability on this host:** Both services bind to `0.0.0.0` (LAN **`10.0.75.254`**, Tailscale **`100.67.0.21`**):
  - `bnk` LLM API: `http://10.0.75.254:8080/v1` (or `http://100.67.0.21:8080/v1`)
  - Voice Bridge: `http://10.0.75.254:18884` / `ws://10.0.75.254:18884/api/conversation` (or `100.67.0.21:18884`)
- **Recommended architecture (iOS → Agent VM → GPU host):**
  - Have the iOS app connect over **WSS/HTTPS** to your existing Agent VM (which already handles auth, TLS, and tool access for your iOS app), and have the Agent VM proxy the WebSocket to `ws://10.0.75.254:18884/api/conversation` (using `"delegation_mode": "preview"` if your VM agents should execute delegated tasks with your own tools and send `inject_task_result` back into the call, or `"delegation_mode": "execute"` to let `voice_bridge.py` call `bnk` directly).
  - **Direct from iOS (LAN/Tailscale):** Native iOS (`AVAudioEngine` + `URLSessionWebSocketTask`) does **not** have the browser HTTPS-only mic restriction—just allow local networking / ATS exception for `ws://10.0.75.254:18884` (or expose over Tailscale Serve `wss://<host>.ts.net` for clean TLS).
  - **iOS audio setup (`AVAudioSession`):** Use `.playAndRecord` with mode **`.voiceChat`** (enables hardware acoustic echo cancellation so speaker playback doesn't trigger false `model_listen` barge-in!), capture/resample to **16 kHz mono Float32** (`6,400` samples = `25,600` bytes every 400 ms), and schedule incoming **24 kHz mono Float32** `AVAudioPCMBuffer`s on an `AVAudioPlayerNode`, sending `{"type": "playback", ...}` in each buffer's `.dataPlayedBack` completion callback.

---

## 5. Integrating Your App's Own Tools / Context

Two clean patterns for wiring your app to this stack:

1. **Simple (Built-in Delegation):** Connect your app's frontend directly (or via WebSocket proxy) to `:18884/api/conversation` with `"delegation_mode": "execute"`. LLaDA3.0-Live handles real-time full-duplex speech on GPU 2 and automatically delegates heavy questions to `bnk` (`Qwen4-35B-A3B` / `Mistral-5-Nano` / `Inkling-2-Mini`) on GPUs `0,1`, speaking the answer back automatically.
2. **App-Managed Agentic Delegation (Custom Tools / RAG / Database):**
   - Pass `"delegation_mode": "preview"` in `start` so `voice_bridge.py` emits `{"type": "task", "task": {"status": "preview", "goal": "..."}}` **without** executing it on `bnk`.
   - Your app receives `goal`, runs your own agent/tool pipeline against `bnk` (`http://<host>:8080/v1/chat/completions` or `/v1/responses`), and displays rich UI results (or uses `bnk` directly for text chat alongside voice).
   - To have LLaDA speak your custom app's result back into the live call, send the built-in client JSON message over the same WebSocket:
     ```json
     {
       "type": "inject_task_result",
       "task_id": "<task_id from preview event>",
       "goal": "<original goal>",
       "result": "Concise plain-text result for LLaDA to speak aloud.",
       "status": "completed",
       "backend_model": "my-app-agent"
     }
     ```
     `voice_bridge.py` strips any special ChatML/audio tokens, updates the UI task card, and injects the result into LLaDA's next 400 ms tick.

---

## 6. Operational Limits & Gotchas Checklist for the Agent

- **Single caller at a time** on `:18884` (`GET /api/status` → `ready: false` while a call is active). Show a clear "Voice busy" state if another tab/user is connected.
- **8,192-token voice context limit:** A continuous call consumes ~6–15 tokens per 400 ms tick (~15–35 tokens/sec). Very long continuous calls (5–10+ minutes) can approach `--context 8192`; handle `error` gracefully by offering a one-click reconnect/new call (or start `voice.sh` with `--context 16384`).
- **Context budget on `bnk` (`:8080`):** `qwen4-384k-ple16` runs **2 concurrent slots × 393,216 tokens** on GPUs `0,1`, so your app's regular chat/agent requests and LLaDA's delegated requests can run in parallel without queueing behind each other.
- **AudioContext autoplay policy:** Create/resume `AudioContext` inside a user click gesture ("Start Call" button) so browser autoplay restrictions never stall playback.
- **Verify end-to-end without a mic:** `tools/voice_bridge.py` runs a 400 ms real-time self-check at startup (`156 ms` P50 on V100 GPU 2), and `bnk` has standard `GET /health` + `GET /v1/models`.
