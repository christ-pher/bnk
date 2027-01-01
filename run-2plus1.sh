#!/usr/bin/env bash
# Launch bnk + LLaDA3.0-Live in a 2+1 V100 split:
#   GPUs 0,1 -> any 2-GPU bnk model (Qwen4, Swift-Qwen4, Mistral 5 Nano, Inkling 2 Mini, Flash-Next, Muse, 27B)
#   GPU  2   -> inclusionAI/LLaDA3.0-Live full-duplex voice (GGUF / GGML CUDA) wired to bnk for task delegation
#
# Examples:
#   ./run-2plus1.sh                              # default: Qwen4 (qwen4-384k-ple16 if present, else qwen4-384k) + Voice
#   ./run-2plus1.sh qwen4-bnkv-896k-ple16        # Qwen4 2x896K bnkv + BF16 PLE on GPUs 0,1 + Voice on GPU 2
#   ./run-2plus1.sh nano                         # Mistral 5 Nano on GPUs 0,1 + Voice on GPU 2
#   ./run-2plus1.sh inkling                      # Inkling 2 Mini on GPUs 0,1 + Voice on GPU 2
#   ./run-2plus1.sh swift-ple16 --effort high    # Swift-Qwen4 on GPUs 0,1 + Voice on GPU 2
#   ./run-2plus1.sh iq3_s                        # Qwen3.8-Flash-Next IQ3_S on GPUs 0,1 + Voice on GPU 2
#
# Options (must appear before extra bnk flags, or anywhere with --flag value):
#   --llm-gpus 0,1       GPUs for bnk (default: 0,1)
#   --voice-gpu 2        dedicated GPU for LLaDA3.0-Live (default: 2)
#   --port 8080          bnk HTTP/API port (default: 8080)
#   --voice-port 18884   LLaDA3.0-Live Web UI port (default: 18884)
#   --voice-host 0.0.0.0 Web UI bind address (default: 0.0.0.0)
#   --voice-profile P    Thinker quant profile (default: Q8_0)
#   --talker-profile P   Talker profile: original | Q8_0 | Q5_0 | Q4_0 | Q4_0_MTP (default: original)
#   --delegation-effort  reasoning_effort for delegated voice tasks (default: low)
#   --no-delegation      keep LLaDA delegation in preview-only mode
#   --no-self-check      skip LLaDA 400 ms startup timing probe
#   --llm-only           start only the 2-GPU bnk model on GPUs 0,1 (leaves GPU 2 free)
#   --voice-only         start only LLaDA3.0-Live on GPU 2 (connects to existing bnk on --port)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$HERE/bnk.env" ]]; then
  while IFS='=' read -r k v; do
    [[ "$k" =~ ^BNK_[A-Z_]+$ && -z "${!k:-}" ]] && export "$k=${v//\"/}"
  done < "$HERE/bnk.env"
fi

LLM_GPUS="${BNK_LLM_GPUS:-0,1}"
VOICE_GPU="${BNK_VOICE_GPU:-2}"
BNK_PORT="${BNK_PORT:-8080}"
VOICE_PORT="${BNK_VOICE_PORT:-18884}"
VOICE_HOST="${BNK_VOICE_HOST:-0.0.0.0}"
VOICE_PROFILE="${BNK_VOICE_PROFILE:-Q8_0}"
TALKER_PROFILE="${BNK_VOICE_TALKER:-original}"
AUDIO_PROFILE="${BNK_VOICE_AUDIO:-original}"
DELEG_EFFORT="${BNK_VOICE_DELEGATION_EFFORT:-low}"
LLM_ONLY=0
VOICE_ONLY=0
VOICE_EXTRA=()
BNK_EXTRA=()
MODEL=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llm-gpus) LLM_GPUS="$2"; shift 2 ;;
    --voice-gpu) VOICE_GPU="$2"; shift 2 ;;
    --port) BNK_PORT="$2"; shift 2 ;;
    --voice-port) VOICE_PORT="$2"; shift 2 ;;
    --voice-host) VOICE_HOST="$2"; shift 2 ;;
    --voice-profile) VOICE_PROFILE="$2"; shift 2 ;;
    --talker-profile) TALKER_PROFILE="$2"; shift 2 ;;
    --audio-profile) AUDIO_PROFILE="$2"; shift 2 ;;
    --delegation-effort) DELEG_EFFORT="$2"; shift 2 ;;
    --no-delegation) VOICE_EXTRA+=(--no-delegation); shift ;;
    --no-self-check) VOICE_EXTRA+=(--no-self-check); shift ;;
    --public-origin) VOICE_EXTRA+=(--public-origin "$2"); shift 2 ;;
    --llm-only) LLM_ONLY=1; shift ;;
    --voice-only) VOICE_ONLY=1; shift ;;
    -h|--help) sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) BNK_EXTRA+=("$1"); shift ;;
    *)
      if [[ -z "$MODEL" ]]; then
        MODEL="$1"; shift
      else
        BNK_EXTRA+=("$1"); shift
      fi
      ;;
  esac
done

# Default to Qwen4 if no model was named (prefer user's local BF16 PLE 2x384K preset if present).
if [[ -z "$MODEL" && $VOICE_ONLY -eq 0 ]]; then
  if [[ -f "$HERE/configs/local/Qwen4-35B-A3B-UD-Q8_K_XL-384Kx2-PLE16.json" ]]; then
    MODEL="qwen4-384k-ple16"
  else
    MODEL="qwen4-384k"
  fi
fi

# Guard: reject configs that require 3 GPUs (e.g. ds-mxfp4-3gpu, *-3xV100*) so we never collide with GPU 2.
if [[ $VOICE_ONLY -eq 0 && "$MODEL" != *.gguf ]]; then
  "$HERE/.venv/bin/python" - "$HERE" "$MODEL" "$LLM_GPUS" "$VOICE_GPU" <<'EOF'
import json, subprocess, sys
from pathlib import Path

here, model, llm_gpus, voice_gpu = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
if voice_gpu in [g.strip() for g in llm_gpus.split(",")]:
    sys.exit(f"error: --voice-gpu {voice_gpu} overlaps --llm-gpus {llm_gpus}")

res = subprocess.run([str(here / ".venv/bin/python"), str(here / "tools/models.py"), "resolve", model],
                     capture_output=True, text=True)
if res.returncode not in (0, 2):
    sys.exit(res.stderr.strip() or f"unknown model: {model}")
name = res.stdout.split("\t", 1)[0].strip()

eff = subprocess.run([str(here / ".venv/bin/python"), str(here / "tools/models.py"), "effective", name],
                     capture_output=True, text=True)
if eff.returncode != 0:
    sys.exit(0)
cfg = json.loads(Path(eff.stdout.strip()).read_text())
eargs = cfg.get("engine_args") or []
gpus_spec = ""
for i, a in enumerate(eargs):
    if a == "--gpus" and i + 1 < len(eargs):
        gpus_spec = str(eargs[i + 1])
if "3xV100" in name or "ds-mxfp4" in model or len([g for g in gpus_spec.split(",") if g.strip()]) >= 3:
    hint = {
        "Qwen4": "qwen4-384k, qwen4-384k-ple16, qwen4-bnkv-896k-ple16, qwen4-196k",
        "Mistral-5-Nano": "nano, nano-uncensored, nano-bnkv, nano-q8",
        "Qwen3.8-Flash-Next": "iq3_s, ud-iq3_xxs, flash-q8",
        "DeepSeek": "not compatible with 2+1 split (requires all 3 V100s); pick Qwen4, Nano, Inkling, or Flash-Next",
    }
    msg = next((v for k, v in hint.items() if k in name), "use a 2-GPU config from ./models.sh list")
    sys.exit(f"error: '{name}' is a 3-GPU config and cannot share a 2+1 split with voice on GPU {voice_gpu}.\n"
             f"       Try a 2-GPU preset instead: {msg}")
EOF
fi

if (( VOICE_ONLY == 1 )); then
  exec "$HERE/voice.sh" \
    --gpu "$VOICE_GPU" \
    --host "$VOICE_HOST" \
    --port "$VOICE_PORT" \
    --profile "$VOICE_PROFILE" \
    --audio-profile "$AUDIO_PROFILE" \
    --talker-profile "$TALKER_PROFILE" \
    --bnk-url "http://127.0.0.1:$BNK_PORT" \
    --delegation-effort "$DELEG_EFFORT" \
    "${VOICE_EXTRA[@]}"
fi

if (( LLM_ONLY == 1 )); then
  echo "bnk 2+1 (LLM only): starting $MODEL on GPUs $LLM_GPUS (port $BNK_PORT; GPU $VOICE_GPU left free)"
  exec "$HERE/run.sh" "$MODEL" --gpus "$LLM_GPUS" --port "$BNK_PORT" "${BNK_EXTRA[@]}"
fi

CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/bnk"
mkdir -p "$CACHE"
LLM_LOG="$CACHE/2plus1-llm-$BNK_PORT.log"
VOICE_LOG="$CACHE/2plus1-voice-$VOICE_PORT.log"
LLM_PID=""
VOICE_PID=""

cleanup() {
  local rc=$?
  trap - INT TERM EXIT
  echo
  echo "stopping 2+1 split ..."
  [[ -n "$VOICE_PID" ]] && kill "$VOICE_PID" 2>/dev/null || true
  [[ -n "$LLM_PID" ]] && kill "$LLM_PID" 2>/dev/null || true
  wait "$VOICE_PID" 2>/dev/null || true
  wait "$LLM_PID" 2>/dev/null || true
  exit "$rc"
}
trap cleanup INT TERM EXIT

echo "=== bnk 2+1 GPU split ==="
echo "  LLM   (GPUs $LLM_GPUS): $MODEL -> http://0.0.0.0:$BNK_PORT (log: $LLM_LOG)"
echo "  Voice (GPU  $VOICE_GPU): LLaDA3.0-Live ($VOICE_PROFILE / $TALKER_PROFILE) -> http://$VOICE_HOST:$VOICE_PORT (log: $VOICE_LOG)"
echo

"$HERE/run.sh" "$MODEL" --gpus "$LLM_GPUS" --port "$BNK_PORT" "${BNK_EXTRA[@]}" >"$LLM_LOG" 2>&1 &
LLM_PID=$!

echo "waiting for bnk ($MODEL) on GPUs $LLM_GPUS ..."
for i in $(seq 300); do
  if curl -sf "http://127.0.0.1:$BNK_PORT/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$LLM_PID" 2>/dev/null; then
    echo "error: bnk exited before becoming ready. Last 30 lines of $LLM_LOG:" >&2
    tail -n 30 "$LLM_LOG" >&2
    exit 1
  fi
  (( i % 10 == 0 )) && echo "  loading $MODEL ... (${i}s)"
  sleep 1
done
if ! curl -sf "http://127.0.0.1:$BNK_PORT/health" >/dev/null 2>&1; then
  echo "error: timed out waiting for bnk on port $BNK_PORT (see $LLM_LOG)" >&2
  exit 1
fi
echo "bnk is ready on http://127.0.0.1:$BNK_PORT"

"$HERE/voice.sh" \
  --gpu "$VOICE_GPU" \
  --host "$VOICE_HOST" \
  --port "$VOICE_PORT" \
  --profile "$VOICE_PROFILE" \
  --audio-profile "$AUDIO_PROFILE" \
  --talker-profile "$TALKER_PROFILE" \
  --bnk-url "http://127.0.0.1:$BNK_PORT" \
  --delegation-effort "$DELEG_EFFORT" \
  "${VOICE_EXTRA[@]}" >"$VOICE_LOG" 2>&1 &
VOICE_PID=$!

echo "waiting for LLaDA3.0-Live on GPU $VOICE_GPU ..."
for i in $(seq 180); do
  if curl -sf "http://127.0.0.1:$VOICE_PORT/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$VOICE_PID" 2>/dev/null; then
    echo "error: voice server exited before becoming ready. Last 30 lines of $VOICE_LOG:" >&2
    tail -n 30 "$VOICE_LOG" >&2
    exit 1
  fi
  (( i % 10 == 0 )) && echo "  loading LLaDA3.0-Live ... (${i}s)"
  sleep 1
done

IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo
echo "=== 2+1 split running (Ctrl-C stops both) ==="
echo "  bnk dashboard & API:  http://${IP:-127.0.0.1}:$BNK_PORT   (/v1 for OpenAI)"
echo "  LLaDA3.0-Live voice:  http://${IP:-127.0.0.1}:$VOICE_PORT"
echo "  Browser mic over SSH: ssh -L $VOICE_PORT:127.0.0.1:$VOICE_PORT <user>@${IP:-<host>}  -> open http://127.0.0.1:$VOICE_PORT/"
echo "  Logs:                 $LLM_LOG  |  $VOICE_LOG"
echo

# Stream both logs until either process exits.
tail -f "$LLM_LOG" "$VOICE_LOG" &
TAIL_PID=$!
wait -n "$LLM_PID" "$VOICE_PID" || true
kill "$TAIL_PID" 2>/dev/null || true
