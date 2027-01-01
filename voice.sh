#!/usr/bin/env bash
# Launch inclusionAI/LLaDA3.0-Live (GGUF / GGML CUDA) on one dedicated V100 (default: GPU 2).
#
#   ./voice.sh                                      # GPU 2, Q8_0 Thinker + original Audio/Talker, port 18884, bnk delegation on
#   ./voice.sh --self-check                         # run the 400 ms real-time timing probe on GPU 2 and exit
#   ./voice.sh --gpu 2 --port 18884 --bnk-url http://127.0.0.1:8080
#   ./voice.sh --talker-profile Q8_0                # faster Q8_0 Talker (3.36 GB vs 4.97 GB original)
#   ./voice.sh --upstream --web                     # bypass bnk bridge and run upstream gguf/run.py directly
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$HERE/bnk.env" ]]; then
  while IFS='=' read -r k v; do
    [[ "$k" =~ ^BNK_[A-Z_]+$ && -z "${!k:-}" ]] && export "$k=${v//\"/}"
  done < "$HERE/bnk.env"
fi

BASE_DIR="${BNK_MODELS:-${XDG_CACHE_HOME:-$HOME/.cache}/bnk}"
VOICE_DIR="${BNK_VOICE_DIR:-$BASE_DIR/voice-runtime}"
VOICE_MODELS="${BNK_VOICE_MODELS:-$BASE_DIR/LLaDA3.0-Live-GGUF}"
REPO="$VOICE_DIR/LLaDA3.0-Live"
LLAMA="$VOICE_DIR/llama.cpp-live"
VENV="$VOICE_DIR/.venv-gguf"

GPU="${BNK_VOICE_GPU:-2}"
HOST="${BNK_VOICE_HOST:-0.0.0.0}"
PORT="${BNK_VOICE_PORT:-18884}"
PROFILE="${BNK_VOICE_PROFILE:-Q8_0}"
TALKER="${BNK_VOICE_TALKER:-original}"
AUDIO="${BNK_VOICE_AUDIO:-original}"
THREADS="${BNK_VOICE_THREADS:-6}"
BNK_URL="${BNK_URL:-http://127.0.0.1:8080}"
UPSTREAM=0
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --talker-profile) TALKER="$2"; shift 2 ;;
    --audio-profile) AUDIO="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --bnk-url) BNK_URL="$2"; shift 2 ;;
    --upstream) UPSTREAM=1; shift ;;
    -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

if [[ ! -x "$VENV/bin/python" || ! -f "$REPO/gguf/liblive.so" ]]; then
  echo "LLaDA3.0-Live runtime not built yet. Run: ./setup-voice.sh" >&2
  exit 1
fi
if [[ ! -f "$VOICE_MODELS/LLaDA3.0-Live-Thinker-$PROFILE.gguf" ]]; then
  echo "Thinker weights missing: $VOICE_MODELS/LLaDA3.0-Live-Thinker-$PROFILE.gguf" >&2
  echo "Run ./setup-voice.sh (or pass --profile Q4_K_M if you used --compact)." >&2
  exit 1
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$LLAMA:$LLAMA/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1

if (( UPSTREAM == 1 )); then
  cd "$REPO"
  exec "$VENV/bin/python" "$REPO/gguf/run.py" \
    --model-root "$VOICE_MODELS" \
    --profile "$PROFILE" \
    --audio-profile "$AUDIO" \
    --talker-profile "$TALKER" \
    --threads "$THREADS" \
    --port "$PORT" \
    "${EXTRA[@]}"
fi

exec "$VENV/bin/python" "$HERE/tools/voice_bridge.py" \
  --voice-repo "$REPO" \
  --llama-cpp "$LLAMA" \
  --model-root "$VOICE_MODELS" \
  --profile "$PROFILE" \
  --audio-profile "$AUDIO" \
  --talker-profile "$TALKER" \
  --threads "$THREADS" \
  --host "$HOST" \
  --port "$PORT" \
  --bnk-url "$BNK_URL" \
  "${EXTRA[@]}"
