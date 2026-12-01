#!/usr/bin/env bash
# From a fresh clone to a running server and a first answer, in one command.
#
#   ./quickstart.sh                 pick the model for this machine, set everything up, start it, ask it something
#   ./quickstart.sh iq3_s           a model of your choice (./models.sh list shows them)
#   ./quickstart.sh --port 8081     another port; --yes answers every question with yes
#
# Which model: two or more 32 GB V100s -> inkling (Inkling 2 Mini, 21 GB: its drafter and vision encoder are part of
# the download); one V100 and 64 GB+ of RAM -> iq3_s (Qwen3.8-Flash-Next IQ3_S, 84 GB, plus its MTP draft layer).
# It runs ./setup.sh (which asks before installing anything), downloads the model, starts ./run.sh in the
# background, waits until it answers, and sends a test request. The server keeps running afterwards.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

MODEL=""; PORT=8080; YES=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --yes|-y) YES=(--yes); shift ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown option: $1 (see --help)"; exit 1 ;;
    *) MODEL="$1"; shift ;;
  esac
done

bold() { printf '\033[1m%s\033[0m\n' "$*"; }
die()  { printf '\033[31m✗\033[0m %s\n' "$*"; exit 1; }

# ---------------------------------------------------------------------------------------------- the model for this box
if [[ -z "$MODEL" ]]; then
  if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    NGPU=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk '$1 >= 30000' | wc -l)
  else
    NGPU=0   # no driver yet: setup.sh installs it; the model is picked on the run after the reboot
  fi
  RAM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 ))
  if (( NGPU >= 2 )); then MODEL=inkling
  elif (( NGPU == 1 && RAM_GB >= 60 )); then MODEL=iq3_s
  elif (( NGPU == 1 )); then die "one V100 needs 64 GB of RAM or more for iq3_s (this machine has ${RAM_GB} GB)"
  else MODEL=""; fi
fi
[[ -n "$MODEL" ]] && bold "Model: $MODEL" || bold "No working NVIDIA driver yet: setting that up first"

# ---------------------------------------------------------------------------------------------- setup and download
SETUP=("${YES[@]}")
if [[ -n "$MODEL" ]]; then
  SETUP+=(--download "$MODEL")
  # the Flash-Next models draft with bnk's own MTP layer, built once from the official checkpoint (~5 GB)
  case "$MODEL" in
    iq3_s|ud-iq3_xxs|flash-q8|Qwen3.8-Flash-Next-*)
      MTP_FILE="$(sed -n 's/^BNK_MTP="\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' bnk.env 2>/dev/null | tail -1 || true)"
      [[ -f "${MTP_FILE:-${XDG_CACHE_HOME:-$HOME/.cache}/bnk/mtp/mtp-q2_0.gguf}" ]] || SETUP+=(--mtp) ;;
  esac
else
  SETUP+=(--no-download)
fi
./setup.sh "${SETUP[@]}"
if [[ -z "$MODEL" ]] || ! nvidia-smi >/dev/null 2>&1; then
  bold "After the reboot, run ./quickstart.sh again to finish."
  exit 0
fi

# ---------------------------------------------------------------------------------------------- start and check
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
  die "port $PORT is in use (another server?): ./quickstart.sh $MODEL --port 8081"
fi
LOG="${XDG_CACHE_HOME:-$HOME/.cache}/bnk/quickstart-$PORT.log"
mkdir -p "$(dirname "$LOG")"
bold "Starting ./run.sh $MODEL --port $PORT (log: $LOG)"
setsid nohup ./run.sh "$MODEL" --port "$PORT" </dev/null >"$LOG" 2>&1 &
PID=$!
for i in $(seq 600); do   # loading takes 1-4 minutes (the first start of a model longer)
  curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && break
  kill -0 "$PID" 2>/dev/null || { tail -20 "$LOG"; die "the server exited (the log above, all of it in $LOG)"; }
  (( i % 15 == 0 )) && echo "  loading... ($((i * 2)) s)"
  sleep 2
done
curl -sf "localhost:$PORT/health" >/dev/null || { tail -20 "$LOG"; die "the server did not come up in 20 minutes"; }

bold "Asking it something"
REPLY="$(curl -s "localhost:$PORT/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"In one sentence: what is a GPU?"}],"max_tokens":2000,"reasoning_effort":"low"}')"
"$HERE/.venv/bin/python" - "$REPLY" <<'EOF'
import json, sys
r = json.loads(sys.argv[1])
if "choices" not in r:
    sys.exit(f"  unexpected answer: {sys.argv[1][:300]}")
t = r.get("timings", {})
print("  " + (r["choices"][0]["message"].get("content") or "").strip())
print(f"  ({r['usage']['completion_tokens']} tokens at {t.get('tps', 0):.0f} tok/s)")
EOF

IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo
bold "bnk is running ($MODEL, PID $PID)"
echo "  Dashboard and chat:  http://${IP:-localhost}:$PORT"
echo "  OpenAI API:          http://${IP:-localhost}:$PORT/v1      Anthropic API: http://${IP:-localhost}:$PORT"
echo "  Log:                 $LOG"
echo "  Stop it:             kill $PID        Run it in a terminal instead: ./run.sh $MODEL"
