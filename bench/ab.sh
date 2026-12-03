#!/usr/bin/env bash
# ab.sh NAME [engine args...]: start flash-q8 with the engine args, run ab_decode.py, stop
D="$(cd "$(dirname "$0")" && pwd)"; name=$1; shift
out=$($D/srv.sh start ${MODEL:-flash-q8} ${1:+--} "$@") || { echo "$out"; exit 1; }
echo "$out"; log=$(echo "$out" | grep -o '/opt/.*\.log')
grep -E 'VRAM expert cache|staging between' "$log" | sed 's/^ *//' | cut -c1-160
python3 $D/ab_decode.py "$name" "$log"
$D/srv.sh stop; sleep 45   # pinned memory release before the next start
