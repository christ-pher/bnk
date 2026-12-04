#!/usr/bin/env bash
# srv.sh start NAME [run.sh args...] | stop
# One test server at a time on port 8091. Stop kills only the process group of the process listening on 8091
# (recorded at start), never by name.
D="$(cd "$(dirname "$0")" && pwd)"
listener() { ss -ltnpH "sport = :8091" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2; }
case "$1" in
start) shift; name=$1; shift
  [[ -f $D/srv.pgid ]] && { echo "a server is recorded in srv.pgid: stop it first"; exit 1; }
  [[ -n $(listener) ]] && { echo "port 8091 is taken"; exit 1; }
  mkdir -p $D/logs; log=$D/logs/srv-$(date +%H%M%S)-$name.log
  key=${BNK_BENCH_KEY:-bnk-bench-local}   # the bench scripts send it (bench/_auth.py)
  (cd ${SRV_DIR:-$D/..} && exec setsid ./run.sh "$name" --port 8091 --api-key "$key" "$@" > "$log" 2>&1 < /dev/null) &
  launcher=$!
  for i in $(seq 900); do
    p=$(listener)
    if [[ -n $p ]]; then
      [[ -f $D/srv.pgid ]] || ps -o pgid= -p "$p" | tr -d ' ' > $D/srv.pgid
      curl -sf -H "Authorization: Bearer $key" localhost:8091/v1/models >/dev/null && { echo "ready after ${i}s (pgid $(cat $D/srv.pgid)), log $log"; exit 0; }
    elif ! kill -0 $launcher 2>/dev/null; then echo "died, log $log"; tail -5 "$log"; exit 1; fi
    sleep 1
  done
  echo "not ready, log $log"; exit 1;;
stop) [[ -f $D/srv.pgid ]] || { echo "nothing recorded"; exit 0; }; g=$(cat $D/srv.pgid)
  kill -TERM -- -$g 2>/dev/null; for i in $(seq 90); do kill -0 -- -$g 2>/dev/null || break; sleep 1; done
  kill -0 -- -$g 2>/dev/null && { echo "SIGKILL after 90 s"; kill -KILL -- -$g; }
  rm -f $D/srv.pgid; echo "stopped pgid $g";;
esac
