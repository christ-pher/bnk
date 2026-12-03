#!/usr/bin/env bash
D="$(cd "$(dirname "$0")" && pwd)"
for cfg in "0.4 20" "0 20" "0.4 20" "0 20"; do
  set -- $cfg
  echo "== cap $1 cpu_us $2"
  BNK_PF_CPU_SHARE=$1 BNK_PF_CPU_US=$2 $D/srv.sh start flash-q8 > /dev/null || { echo "start failed"; continue; }
  python3 $D/followup.py; python3 $D/followup.py
  $D/srv.sh stop > /dev/null; sleep 45
done
echo SWEEP-DONE
