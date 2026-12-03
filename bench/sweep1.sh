#!/usr/bin/env bash
D="$(cd "$(dirname "$0")" && pwd)"
for sh in 0 0.2 0.3 0.4 0; do
  echo "== share $sh"
  BNK_PF_CPU_SHARE=$sh BNK_PF_TIMING=1 $D/srv.sh start flash-q8 > /dev/null || { echo "start failed"; continue; }
  python3 $D/followup.py; python3 $D/followup.py
  $D/srv.sh stop > /dev/null; sleep 45
done
echo SWEEP-DONE
