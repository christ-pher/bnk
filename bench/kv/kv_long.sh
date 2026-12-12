#!/usr/bin/env bash
# Long-context quality of the K/V cell formats (fp16 / q8 / fp8 / nvfp4): each text's first DEPTH tokens are read as a
# prompt (into the cache in that format), then the next 2,048 are scored teacher-forced through the decode path
# (`bnk nll`, windows of 5). fp16 dumps its top-64 log-probabilities; the other formats report their KL from it, the
# NLL and the share of rows with the same top-1 token. The GPUs must be free (stop the server first).
#
#   bench/kv/kv_long.sh MODEL.gguf TOKDIR [OUTDIR]   (TOKDIR holds NAME-DEPTH.txt token files, ids separated by spaces)
#   KV_TYPES="f16 nvfp4" bench/kv/kv_long.sh ...      (the formats; f16 first, it is the reference; f16r = fp16 again,
#                                                      the noise floor)
#   MTP / env: the config's engine variables are passed through (e.g. BNK_HCQ8=none for Qwen4)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="$1"; TOK="$2"; OUT="${3:-$TOK/out}"
mkdir -p "$OUT"
TYPES="${KV_TYPES:-f16 f16r q8 fp8 nvfp4}"
printf "%-16s %-6s %9s %9s %8s %10s %9s\n" text kv nll top1% KLmean same-top1% "fwd ms"
for f in "$TOK"/*-*.txt; do
  name="$(basename "$f" .txt)"; depth="${name##*-}"
  ctx=$(( (depth + 2048 + 4095) / 4096 * 4096 ))
  for kv in $TYPES; do
    log="$OUT/$name-$kv.log"
    env_ref=()
    if [[ "$kv" == f16 ]]; then env_ref=(BNK_NLL_DUMP="$OUT/$name-f16.top64"); else env_ref=(BNK_NLL_REF="$OUT/$name-f16.top64"); fi
    kvt="${kv%r}"   # f16r: fp16 again against the fp16 dump, the run-to-run noise floor
    if [[ ! -s "$log" ]] || ! grep -q "^nll" "$log"; then
      env "${env_ref[@]}" BNK_KV_TYPE="$kvt" BNK_NLL_SKIP="$depth" BNK_NLL_T=5 \
        "$HERE/build/bnk" nll --model "$MODEL" --tokens-file "$f" --ctx "$ctx" --gpus all > "$log" 2>&1 || { echo "FAILED: $log"; tail -5 "$log"; exit 1; }
    fi
    nll=$(sed -nE 's/^nll ([0-9.]+) per token.*top-1 ([0-9.]+)%.*/\1 \2/p' "$log")
    fwd=$(sed -nE 's/^forward of [0-9]+ rows: ([0-9.]+) ms.*/\1/p' "$log")
    kl=$(sed -nE 's/^KL from the reference: mean ([0-9.]+),.*same top-1 ([0-9.]+)%.*/\1 \2/p' "$log")
    printf "%-16s %-6s %9s %9s %8s %10s %9s\n" "$name" "$kv" ${nll:-- -} ${kl:-- -} "${fwd:--}"
  done
done
