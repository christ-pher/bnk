#!/usr/bin/env bash
# Per-mode coherence battery for the --kv-type K/V cell formats (f16 / f16r / q8 / fp8 / nvfp4 /
# bnkv / bnkv3 / bnko / bnkv6 / bnkv5): ONE `bnk multi` process per mode decodes the fixed prompt set
# in bench/kv/battery/ (six short coherence probes + one ~16k-token exact-needle prompt, ids
# pre-tokenized with the model's own tokenizer). A mode passes when every decoded answer contains its
# fixed expected substring (4 / Paris / 366 / HELLO WORLD 12345 / 1 2 3 4 5 / H2O or H₂O / the needle
# code) and its aggregate MTP acceptance stays within 10 points of the f16r arm's. A mode failing any
# check is BROKEN: the table is still written, the exit code is non-zero. The GPUs must be free (stop
# the server first). Engine flags mirror the production serve conf (--ctx 262144 --gpus all
# --park-gib 24 --prefill-chunk 4096, MTP draft 7); the config's other engine envs (BNK_HCQ8 etc.)
# pass through. Coverage note: this battery does NOT cross the mu freeze mid-MTP - the prompts are
# ~110 tok (only the needle passes position 512, inside one clean prefill chunk), so engine fix B
# (committed-position freeze) is pinned only by the kernel arms mean-<mode>-aftercommit; the Task 7
# runbook carries the waiver.
#
# --slots 7 is FORCED by multi (one slot per prompt; --solo decoding makes the per-conversation
# drafting stats slot-independent), so the acceptance% in this table is NOT comparable to the
# production 4-slot rates quoted in the serve conf - table.txt carries that footnote. The corpus is
# one .txt/.ids pair per prompt (the plan's single battery.txt, split for the multi file list). The
# acceptance reference arm (f16r, or f16 when no f16r is in --types) is always run and judged FIRST,
# whatever order --types lists, so every other arm gets the delta gate.
#
#   bench/kv/kv_battery.sh MODEL.gguf [--types "f16 f16r q8 fp8 nvfp4 bnkv bnkv3 bnko bnkv6 bnkv5"]
#                           [--mtp PATH] [--out DIR]
#   --mtp defaults to $BNK_MTP, else ~/.cache/bnk/mtp/mtp-q2_0.gguf when it exists (no MTP without).
#   A mode whose log already holds every output line is not re-run (resume). KV_CHECK_ONLY=1 judges
#   the existing $OUT logs/answers/stats without touching the engine (offline checker validation).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BATT="$HERE/bench/kv/battery"
MODEL=""; OUT=""; MTP="${BNK_MTP:-}"
if [[ -z "$MTP" && -f "$HOME/.cache/bnk/mtp/mtp-q2_0.gguf" ]]; then MTP="$HOME/.cache/bnk/mtp/mtp-q2_0.gguf"; fi
TYPES="f16 f16r q8 fp8 nvfp4 bnkv bnkv3 bnko bnkv6 bnkv5"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --types) TYPES="$2"; shift 2 ;;
    --mtp)   MTP="$2"; shift 2 ;;
    --out)   OUT="$2"; shift 2 ;;
    *)       MODEL="$1"; shift ;;
  esac
done
[[ -n "$MODEL" ]] || { echo "usage: bench/kv/kv_battery.sh MODEL.gguf [--types T] [--mtp P] [--out D]"; exit 2; }
# the acceptance reference arm first, whatever order --types lists (f16r, else f16)
REF=f16r; [[ " $TYPES " == *" f16r "* ]] || REF=f16
if [[ " $TYPES " == *" $REF "* ]]; then
  rest=""
  for kv in $TYPES; do [[ "$kv" == "$REF" ]] || rest+="${rest:+ }$kv"; done
  TYPES="$REF $rest"
fi
OUT="${OUT:-$HERE/bench/kv/out-$(date +%F)}"
mkdir -p "$OUT"

# fixed order: output[i] in the multi log maps onto this list
NAMES=(arithmetic capital leap repeat sequence water needle)
IDS=""
for n in "${NAMES[@]}"; do IDS+="${IDS:+,}$BATT/$n.ids"; done

for kv in $TYPES; do
  kvt="${kv%r}"   # f16r: fp16 again, the run-to-run noise floor; its acceptance is the reference
  log="$OUT/$kv.log"
  if [[ "${KV_CHECK_ONLY:-0}" != 1 ]] && { [[ ! -s "$log" ]] || ! grep -q "^output\[$((${#NAMES[@]} - 1))\]:" "$log"; }; then
    mtp_args=()
    if [[ -n "$MTP" ]]; then mtp_args=(--mtp "$MTP" --draft 7); fi
    if ! "$HERE/build/bnk" multi --model "$MODEL" --tokens-file "$IDS" --kv-type "$kvt" \
        --ctx 262144 --gpus all --park-gib 24 --prefill-chunk 4096 --slots "${#NAMES[@]}" --solo \
        --max-new 96 "${mtp_args[@]}" > "$log" 2>&1; then
      echo "FAILED to run: $kv (see $log)"; continue
    fi
  fi
  if [[ -s "$log" ]]; then
    # decode output[i]'s token ids with the model's tokenizer; the checker writes $kv.answers.txt
    # (decoded text per prompt) and $kv.summary (missing anchors; rounds, tokens, accepted, drafted)
    tokjson="$OUT/tokenizer.json"
    [[ -f "$tokjson" ]] || "$HERE/.venv/bin/python" "$HERE/tools/gguf_tokenizer_json.py" --gguf "$MODEL" --out "$tokjson"
    # a checker crash loses that mode's summary; the verdict loop then prints BROKEN and table.txt is still written
    "$HERE/.venv/bin/python" - "$log" "$tokjson" "$OUT/$kv.answers.txt" "$OUT/$kv.summary" <<'PY' || true
import re, sys
import toks
log, tokjson, anspath, sumpath = sys.argv[1:5]
names = "arithmetic capital leap repeat sequence water needle".split()
anchors = {   # a sane model's answer must contain this; the broken bnkv runs did not (2026-12-26)
    "arithmetic": r"(?:^|[^0-9.])4(?:[^0-9.]|$)", "capital": "Paris",
    "leap": r"(?:^|[^0-9.])366(?:[^0-9.]|$)", "repeat": "HELLO WORLD 12345",
    "sequence": r"1 2 3 4 5(?!\s*\d)", "water": "H2O|H\u2082O", "needle": "GARNET-HALCYON-7731-VERTEX",
}
text = open(log).read()
tk = toks.Tokenizer.from_file(tokjson)
ans = {}
for m in re.finditer(r"^output\[(\d+)\]: ?([0-9 ]*)$", text, re.M):
    i = int(m.group(1))
    if i < len(names):
        ans[names[i]] = tk.decode([int(t) for t in m.group(2).split()], skip_special_tokens=False)
with open(anspath, "w") as f:
    for n in names:
        f.write(f"== {n} ==\n{ans.get(n, '')}\n")
missing = [n for n in names if not re.search(anchors[n], ans.get(n, ""))]
rounds = acc = drf = emitted = 0.0
for m in re.finditer(r"^stats\[\d+\]: (\d+) rounds, ([\d.]+) tokens/round, drafts accepted (\d+)/(\d+)", text, re.M):
    r = int(m.group(1))
    rounds += r; emitted += r * float(m.group(2)); acc += int(m.group(3)); drf += int(m.group(4))
with open(sumpath, "w") as f:
    f.write("missing " + " ".join(missing) + "\n")
    f.write(f"decode {int(rounds)} {int(emitted)} {int(acc)} {int(drf)}\n")
PY
  fi
done

# one line per mode; a judge crash on any line still leaves the table complete (that line reads
# BROKEN (checker error)), and the exit code aggregates at the end
row() {
  local kv="$1" summary="$OUT/$1.summary" tpr="-" acc="-" verdict="BROKEN (no run)" missing a d delta
  local rounds emit
  if [[ -s "$summary" ]]; then
    missing="$(sed -n 's/^missing //p' "$summary")"
    read -r rounds emit a d _ <<<"$(sed -n 's/^decode //p' "$summary") 0 0 0 0"
    tpr=$(awk -v e="$emit" -v r="$rounds" 'BEGIN{if(r>0) printf "%.2f", e/r; else printf "-"}')
    acc=$(awk -v a="$a" -v d="$d" 'BEGIN{if(d>0) printf "%.1f%% (%s/%s)", 100*a/d, a, d; else printf "n/a"}')
    if [[ "$kv" == "$REF" ]]; then REF_ACC="$a"; REF_DRF="$d"; fi
    if [[ -n "$missing" ]]; then
      verdict="BROKEN (no ${missing// /,})"
    elif [[ "$kv" != "$REF" && -n "${REF_ACC:-}" && "$a" -gt 0 && "$d" -gt 0 && "${REF_DRF:-0}" -gt 0 ]]; then
      delta=$(awk -v a="$a" -v d="$d" -v ra="$REF_ACC" -v rd="$REF_DRF" \
        'BEGIN{v=100*a/d-100*ra/rd; if(v<0)v=-v; printf "%.1f", v}')
      if awk -v x="$delta" 'BEGIN{exit !(x>10)}'; then
        verdict="BROKEN (acceptance $delta pt off $REF)"
      else
        verdict="OK"
      fi
    else
      verdict="OK"
    fi
  fi
  printf "%-8s %10s %14s  %s\n" "$kv" "$tpr" "$acc" "$verdict"
}
{
  REF_ACC=""; REF_DRF=""   # the reference's own summary may be missing; keep set -u from killing the table
  printf "%-8s %10s %14s  %s\n" mode tok/round "accepted%" verdict
  for kv in $TYPES; do
    row "$kv" || printf "%-8s %10s %14s  %s\n" "$kv" "-" "-" "BROKEN (checker error)"
  done
  printf 'NOTE slots=7: multi takes one slot per prompt (--solo decode), so acceptance%% is NOT comparable to the production 4-slot rates quoted in the serve conf\n'
} | tee "$OUT/table.txt"
if grep -q BROKEN "$OUT/table.txt"; then exit 1; else exit 0; fi
