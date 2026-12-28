#!/usr/bin/env bash
# Start the bnk server.
#   ./run.sh                     # no model arg on a terminal: pick a model (configs/, configs/local/, configs/examples/)
#   ./run.sh [NAME|ALIAS|PATH-to-first-shard.gguf] [--port 8080] [--ctx 262144] [--no-mtp] [--loop N] [--loop-layers 20-23] [server options...]
#   Models are configs/<name>.json (your own settings: configs/local/, see tools/models.py); ./models.sh lists,
#   adds and downloads them.
#   BNK_DRAFT_VOCAB= (empty) drafts over the whole vocabulary, e.g. for non-English chats
#   BNK_THINK_GUARD=0  turn off the thinking-loop guard (on by default; serve/loop_guard.py)
#   BNK_LOG_LEVEL=quiet|info|debug  terminal output (default info: a line per request, live status while generating)
#   BNK_SLOTS=3        conversations decoded at once, batched (several agents); 1 = one at a time
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
# settings saved by setup.sh and models.sh (BNK_MODELS, BNK_MTP); the environment still wins
if [[ -f "$HERE/bnk.env" ]]; then
  while IFS='=' read -r k v; do
    [[ "$k" =~ ^BNK_[A-Z_]+$ && -z "${!k:-}" ]] && export "$k=${v//\"/}"
  done < "$HERE/bnk.env"
fi
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/bnk"
mkdir -p "$CACHE"
# bnk's own MTP draft layer, built from the official Qwen checkpoint by tools/build_mtp.py
MTP_DEFAULT="${BNK_MTP:-$CACHE/mtp/mtp-q2_0.gguf}"
# the drafter's token subset (tools/draft_vocab.py: Latin scripts, code, symbols, emoji); a token outside it is never
# drafted, never wrong. Set BNK_DRAFT_VOCAB= (empty) to draft over the whole vocabulary.

if [[ ! -x "$HERE/.venv/bin/python" ]]; then
  python3 -m venv "$HERE/.venv"
  "$HERE/.venv/bin/pip" install -q -r "$HERE/requirements.txt"
fi
MODELS_PY=("$HERE/.venv/bin/python" "$HERE/tools/models.py")

# Interactive model picker (run.sh with no model argument, on a terminal): first the models (configs that download
# the same weights are one model), then, for a model with several configs (the default, the slot layouts and
# contexts in configs/examples/, your own in configs/local/), which one. whiptail gives an arrow-key box sized to
# its entries and the terminal (it scrolls); otherwise the bash `select` menu.
whip_menu() {   # TITLE PROMPT then TAG ITEM pairs; prints the chosen tag
  local title="$1" prompt="$2"; shift 2
  local n=$(( $# / 2 )) rows=24 cols=80 lh w need=0 i a sz
  # the terminal's size from the tty itself (stdout is a pipe here: tput falls back to 80 x 24)
  sz="$(stty size < /dev/tty 2>/dev/null)" && [[ -n "$sz" ]] && { rows=${sz% *}; cols=${sz#* }; }
  # the list scrolls (arrows, PgUp / PgDn) when it has more entries than fit
  lh=$(( rows - 8 )); (( lh > n )) && lh=$n; (( lh < 2 )) && lh=2
  # as wide as the longest entry, never wider than the terminal
  a=("$@")
  for (( i = 0; i < ${#a[@]}; i += 2 )); do (( ${#a[i]} + ${#a[i+1]} > need )) && need=$(( ${#a[i]} + ${#a[i+1]} )); done
  w=$(( need + 10 )); (( w < 50 )) && w=50; (( w > cols - 2 )) && w=$(( cols - 2 ))
  # newt cuts text at the first non-ASCII byte and draws the frame with the alternate character set (letters such
  # as "lqqk" under tmux) in a non-UTF-8 locale: give it a UTF-8 one when the system has one (the text here is ASCII
  # anyway, for systems without)
  local loc="" cm
  cm="$(locale charmap 2>/dev/null)"
  if [[ "$cm" != "UTF-8" ]]; then
    loc="$(locale -a 2>/dev/null | grep -i -m1 -E '^(C|en_US)\.utf-?8$')"
  fi
  if [[ -n "$loc" ]]; then
    LANG="$loc" LC_ALL="$loc" whiptail --title "$title" --menu "$prompt" $(( lh + 7 )) "$w" "$lh" "$@" 3>&1 1>&2 2>&3
  else
    whiptail --title "$title" --menu "$prompt" $(( lh + 7 )) "$w" "$lh" "$@" 3>&1 1>&2 2>&3
  fi
}
pick_list() {   # TITLE PROMPT then the `models.py menu` lines (NAME<tab>status) on stdin; prints the chosen name
  local title="$1" prompt="$2"; local -a ids=() menu=(); local id st
  while IFS=$'\t' read -r id st; do ids+=("$id"); menu+=("$id" "$st"); done
  [[ ${#ids[@]} -eq 0 ]] && return 1
  if command -v whiptail >/dev/null 2>&1; then
    whip_menu "$title" "$prompt" "${menu[@]}"
  else
    local PS3="$prompt (number, Ctrl-C to cancel): "
    select id in "${ids[@]}"; do [[ -n "$id" ]] && { printf '%s\n' "$id"; return 0; }; done < /dev/tty
    return 1
  fi
}
pick_model() {
  local models id cfgs n
  models="$("${MODELS_PY[@]}" menu)" || return 1
  [[ -z "$models" ]] && { echo "no models in configs/: add one with ./models.sh add REPO" >&2; return 1; }
  while :; do
    # first the model (one line per set of weights), then its config when it has several; Esc goes back
    id="$(pick_list "bnk - select a model" "Choose a model (Esc to cancel):" < <(grep . <<< "$models"))" || return 1
    cfgs="$("${MODELS_PY[@]}" menu --model "$id")" || return 1
    n=$(grep -c . <<< "$cfgs")
    if (( n <= 1 )); then printf '%s\n' "${cfgs%%$'\t'*}"; return 0; fi
    id="$(pick_list "bnk - $id" "Choose a config: slots x context (Esc: back):" < <(grep . <<< "$cfgs"))" \
      && { printf '%s\n' "$id"; return 0; }
  done
}

if [[ $# -gt 0 ]]; then
  choice="$1"; shift
elif [[ -t 1 ]]; then
  choice="$(pick_model)" || { echo "no model selected"; exit 1; }
else
  choice="iq3_s"   # non-interactive with no argument: the default
fi
PLE="${BNK_PLE_GGUF:-}"   # or the config's "ple_gguf" (a model whose n-gram table is a separate GGUF), read below
if [[ "$choice" == *.gguf ]]; then
  MODEL="$choice"; NAME="$(basename "$choice" .gguf)"
  [[ -f "$MODEL" ]] || { echo "model not found: $MODEL"; exit 1; }
else
  # a config by name or alias: where its files are (BNK_MODELS, else the Hugging Face cache); if they are not
  # downloaded yet, offer to download them on a terminal
  out="$("${MODELS_PY[@]}" resolve "$choice")" && rc=0 || rc=$?
  [[ $rc == 0 || $rc == 2 ]] || exit 1   # 2: configured but not downloaded
  NAME="${out%%$'\t'*}"; MODEL="${out#*$'\t'}"
  if [[ -z "$MODEL" ]]; then
    echo "$NAME is not downloaded yet."
    if [[ -t 0 && -t 1 ]] && read -r -p "download it now? [Y/n] " a && [[ -z "$a" || "$a" =~ ^[Yy] ]]; then
      "${MODELS_PY[@]}" download "$NAME" || exit 1
      out="$("${MODELS_PY[@]}" resolve "$NAME")" || exit 1
      MODEL="${out#*$'\t'}"
    else
      echo "  download it with: ./models.sh download $NAME [--dir DIR]"; exit 1
    fi
  fi
fi

# --port, --ctx and every other server option pass through (defaults: 8080, 262144); a model's persistent server
# options live in configs/<name>.json under "server_args"
MTP="$MTP_DEFAULT"; EXTRA=(); NO_MTP=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-mtp) MTP=""; NO_MTP=1; shift ;;
    # the layer loop (main engine, docs/LOOP.md): run a block of layers N times in all; which layers (default 20-23)
    --loop) export BNK_LOOP="$2"; shift 2 ;;
    --loop-layers) export BNK_LOOP_LAYERS="$2"; shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

if [[ ! -x "$HERE/build/bnk" ]]; then
  echo "building bnk ..."
  cmake -S "$HERE" -B "$HERE/build" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$HERE/build" --target bnk requant_experts -j "$(nproc)"
fi
# the dashboard (serve/web): built once, and again whenever its sources change
WEB="$HERE/serve/web"
if [[ ! -f "$WEB/dist/index.html" || -n "$(find "$WEB/src" "$WEB/index.html" -newer "$WEB/dist/index.html" -print -quit)" ]]; then
  NODE_BIN="$(ls -d "$HERE"/.venv/lib/python3*/site-packages/nodejs_wheel 2>/dev/null | head -1)"
  if command -v npm >/dev/null; then NPM=(npm)
  elif [[ -n "$NODE_BIN" ]]; then NPM=("$NODE_BIN/bin/node" "$NODE_BIN/lib/node_modules/npm/bin/npm-cli.js"); export PATH="$NODE_BIN/bin:$PATH"
  else "$HERE/.venv/bin/pip" install -q nodejs-wheel; NODE_BIN="$(ls -d "$HERE"/.venv/lib/python3*/site-packages/nodejs_wheel | head -1)"
       NPM=("$NODE_BIN/bin/node" "$NODE_BIN/lib/node_modules/npm/bin/npm-cli.js"); export PATH="$NODE_BIN/bin:$PATH"; fi
  echo "building the dashboard ..."
  (cd "$WEB" && { [[ -d node_modules ]] || "${NPM[@]}" ci --silent; } && "${NPM[@]}" run build --silent) >/dev/null || echo "warning: dashboard build failed (the APIs still work)"
fi

# the model's effective config: configs/<name>.json with the user's configs/local/<name>.json merged over it (or the
# user's own model in configs/local/), file names resolved for this machine (tools/models.py effective)
CFG=""
[[ "$choice" == *.gguf ]] || CFG="$("${MODELS_PY[@]}" effective "$NAME")" || exit 1

# a model's own drafter: configs/<name>.json "mtp": "" runs without speculation, "builtin" drafts with the MTP block
# inside the model file (the dense qwen35 family), a path names a draft-layer GGUF
if [[ -n "$CFG" ]]; then
  cfg_mtp=$("$HERE/.venv/bin/python" -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c["mtp"] if "mtp" in c else "<default>")' "$CFG")
  [[ "$cfg_mtp" != "<default>" && -z "$NO_MTP" ]] && MTP="$cfg_mtp"   # --no-mtp wins over the config's drafter
fi
DRAFT_VOCAB="${BNK_DRAFT_VOCAB-$CACHE/draft-vocab-$NAME.bin}"
if [[ -n "$MTP" && "$MTP" != builtin && ! -f "$MTP" ]]; then
  echo "note: no draft model at $MTP; running without speculative decoding."
  if [[ "$MTP" == "$MTP_DEFAULT" ]]; then
    echo "      build it once with: ./setup.sh --mtp"
  else
    echo "      the config's drafter (\"mtp\") is missing: ./models.sh download $NAME fetches a drafter that is part of the"
    echo "      model's files; DeepSeek's DSpark drafter is converted once (docs/DSPARK.md)"
  fi
  MTP=""
fi
if [[ -n "$MTP" && -n "$DRAFT_VOCAB" && ! -f "$DRAFT_VOCAB" ]]; then
  "$HERE/.venv/bin/python" "$HERE/tools/draft_vocab.py" --gguf "$MODEL" --out "$DRAFT_VOCAB" >/dev/null
fi

if [[ -z "$PLE" && -n "$CFG" ]]; then
  PLE=$("$HERE/.venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("ple_gguf",""))' "$CFG")
  [[ -n "$PLE" && ! -f "$PLE" ]] && { echo "the PLE table $PLE (the config of $NAME) is missing" >&2; exit 1; }
fi
# the vision encoder (images in chat requests) when the config names one; BNK_VISION=0 serves text only
MMPROJ=""
if [[ "${BNK_VISION:-1}" != 0 && -n "$CFG" ]]; then
  MMPROJ="$("${MODELS_PY[@]}" mmproj "$NAME" 2>/dev/null || true)"
  if [[ -z "$MMPROJ" ]] && "$HERE/.venv/bin/python" -c 'import json,sys; s=json.load(open(sys.argv[1])).get("source",{}); sys.exit(0 if s.get("mmproj") or s.get("mmproj_path") or s.get("mmproj_from") else 1)' "$CFG"; then
    echo "note: the vision encoder is not downloaded; serving text only (./models.sh download $NAME fetches it)"
  fi
fi
COUNTS_NAME="$NAME"
if [[ -n "$CFG" ]]; then
  COUNTS_NAME=$("$HERE/.venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("counts_from", sys.argv[2]))' "$CFG" "$NAME")
fi
COUNTS="$CACHE/counts-$COUNTS_NAME.bnkc"
# cold experts (docs/EXPERT-MIX.md): the config's "cold_experts" names a file in the cache directory. Missing, it is
# written in the background (build/requant_experts, ~16 min on 24 threads) and used from the next start on; present,
# tools/cold_drift.py checks it against today's routing counts and rewrites it in the background when more than a
# tenth of its slots would hold another expert. BNK_COLD_AUTO=0 leaves the file alone either way.
if [[ -n "$CFG" && "${BNK_COLD_AUTO:-1}" != 0 ]]; then
  COLD=$("$HERE/.venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("cold_experts",""))' "$CFG")
  if [[ -n "$COLD" ]]; then
    [[ "$COLD" == /* ]] || COLD="$CACHE/$COLD"
    BANDS=$("$HERE/.venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("cold_bands","iq2_s/q2_0:30,iq3_s/q2_0:40"))' "$CFG")
    regen=""
    if [[ ! -f "$COLD" ]]; then
      [[ -f "$COUNTS" ]] && regen="no cold-experts file yet" || echo "note: no cold-experts file and no routing counts yet; serve once, then restart to write it"
    elif [[ -f "$COUNTS" ]]; then
      drift=$("$HERE/.venv/bin/python" "$HERE/tools/cold_drift.py" "$COLD" "$COUNTS" 2>/dev/null); rc=$?
      [[ -n "$drift" ]] && echo "note: $drift"
      [[ $rc == 3 ]] && regen="the routing drifted"
    fi
    if [[ -n "$regen" && ! -f "$COLD.tmp" ]]; then
      echo "note: $regen: writing $COLD in the background (bands $BANDS); the next start uses it"
      [[ -x "$HERE/build/requant_experts" ]] || cmake --build "$HERE/build" --target requant_experts -j "$(nproc)" >/dev/null
      nohup bash -c "\"$HERE/build/requant_experts\" --model \"$MODEL\" --counts \"$COUNTS\" --out \"$COLD.tmp\" --bands \"$BANDS\" --threads 12 > \"$COLD.log\" 2>&1 && mv -f \"$COLD.tmp\" \"$COLD\" || rm -f \"$COLD.tmp\"" >/dev/null 2>&1 &
    fi
  fi
fi
ARGS=(--model "$MODEL" --counts "$COUNTS" --log "$CACHE/engine-$NAME.log")
# per-model tuning: sampling defaults, speculation, the thinking-loop guard (configs/<name>.json)
[[ -n "$CFG" ]] && ARGS+=(--config "$CFG")
[[ -n "$MTP" ]] && ARGS+=(--mtp "$MTP")
[[ -n "$PLE" ]] && ARGS+=(--ple-gguf "$PLE")
[[ -n "$MMPROJ" ]] && ARGS+=(--mmproj "$MMPROJ")
[[ -n "$MTP" && -n "$DRAFT_VOCAB" && -f "$DRAFT_VOCAB" ]] && ARGS+=(--draft-vocab "$DRAFT_VOCAB")
# hot-loadable abliterated variants (docs/ABLIT-HOTLOAD.md): keeps the regular model loaded by default and
# hot-loads the 8-20 KiB .bnka direction vector on demand when a client requests <model-id>-abliterated (or via
# POST /api/ablit/load). Covers all Qwen4-35B-A3B and DeepSeek-V4.1-Flash configs. Set BNK_ABLIT=0 to disable.
if [[ "${BNK_ABLIT:-1}" != 0 && "$NAME" != *abliterated* ]]; then
  ABLIT_VEC=""
  ABLIT_GGUF=""
  ABLIT_EXTRACT_ARGS=()
  if [[ "$NAME" == *Qwen4-35B-A3B* ]]; then
    ABLIT_VEC="${BNK_ABLIT_VEC:-$CACHE/ablit-qwen4-35b-a3b.bnka}"
    [[ "$NAME" == Qwen4-35B-A3B* ]] && ABLIT_GGUF="$CACHE/huihui/Qwen4-UD-Q8_K_XL-abliterated/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
  elif [[ "$NAME" == *DeepSeek-V4.1-Flash* ]]; then
    ABLIT_VEC="${BNK_ABLIT_VEC:-$CACHE/huihui/ablit-deepseek-v4.1-flash-1214.bnka}"
    [[ "$NAME" == DeepSeek-V4.1-Flash* ]] && ABLIT_GGUF="$CACHE/huihui/deepseek-1214-patch/patch-unsloth/patch-unsloth-Q8"
    ABLIT_EXTRACT_ARGS=(--start-layer 8 --end-layer 28)
  fi
  if [[ -n "$ABLIT_VEC" ]]; then
    if [[ ! -f "$ABLIT_VEC" && -n "$ABLIT_GGUF" && -e "$ABLIT_GGUF" ]]; then
      echo "extracting hot-loadable abliteration vector ($ABLIT_VEC) ..."
      "$HERE/.venv/bin/python" "$HERE/tools/extract_ablit.py" --base "$MODEL" --abl "$ABLIT_GGUF" --out "$ABLIT_VEC" "${ABLIT_EXTRACT_ARGS[@]}" || true
    fi
    [[ -f "$ABLIT_VEC" ]] && ARGS+=(--ablit-vec "$ABLIT_VEC")
  fi
fi
# the learned routing counts (written as the server runs) rank the initial VRAM cache; on a model's first run the
# cache starts unranked and adapts to the traffic
cd "$HERE"
exec "$HERE/.venv/bin/python" -m serve.server "${ARGS[@]}" "${EXTRA[@]}"
