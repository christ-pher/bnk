#!/usr/bin/env bash
# Set up inclusionAI/LLaDA3.0-Live (GGUF + native GGML CUDA sm_70) for bnk's 2+1 GPU split.
#
#   ./setup-voice.sh                 # Q8_0 Thinker + original Audio + original & Q8_0 Talker (~18 GB, ideal for 32 GB V100)
#   ./setup-voice.sh --compact       # Q4_K_M Thinker + original Audio + Q5_0 Talker (~9.4 GB)
#   ./setup-voice.sh --skip-download # only clone/build the native GGML CUDA runtime
#   ./setup-voice.sh --skip-build    # only download the GGUF weights
#
# Stores runtime + weights under $BNK_MODELS (from bnk.env, else ~/.cache/bnk) so the OS root disk stays clean.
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
CUDA_ARCH="${BNK_VOICE_CUDA_ARCH:-70}"
CUDA_DIR="${CUDA_DIR:-/usr/local/cuda-12.8}"
LLAMA_REV="cf8334daa97a30a5ec5bae9c16469afbf5999e58"
COMPACT=0
SKIP_BUILD=0
SKIP_DOWNLOAD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --compact) COMPACT=1; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --cuda-arch) CUDA_ARCH="$2"; shift 2 ;;
    --dir) VOICE_DIR="$2"; shift 2 ;;
    --models-dir) VOICE_MODELS="$2"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 1 ;;
  esac
done

mkdir -p "$VOICE_DIR" "$VOICE_MODELS"
REPO="$VOICE_DIR/LLaDA3.0-Live"
LLAMA="$VOICE_DIR/llama.cpp-live"
VENV="$VOICE_DIR/.venv-gguf"

if (( SKIP_BUILD == 0 )); then
  if [[ ! -d "$REPO/.git" ]]; then
    echo "cloning inclusionAI/LLaDA3.0-Live into $REPO ..."
    git clone --depth 1 https://github.com/inclusionAI/LLaDA3.0-Live.git "$REPO"
  fi
  if [[ ! -d "$LLAMA/.git" ]]; then
    echo "cloning pinned llama.cpp ($LLAMA_REV) into $LLAMA ..."
    git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA"
  fi
  git -C "$LLAMA" checkout --detach "$LLAMA_REV"

  if [[ ! -x "$VENV/bin/python" ]]; then
    echo "creating Python 3.12 venv at $VENV ..."
    python3.12 -m venv "$VENV"
  fi
  "$VENV/bin/python" -m pip install -q --upgrade pip
  "$VENV/bin/python" -m pip install -q -r "$REPO/gguf/requirements.txt"
  "$VENV/bin/python" -m pip check >/dev/null

  export PATH="$HERE/.venv/bin:$CUDA_DIR/bin:$PATH"
  echo "building LLaDA3.0-Live GGML CUDA (sm_$CUDA_ARCH) native library ..."
  cmake -G Ninja -S "$REPO/gguf" -B "$REPO/gguf/build" \
    -DLLAMA_CPP="$LLAMA" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DCMAKE_CUDA_COMPILER="$CUDA_DIR/bin/nvcc"
  cmake --build "$REPO/gguf/build" --target live -j "$(nproc)"

  echo "running LLaDA3.0-Live GGML unit tests ..."
  PYTHONPATH="$LLAMA:$LLAMA/gguf-py" "$VENV/bin/python" "$REPO/gguf/test_ggml.py"
  PYTHONPATH="$LLAMA:$LLAMA/gguf-py" "$VENV/bin/python" "$REPO/gguf/test_startup.py"
fi

if (( SKIP_DOWNLOAD == 0 )); then
  PY="$HERE/.venv/bin/python"
  [[ -x "$PY" ]] || PY="$VENV/bin/python"
  if (( COMPACT == 1 )); then
    PATTERNS='["LLaDA3.0-Live-Thinker-Q4_K_M.gguf","thinker/audio.gguf","thinker/*.json","thinker/*.jinja","talker/*.json","talker/talker-Q5_0.gguf"]'
  else
    PATTERNS='["LLaDA3.0-Live-Thinker-Q8_0.gguf","thinker/audio.gguf","thinker/*.json","thinker/*.jinja","talker/*.json","talker/talker.gguf","talker/talker-Q8_0.gguf"]'
  fi
  echo "downloading inclusionAI/LLaDA3.0-Live-GUFF weights into $VOICE_MODELS ..."
  "$PY" - "$VOICE_MODELS" "$PATTERNS" <<'EOF'
import json, sys
from huggingface_hub import snapshot_download
local_dir, patterns = sys.argv[1], json.loads(sys.argv[2])
snapshot_download(repo_id="inclusionAI/LLaDA3.0-Live-GUFF", local_dir=local_dir, allow_patterns=patterns)
print("downloaded LLaDA3.0-Live GGUF weights to", local_dir)
EOF
fi

echo
echo "LLaDA3.0-Live voice runtime ready:"
echo "  Runtime: $VOICE_DIR"
echo "  Weights: $VOICE_MODELS"
echo "  Start 2+1 split (Qwen4 on GPUs 0,1 + Voice on GPU 2): ./run-2plus1.sh qwen4-384k"
echo "  Start voice alone on GPU 2:                           ./voice.sh"
