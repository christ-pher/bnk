#!/usr/bin/env python3
"""Build a realistic ~17K-token mixed corpus (code + docs + injected needle at ~40% depth + retrieval tail)
tokenized specifically for each model's GGUF tokenizer."""
import glob
import os
import sys

REPO = "/opt/engines/bnk/.worktrees/kv-research"
sys.path.insert(0, REPO)
from serve.tokenizer import Tokenizer


def build_text() -> tuple[str, str]:
    parts = []
    # Mix docs (prose) and CUDA/C++ source (code)
    files = sorted(glob.glob(os.path.join(REPO, "docs", "*.md"))) + sorted(
        glob.glob(os.path.join(REPO, "src", "**", "*.h"), recursive=True)
    ) + sorted(glob.glob(os.path.join(REPO, "src", "**", "*.cpp"), recursive=True))
    total = 0
    needle_inserted = False
    needle = (
        "\n\n[ARCHIVAL RECORD #7741-B] The secret authorization passphrase for the Orion-9 quantum vault "
        "is 'VELVET-COBALT-9184-QUASAR', verified by Dr. Elena Vance on sector 14.\n\n"
    )
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
        except OSError:
            continue
        parts.append(f"\n=== FILE: {os.path.relpath(fp, REPO)} ===\n" + txt)
        total += len(txt)
        if not needle_inserted and total > 26000:
            parts.append(needle)
            needle_inserted = True
        if total > 120000:
            break
    tail = (
        "\n\nQuestion: Earlier in the archival record #7741-B, what was the exact secret authorization passphrase "
        "for the Orion-9 quantum vault and who verified it?\n"
        "Answer: According to archival record #7741-B, the exact secret authorization passphrase for the Orion-9 "
        "quantum vault is 'VELVET-COBALT-9184-QUASAR', verified by Dr. Elena Vance on sector 14. "
        "Furthermore, summarizing the architecture above, the engine uses CUDA graphs and custom Volta kernels "
        "to sustain high memory bandwidth utilization across both V100 GPUs.\n"
    )
    return "".join(parts), tail


def main():
    if len(sys.argv) < 4:
        print("usage: make_tokens.py GGUF OUT_TXT TARGET_DEPTH", file=sys.stderr)
        sys.exit(1)
    gguf, out_path, depth = sys.argv[1], sys.argv[2], int(sys.argv[3])
    tok = Tokenizer.from_gguf(gguf)
    body, tail = build_text()
    ids_body = tok.encode(body)
    ids_tail = tok.encode(tail)
    if len(ids_body) < depth:
        # Repeat with slight markers if needed
        while len(ids_body) < depth:
            ids_body = ids_body + ids_body[: depth - len(ids_body)]
    # Place exact tail right at `depth - 32` so the 64 decode steps span BOTH the needle question/answer AND continuation
    prefix = ids_body[: depth - 24]
    seq = prefix + ids_tail
    # Ensure at least depth + 96 tokens
    if len(seq) < depth + 96:
        seq = seq + ids_body[depth : depth + 96 - (len(seq) - depth)]
    seq = seq[: depth + 128]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(" ".join(str(x) for x in seq) + "\n")
    print(f"wrote {len(seq)} tokens to {out_path} (needle retrieval right around pos {depth})")


if __name__ == "__main__":
    main()
