"""A Hugging Face tokenizer.json built from a GGUF's tokenizer metadata, for the toks library (serve/tokenizer.py).

The GGUF carries the vocabulary, the merges and the token types of the model's tokenizer.json, but not its
pipeline (normalizer, pre-tokenizer, decoder): llama.cpp names the pipeline by `tokenizer.ggml.pre` instead.
This module writes the pipeline back for the families it knows, so the file toks loads says exactly what the
model's own tokenizer.json said. Checked for qwen35 against Qwen/Qwen3.8-27B's file (byte-identical to the
Flash-Next checkpoint's): same vocabulary, same merges, same ids on every corpus tried.
"""
from __future__ import annotations

import json

from .gguf_meta import read_metadata

# llama.cpp's pre-tokenizer names -> the tokenizer.json pipeline (normalizer, Split regex(es), ignore_merges)
QWEN35_RE = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
             r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
GPT4O_RE = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
            r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
# DeepSeek-V4.1 (LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM): three sequential Isolated Split passes before ByteLevel.
JOYAI_LLM_RES = [
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
]
# Mistral tekken (v15): same as TEKKEN except right-aligned 3-digit grouping is handled by splitting \p{N}{4,}
# runs at their leading (len % 3) boundary in serve/tokenizer.py, because toks rejects nested lookaheads.
TEKKEN_TOKS_RE = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
                  r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
                  r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
PIPELINES = {
    "qwen35": {"normalizer": {"type": "NFC"}, "regex": QWEN35_RE, "ignore_merges": False},
    "qwen4": {"normalizer": {"type": "NFC"}, "regex": QWEN35_RE, "ignore_merges": False},
    "inkling2": {"normalizer": None, "regex": GPT4O_RE, "ignore_merges": True},
    "gpt-4o": {"normalizer": None, "regex": GPT4O_RE, "ignore_merges": False},
    "joyai-llm": {"normalizer": None, "regexes": JOYAI_LLM_RES, "ignore_merges": False},
    "tekken": {"normalizer": None, "regex": TEKKEN_TOKS_RE, "ignore_merges": True},
}

# llama.cpp token types
NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6


def build_tokenizer_json(md: dict) -> dict | None:
    """The tokenizer.json dict for a GGUF's metadata (tokens, merges, token_type, pre), or None when the
    pre-tokenizer family is not one PIPELINES knows (the Python tokenizer then runs as before)."""
    pipe = PIPELINES.get(md.get("tokenizer.ggml.pre", ""))
    if pipe is None:
        return None
    tokens = md["tokenizer.ggml.tokens"]
    types = md.get("tokenizer.ggml.token_type") or [NORMAL] * len(tokens)
    # toks requires model.vocab ids to be dense 0..V-1. Models like DeepSeek (0..2) and tekken (0..999) place
    # control/user-defined tokens before the normal BPE vocabulary, so include any token up to the last normal/byte
    # id in model.vocab (while still listing control/user-defined tokens in added_tokens, matching HF tokenizer.json).
    last_norm = max((i for i, ty in enumerate(types) if ty in (NORMAL, BYTE)), default=-1)
    vocab, added = {}, []
    for i, (t, ty) in enumerate(zip(tokens, types)):
        if ty in (CONTROL, USER_DEFINED):
            added.append({"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": ty == CONTROL})
            if i < last_norm and t not in vocab:
                vocab[t] = i
        elif ty in (NORMAL, BYTE) or i < last_norm:
            if t not in vocab:
                vocab[t] = i
        # UNUSED ([PAD...] rows past the BPE vocab) and UNKNOWN are no tokenizer's ids
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    regexes = pipe.get("regexes") or [pipe["regex"]]
    pretokenizers = [{"type": "Split", "pattern": {"Regex": r}, "behavior": "Isolated", "invert": False}
                     for r in regexes]
    pretokenizers.append(byte_level)
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": pipe["normalizer"],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": pretokenizers},
        "post_processor": byte_level,
        "decoder": byte_level,
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                  "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False,
                  "ignore_merges": bool(pipe.get("ignore_merges", False)),
                  "vocab": vocab, "merges": list(md["tokenizer.ggml.merges"])},
    }


def write_tokenizer_json(gguf_path: str, out_path: str) -> bool:
    """Writes the GGUF's tokenizer as tokenizer.json; False (nothing written) for an unknown family."""
    md = read_metadata(gguf_path, {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type",
                                   "tokenizer.ggml.pre"})
    j = build_tokenizer_json(md)
    if j is None:
        return False
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(j, f, ensure_ascii=False, separators=(",", ":"))
    return True
