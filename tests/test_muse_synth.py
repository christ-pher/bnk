#!/usr/bin/env python3
"""Synthetic end-to-end numerical verification of MuseEngine (src/muse) without needing the 30 GB model download.

Builds miniature muse-glimmer GGUF files (F32 and Q8_0) with the exact 16:1 GQA ratio (H=32, Hkv=2, D=128),
3:1 SWA+NORM-RoPE / global-NoPE hybrid pattern, scaleless embd_norm, sandwich post-norms (eps=1e-8),
attention output gate, logit_scale, and tanh logit softcap; computes exact FP64 reference logits; and runs
build/test_muse across:
  - F32 weights: TP=1 (FP16 KV), TP=2 (FP16 KV), TP=2 (Q8 KV), and CUDA-core ref attention fallback
  - Q8_0 weights: TP=1 (FP16 KV), TP=2 (FP16 KV), TP=2 (Q8 KV)
Each run validates step-by-step decode, CUDA graphs vs eager, multi-chunk prefill past SWA window,
verify windows with partial commit, multi-slot batched decode, and SWA checkpoint + rollback.
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "test_muse"

# GGUF v3 constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize 2D float32 array [rows, cols] (cols % 32 == 0) to ggml Q8_0 blocks."""
    f = np.ascontiguousarray(arr, dtype=np.float32)
    rows, cols = f.shape
    assert cols % 32 == 0
    blk = f.reshape(rows * (cols // 32), 32)
    amax = np.max(np.abs(blk), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d32 = d.astype(np.float32)
    inv = np.where(d32 > 0, 1.0 / d32, 0.0)
    q = np.clip(np.rint(blk * inv[:, None]), -127, 127).astype(np.int8)
    out = bytearray(blk.shape[0] * 34)
    d_bytes = d.tobytes()
    q_bytes = q.tobytes()
    for i in range(blk.shape[0]):
        off = i * 34
        out[off:off + 2] = d_bytes[i * 2:i * 2 + 2]
        out[off + 2:off + 34] = q_bytes[i * 32:i * 32 + 32]
    return bytes(out)


def dequantize_q8_0(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    nblk = rows * (cols // 32)
    out = np.empty((nblk, 32), dtype=np.float32)
    for i in range(nblk):
        off = i * 34
        d = float(np.frombuffer(raw[off:off + 2], dtype=np.float16)[0])
        q = np.frombuffer(raw[off + 2:off + 34], dtype=np.int8).astype(np.float32)
        out[i] = q * d
    return out.reshape(rows, cols)


def write_gguf(path: Path, kv: list[tuple[str, int, object]], tensors: list[tuple[str, tuple[int, ...], int, bytes]]):
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    hdr = bytearray()
    hdr += GGUF_MAGIC
    hdr += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv))
    for k, vtype, val in kv:
        hdr += pack_str(k)
        hdr += struct.pack("<I", vtype)
        if vtype == GGUF_TYPE_UINT32:
            hdr += struct.pack("<I", int(val))
        elif vtype == GGUF_TYPE_FLOAT32:
            hdr += struct.pack("<f", float(val))
        elif vtype == GGUF_TYPE_BOOL:
            hdr += struct.pack("<?", bool(val))
        elif vtype == GGUF_TYPE_STRING:
            hdr += pack_str(str(val))
        elif vtype == GGUF_TYPE_ARRAY:
            atype, arr = val
            hdr += struct.pack("<IQ", atype, len(arr))
            for item in arr:
                if atype == GGUF_TYPE_BOOL:
                    hdr += struct.pack("<?", bool(item))
                elif atype == GGUF_TYPE_UINT32:
                    hdr += struct.pack("<I", int(item))
                elif atype == GGUF_TYPE_STRING:
                    hdr += pack_str(str(item))
                else:
                    raise ValueError(atype)
        else:
            raise ValueError(vtype)

    align = 32
    offset = 0
    t_offsets = []
    for name, dims, ggml_type, data in tensors:
        # GGUF stores dims innermost first: ne[0] = cols, ne[1] = rows
        ne = list(reversed(dims))
        hdr += pack_str(name)
        hdr += struct.pack("<I", len(ne))
        for d in ne:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", ggml_type, offset)
        t_offsets.append(offset)
        offset += (len(data) + align - 1) // align * align

    pad = (align - (len(hdr) % align)) % align
    hdr += b"\x00" * pad

    with open(path, "wb") as f:
        f.write(hdr)
        for (_, _, _, data), off in zip(tensors, t_offsets):
            f.write(data)
            rem = (align - (len(data) % align)) % align
            if rem:
                f.write(b"\x00" * rem)


def rms_norm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    y = x64 * inv
    if w is not None:
        y = y * w.astype(np.float64)
    return y


def apply_rope_norm(x: np.ndarray, base: float) -> np.ndarray:
    """Interleaved NORM RoPE on [T, H, D] matching llama.cpp LLAMA_ROPE_TYPE_NORM."""
    T, H, D = x.shape
    out = x.copy()
    p = np.arange(D // 2, dtype=np.float64)
    freqs = base ** (-2.0 * p / D)
    pos = np.arange(T, dtype=np.float64)[:, None]
    theta = pos * freqs[None, :]
    cs = np.cos(theta)[:, None, :]
    sn = np.sin(theta)[:, None, :]
    x0 = x[:, :, 0::2]
    x1 = x[:, :, 1::2]
    out[:, :, 0::2] = x0 * cs - x1 * sn
    out[:, :, 1::2] = x0 * sn + x1 * cs
    return out


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def ref_forward(cfg: dict, weights: dict[str, np.ndarray], tokens: list[int]) -> np.ndarray:
    """Exact FP64 reference of llama_model_muse_glimmer::graph."""
    T = len(tokens)
    H, Hkv, D = cfg["n_head"], cfg["n_head_kv"], cfg["head_dim"]
    eps, post_eps = cfg["rms_eps"], cfg["post_norm_eps"]
    swa_pat, n_swa = cfg["swa"], cfg["n_swa"]
    kq_scale = 1.0 / np.sqrt(float(D))

    # Embedding + scaleless RMSNorm
    h = weights["token_embd.weight"][tokens].astype(np.float64)
    h = rms_norm(h, None, eps)

    for il in range(cfg["n_layer"]):
        b = f"blk.{il}."
        inp_sa = h
        cur = rms_norm(h, weights[b + "attn_norm.weight"], eps)
        attn_inp = cur

        q = (cur @ weights[b + "attn_q.weight"].astype(np.float64).T).reshape(T, H, D)
        k = (cur @ weights[b + "attn_k.weight"].astype(np.float64).T).reshape(T, Hkv, D)
        v = (cur @ weights[b + "attn_v.weight"].astype(np.float64).T).reshape(T, Hkv, D)
        gate = (attn_inp @ weights[b + "attn_gate.weight"].astype(np.float64).T).reshape(T, H, D)

        q = rms_norm(q, weights[b + "attn_q_norm.weight"], eps)
        k = rms_norm(k, weights[b + "attn_k_norm.weight"], eps)

        if swa_pat[il]:
            q = apply_rope_norm(q, cfg["rope_base"])
            k = apply_rope_norm(k, cfg["rope_base"])

        # GQA causal attention (+ SWA window on local layers)
        ao = np.zeros((T, H, D), dtype=np.float64)
        gqa = H // Hkv
        for head in range(H):
            hk = head // gqa
            scores = (q[:, head, :] @ k[:, hk, :].T) * kq_scale
            mask = np.triu(np.ones((T, T), dtype=bool), k=1)
            if swa_pat[il]:
                idx = np.arange(T)
                mask |= (idx[:, None] - idx[None, :]) >= n_swa
            scores = np.where(mask, -1e30, scores)
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            ao[:, head, :] = probs @ v[:, hk, :]

        ao = (ao * sigmoid(gate)).reshape(T, H * D)
        o = ao @ weights[b + "attn_output.weight"].astype(np.float64).T
        o = rms_norm(o, weights[b + "post_attention_norm.weight"], post_eps)
        ffn_inp = inp_sa + o

        cur = rms_norm(ffn_inp, weights[b + "ffn_norm.weight"], eps)
        fg = cur @ weights[b + "ffn_gate.weight"].astype(np.float64).T
        fu = cur @ weights[b + "ffn_up.weight"].astype(np.float64).T
        f = (silu(fg) * fu) @ weights[b + "ffn_down.weight"].astype(np.float64).T
        f = rms_norm(f, weights[b + "post_ffw_norm.weight"], post_eps)
        h = ffn_inp + f

    cur = rms_norm(h, weights["output_norm.weight"], eps)
    logits = (cur @ weights["output.weight"].astype(np.float64).T) * cfg["logit_scale"]
    if cfg["softcap"] > 0:
        logits = cfg["softcap"] * np.tanh(logits / cfg["softcap"])
    return logits.astype(np.float32)


def build_synth_model(use_q8: bool, out_dir: Path) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(42)
    cfg = {
        "n_layer": 8,
        "n_embd": 256,
        "n_ff": 768,
        "n_vocab": 512,
        "n_head": 32,
        "n_head_kv": 2,
        "head_dim": 128,
        "rms_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "rope_base": 500000.0,
        "n_swa": 16,
        "swa": [True, True, True, False, True, True, True, False],
        "logit_scale": 0.19611613513818404,
        "softcap": 20.0,
    }
    E, FF, V, H, Hkv, D = cfg["n_embd"], cfg["n_ff"], cfg["n_vocab"], cfg["n_head"], cfg["n_head_kv"], cfg["head_dim"]

    def mat(rows: int, cols: int, scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal((rows, cols)) * scale).astype(np.float32)

    def vec(n: int, mean: float = 1.0, std: float = 0.1) -> np.ndarray:
        return (mean + rng.standard_normal(n) * std).astype(np.float32)

    weights: dict[str, np.ndarray] = {}
    weights["token_embd.weight"] = mat(V, E, 0.25)
    weights["output_norm.weight"] = vec(E, 1.0, 0.1)
    weights["output.weight"] = mat(V, E, 1.2)

    for il in range(cfg["n_layer"]):
        b = f"blk.{il}."
        weights[b + "attn_norm.weight"] = vec(E, 1.0, 0.1)
        weights[b + "post_attention_norm.weight"] = vec(E, 1.0, 0.1)
        weights[b + "ffn_norm.weight"] = vec(E, 1.0, 0.1)
        weights[b + "post_ffw_norm.weight"] = vec(E, 1.0, 0.1)
        weights[b + "attn_q_norm.weight"] = np.full(D, 3.87, dtype=np.float32)
        weights[b + "attn_k_norm.weight"] = np.ones(D, dtype=np.float32)
        weights[b + "attn_q.weight"] = mat(H * D, E, 0.06)
        weights[b + "attn_k.weight"] = mat(Hkv * D, E, 0.06)
        weights[b + "attn_v.weight"] = mat(Hkv * D, E, 0.06)
        weights[b + "attn_gate.weight"] = mat(H * D, E, 0.06)
        weights[b + "attn_output.weight"] = mat(E, H * D, 0.04)
        weights[b + "ffn_gate.weight"] = mat(FF, E, 0.06)
        weights[b + "ffn_up.weight"] = mat(FF, E, 0.06)
        weights[b + "ffn_down.weight"] = mat(E, FF, 0.04)

    tensors = []
    ref_weights: dict[str, np.ndarray] = {}
    for name, w in weights.items():
        if w.ndim == 2 and use_q8:
            raw = quantize_q8_0(w)
            tensors.append((name, w.shape, GGML_TYPE_Q8_0, raw))
            # Compare against dequantized Q8_0 weights (same bit-exact weights loaded by the engine)
            ref_weights[name] = dequantize_q8_0(raw, w.shape)
        else:
            raw = np.ascontiguousarray(w, dtype=np.float32).tobytes()
            tensors.append((name, w.shape, GGML_TYPE_F32, raw))
            ref_weights[name] = w

    arch = "muse-glimmer"
    kv = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.name", GGUF_TYPE_STRING, f"Muse-Glimmer-Synth-{'Q8_0' if use_q8 else 'F32'}"),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, cfg["n_layer"]),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, E),
        (f"{arch}.feed_forward_length", GGUF_TYPE_UINT32, FF),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, H),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, Hkv),
        (f"{arch}.attention.key_length", GGUF_TYPE_UINT32, D),
        (f"{arch}.attention.value_length", GGUF_TYPE_UINT32, D),
        (f"{arch}.rope.dimension_count", GGUF_TYPE_UINT32, D),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, cfg["rope_base"]),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, cfg["rms_eps"]),
        (f"{arch}.post_norm_epsilon", GGUF_TYPE_FLOAT32, cfg["post_norm_eps"]),
        (f"{arch}.attention.sliding_window", GGUF_TYPE_UINT32, cfg["n_swa"]),
        (f"{arch}.attention.sliding_window_pattern", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, cfg["swa"])),
        (f"{arch}.logit_scale", GGUF_TYPE_FLOAT32, cfg["logit_scale"]),
        (f"{arch}.final_logit_softcapping", GGUF_TYPE_FLOAT32, cfg["softcap"]),
        ("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, 0),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, 1),
        ("tokenizer.ggml.eot_token_id", GGUF_TYPE_UINT32, 2),
        ("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, 3),
    ]

    tag = "q8" if use_q8 else "f32"
    gguf_path = out_dir / f"muse_synth_{tag}.gguf"
    tok_path = out_dir / f"tokens_{tag}.txt"
    ref_path = out_dir / f"ref_{tag}.bin"

    write_gguf(gguf_path, kv, tensors)
    tokens = rng.integers(4, V, size=48).tolist()
    tok_path.write_text(" ".join(str(t) for t in tokens) + "\n")
    ref_logits = ref_forward(cfg, ref_weights, tokens)
    ref_path.write_bytes(ref_logits.tobytes())
    return gguf_path, tok_path, ref_path


def main() -> int:
    if not BIN.exists():
        print(f"missing {BIN}: build test_muse first", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="bnk_muse_test_") as td:
        tmp = Path(td)
        f32_gguf, f32_tok, f32_ref = build_synth_model(False, tmp)
        q8_gguf, q8_tok, q8_ref = build_synth_model(True, tmp)

        runs = [
            ("F32 TP=1 FP16-KV (TC attn)", [str(BIN), str(f32_gguf), str(f32_tok), str(f32_ref),
                                            "--gpus", "0", "--tp", "0", "--kv8", "0", "--max-kl", "1e-3", "--max-rms", "1e-2"], {}),
            ("F32 TP=1 FP16-KV (Ref attn)", [str(BIN), str(f32_gguf), str(f32_tok), str(f32_ref),
                                             "--gpus", "0", "--tp", "0", "--kv8", "0", "--max-kl", "1e-3", "--max-rms", "1e-2"],
             {"BNK_MUSE_ATTN_TC": "0"}),
            ("F32 TP=2 FP16-KV (P2P)", [str(BIN), str(f32_gguf), str(f32_tok), str(f32_ref),
                                        "--gpus", "0,1", "--tp", "1", "--kv8", "0", "--max-kl", "1e-3", "--max-rms", "1e-2"], {}),
            ("F32 TP=2 Q8-KV", [str(BIN), str(f32_gguf), str(f32_tok), str(f32_ref),
                                "--gpus", "0,1", "--tp", "1", "--kv8", "1", "--max-kl", "2e-2", "--max-rms", "1e-1"], {}),
            ("Q8_0 TP=1 FP16-KV (fp16-act)", [str(BIN), str(q8_gguf), str(q8_tok), str(q8_ref),
                                              "--gpus", "0", "--tp", "0", "--kv8", "0", "--max-kl", "1e-3", "--max-rms", "2e-2"],
             {"BNK_GEMV_MMA_MIN": "1"}),
            ("Q8_0 TP=2 FP16-KV (fp16-act P2P)", [str(BIN), str(q8_gguf), str(q8_tok), str(q8_ref),
                                                  "--gpus", "0,1", "--tp", "1", "--kv8", "0", "--max-kl", "1e-3", "--max-rms", "2e-2"],
             {"BNK_GEMV_MMA_MIN": "1"}),
            ("Q8_0 TP=2 FP16-KV (dp4a P2P)", [str(BIN), str(q8_gguf), str(q8_tok), str(q8_ref),
                                              "--gpus", "0,1", "--tp", "1", "--kv8", "0", "--max-kl", "4e-2", "--max-rms", "2e-1"], {}),
            ("Q8_0 TP=2 Q8-KV (dp4a P2P)", [str(BIN), str(q8_gguf), str(q8_tok), str(q8_ref),
                                            "--gpus", "0,1", "--tp", "1", "--kv8", "1", "--max-kl", "8e-2", "--max-rms", "2.5e-1"], {}),
        ]

        fails = 0
        for label, cmd, extra_env in runs:
            print(f"\n=== {label} ===")
            env = {**os.environ, **extra_env}
            res = subprocess.run(cmd, env=env)
            if res.returncode != 0:
                print(f"FAILED: {label}")
                fails += 1

    print("\n" + ("ALL MUSE GPU TESTS PASSED" if not fails else f"{fails} SUITE(S) FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
