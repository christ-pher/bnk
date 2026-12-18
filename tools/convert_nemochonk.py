"""Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview) from its consolidated safetensors to bnk's GGUF
(architecture "nemochonk", docs/NEMOCHONK.md), plus the vision encoder as a separate mmproj GGUF.

    ~/.cache/bnk/convert-venv/bin/python -I tools/convert_nemochonk.py --src ~/.cache/bnk/nemochonk/src \
        --out ~/.cache/bnk/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0.gguf \
        [--mmproj ~/.cache/bnk/nemochonk/mmproj-NemoChonk-Nano-F16.gguf] [--trunk q8_0|f16] [--template FILE]
        [--delete-src]

What it writes:
  * the routed experts (MXFP4 in the checkpoint: e2m1 pairs, the even element in the low nibble, an E8M0 scale per
    32) as ggml MXFP4 blocks, bit-exact: the same codes and the same scale byte, only the nibbles reordered (ggml's
    byte j holds elements j and j + 16; its halved-scale / doubled-table convention cancels out). One 3-D tensor per
    layer and matrix: ffn_up_exps [512][4096][768], ffn_down_exps [512][768][4096].
  * the trunk (the BF16 matrices: their values are the checkpoint's MXFP8 weights dequantized) as Q8_0 (or F16),
    the router, the GDP decay / beta projections, the indexer's head weights, convolutions and every vector as F32;
  * the embedding and the head as Q8_0 (F16 with --trunk f16);
  * the MTP layer (mtp.*) the same way;
  * the tekken tokenizer as a byte-level BPE (pre-tokenizer "tekken": the vocabulary's ranks as merges, the 1,000
    special tokens first; [THINK] / [/THINK] are text, the rest control).
Tensor data are laid out in the order of the source shards, so --delete-src can remove each shard once its
tensors are written: the conversion then needs the output's size plus one shard of free disk.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import struct
import sys

import numpy as np

GGML_F32, GGML_F16, GGML_Q8_0, GGML_BF16, GGML_MXFP4 = 0, 1, 8, 30, 39
BLOCK = {GGML_F32: (1, 4), GGML_F16: (1, 2), GGML_Q8_0: (32, 34), GGML_BF16: (1, 2), GGML_MXFP4: (32, 17)}
ALIGN = 32
TT_NORMAL, TT_CONTROL, TT_USER_DEFINED = 1, 3, 4


# ---------------------------------------------------------------- safetensors (numpy, memory-mapped)
class Shard:
    DT = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "F16": np.float16, "I8": np.int8}

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def get(self, name: str) -> np.ndarray:
        h = self.header[name]
        a, b = h["data_offsets"]
        return self.mm[self.base + a:self.base + b].view(self.DT[h["dtype"]]).reshape(h["shape"])


def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    return (a.astype(np.uint32) << 16).view(np.float32)


def to_f32(a: np.ndarray) -> np.ndarray:
    return bf16_to_f32(a) if a.dtype == np.uint16 else a.astype(np.float32)


# ---------------------------------------------------------------- quantization
def q8_0(x: np.ndarray) -> bytes:
    """ggml's quantize_row_q8_0_ref: d = amax / 127, q = roundf(x / d) (half away from zero)."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def mxfp4_repack(w: np.ndarray, s: np.ndarray) -> bytes:
    """OCP MXFP4 rows (w [rows][cols/2]: element 2i in the low nibble of byte i; s [rows][cols/32] E8M0) -> ggml
    block_mxfp4 rows (per 32: the E8M0 byte, then qs[16] with qs[j] = code[j] | code[j + 16] << 4)."""
    rows = w.shape[0]
    nb = s.shape[1]
    b = w.reshape(rows, nb, 16)
    codes = np.stack((b & 0xF, b >> 4), axis=-1).reshape(rows, nb, 32)
    qs = (codes[..., :16] | (codes[..., 16:] << 4)).astype(np.uint8)
    out = np.empty((rows, nb, 17), dtype=np.uint8)
    out[..., 0] = s
    out[..., 1:] = qs
    return out.tobytes()


KV_MXFP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def dequant(data: bytes, t: int, n: int) -> np.ndarray:
    """ggml blocks back to floats (the read-back check)."""
    b = np.frombuffer(data, dtype=np.uint8)
    if t == GGML_F32:
        return b.view(np.float32)[:n]
    if t == GGML_F16:
        return b.view(np.float16)[:n].astype(np.float32)
    if t == GGML_BF16:
        return bf16_to_f32(b.view(np.uint16)[:n])
    if t == GGML_Q8_0:
        blk = b.reshape(-1, 34)
        d = blk[:, :2].copy().view(np.float16).astype(np.float32)
        return (blk[:, 2:].view(np.int8).astype(np.float32) * d).reshape(-1)[:n]
    if t == GGML_MXFP4:   # ggml: d = 2^(e - 128) (halved), doubled table, qs[j] = x[j] | x[j + 16] << 4
        blk = b.reshape(-1, 17)
        d = np.ldexp(1.0, blk[:, 0].astype(np.int32) - 128).astype(np.float32)
        qs = blk[:, 1:]
        v = np.concatenate((KV_MXFP4[qs & 0xF], KV_MXFP4[qs >> 4]), axis=1)
        return (v * d[:, None]).reshape(-1)[:n]
    raise ValueError(t)


def ocp_mxfp4(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    v = np.stack((E2M1[w & 0xF], E2M1[w >> 4]), axis=-1).reshape(w.shape[0], -1, 32)
    return (v * np.ldexp(1.0, s.astype(np.int32) - 127).astype(np.float32)[..., None]).reshape(-1)


def encode(arr: np.ndarray, ggml_type: int) -> bytes:
    if ggml_type == GGML_F32:
        return to_f32(arr).astype(np.float32).tobytes()
    if ggml_type == GGML_F16:
        f = to_f32(arr)
        if np.abs(f).max(initial=0) > 65504:
            raise ValueError("F16 overflow")
        return f.astype(np.float16).tobytes()
    if ggml_type == GGML_Q8_0:
        return q8_0(to_f32(arr).reshape(-1))
    if ggml_type == GGML_BF16:
        if arr.dtype != np.uint16:
            raise ValueError("BF16 output from a non-BF16 source")
        return np.ascontiguousarray(arr).tobytes()
    raise ValueError(ggml_type)


def nbytes(ne: list[int], t: int) -> int:
    n = 1
    for v in ne:
        n *= v
    bs, sz = BLOCK[t]
    assert ne[0] % bs == 0, (ne, t)
    return n // bs * sz


# ---------------------------------------------------------------- GGUF writer (data written by offset, any order)
class GGUFOut:
    T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64 = 4, 5, 6, 7, 8, 9, 10

    def __init__(self):
        self.kv: list[tuple[str, int, object, int | None]] = []
        self.tensors: list[tuple[str, list[int], int]] = []   # name, ne (ggml order), type

    def add(self, key: str, vtype: int, value, atype: int | None = None):
        self.kv.append((key, vtype, value, atype))

    def u32(self, k, v): self.add(k, self.T_U32, int(v))
    def f32(self, k, v): self.add(k, self.T_F32, float(v))
    def s(self, k, v): self.add(k, self.T_STR, str(v))
    def b(self, k, v): self.add(k, self.T_BOOL, bool(v))
    def arr(self, k, atype, v): self.add(k, self.T_ARR, list(v), atype)

    @staticmethod
    def _str(v: str) -> bytes:
        e = v.encode("utf-8")
        return struct.pack("<Q", len(e)) + e

    def _val(self, t: int, v) -> bytes:
        if t == self.T_U32: return struct.pack("<I", v)
        if t == self.T_I32: return struct.pack("<i", v)
        if t == self.T_F32: return struct.pack("<f", v)
        if t == self.T_BOOL: return struct.pack("<B", 1 if v else 0)
        if t == self.T_STR: return self._str(v)
        if t == self.T_U64: return struct.pack("<Q", v)
        raise ValueError(t)

    def open(self, path: str) -> dict[str, int]:
        """Writes the header and tensor infos; returns each tensor's absolute file offset. The file is sized to its
        end (sparse until written)."""
        hdr = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.kv)))
        for k, t, v, at in self.kv:
            hdr += self._str(k) + struct.pack("<I", t)
            if t == self.T_ARR:
                hdr += struct.pack("<IQ", at, len(v))
                if at == self.T_STR:
                    hdr += b"".join(self._str(x) for x in v)
                elif at == self.T_I32:
                    hdr += np.asarray(v, dtype=np.int32).tobytes()
                elif at == self.T_F32:
                    hdr += np.asarray(v, dtype=np.float32).tobytes()
                else:
                    hdr += b"".join(self._val(at, x) for x in v)
            else:
                hdr += self._val(t, v)
        rel, offs = 0, []
        for name, ne, t in self.tensors:
            offs.append(rel)
            rel += nbytes(ne, t)
            rel = (rel + ALIGN - 1) // ALIGN * ALIGN
        for (name, ne, t), off in zip(self.tensors, offs):
            hdr += self._str(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
            hdr += struct.pack("<IQ", t, off)
        data0 = (len(hdr) + ALIGN - 1) // ALIGN * ALIGN
        self.f = open(path, "wb")
        self.f.write(hdr)
        self.f.truncate(data0 + rel)
        return {name: data0 + off for (name, _, _), off in zip(self.tensors, offs)}

    def write_at(self, off: int, data: bytes):
        self.f.seek(off)
        self.f.write(data)


# ---------------------------------------------------------------- names
def sublayer_blocks(pattern: str) -> list[int]:
    out, b = [], -1
    for c in pattern:
        if c in "M*":
            b += 1
        out.append(b)
    return out


LEAF = [   # (source suffix after "layers.N." / "mtp_layers.0.", gguf suffix)
    ("attention_connection.reader.read_logit", "attn_read"),
    ("attention_connection.writer.write_logit", "attn_write"),
    ("attention_connection.writer.discount.retention_logit", "attn_ret"),
    ("ffn_connection.reader.read_logit", "ffn_read"),
    ("ffn_connection.writer.write_logit", "ffn_write"),
    ("ffn_connection.writer.discount.retention_logit", "ffn_ret"),
    ("shortcut_moe_reader.read_logit", "sc_read"),
    ("attention_norm.weight", "attn_norm"),
    ("ffn_norm.weight", "ffn_norm"),
    ("shortcut_moe_pre_norm.weight", "sc_norm"),
    ("attention.wq.weight", "attn_q"),
    ("attention.wk.weight", "attn_k"),
    ("attention.wv.weight", "attn_v"),
    ("attention.wo.weight", "attn_out"),
    ("attention.wo_gate.weight", "attn_z"),
    ("attention.w_decay.weight", "attn_decay"),
    ("attention.w_beta.weight", "attn_beta"),
    ("attention.q_conv1d.weight", "attn_conv_q"),
    ("attention.k_conv1d.weight", "attn_conv_k"),
    ("attention.v_conv1d.weight", "attn_conv_v"),
    ("attention.decay.A_log", "attn_a_log"),
    ("attention.decay.dt_bias", "attn_dt_bias"),
    ("attention.o_norm.weight", "attn_o_norm"),
    ("attention.indexer.wq_b.weight", "idx_wq"),
    ("attention.indexer.wk.weight", "idx_wk"),
    ("attention.indexer.weights_proj.weight", "idx_wts"),
    ("attention.indexer.q_input_norm.weight", "idx_q_norm"),
    ("attention.indexer.q_input_norm.bias", "idx_q_norm_b"),
    ("attention.indexer.k_norm.weight", "idx_k_norm"),
    ("attention.indexer.k_norm.bias", "idx_k_norm_b"),
    ("ffn.ffn.w1.weight", "ffn_up"),
    ("ffn.ffn.w2.weight", "ffn_down"),
    ("gate.weight", "ffn_gate_inp"),
    ("router_biases", "exp_bias"),
    ("routed_expert_down_proj.weight", "lat_down"),
    ("routed_expert_norm.weight", "lat_norm"),
    ("routed_expert_up_proj.weight", "lat_up"),
    ("shared_experts.w1.weight", "shexp_up"),
    ("shared_experts.w2.weight", "shexp_down"),
]
LEAF_MAP = dict(LEAF)
F32_LEAVES = {"ffn_gate_inp", "attn_decay", "attn_beta", "idx_wts", "attn_conv_q", "attn_conv_k", "attn_conv_v"}
GLOBAL = {"tok_embeddings.weight": "token_embd.weight", "output.weight": "output.weight", "norm.weight": "output_norm.weight",
          "wide_residual_readout.read_logit": "out_read", "mtp_linear.weight": "mtp.linear",
          "mtp_norm.weight": "mtp.norm", "mtp_norm_e.weight": "mtp.norm_e", "mtp_norm_h.weight": "mtp.norm_h"}
EXPERT = re.compile(r"^(layers\.(\d+)|mtp_layers\.0)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
VISION_PREFIX = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def tekken_vocab(path: str) -> tuple[list[str], list[int], list[str], dict]:
    t = json.load(open(path))
    n_special = t["config"]["default_num_special_tokens"]
    n_vocab = t["config"]["default_vocab_size"]
    specials = sorted(t["special_tokens"], key=lambda s: s["rank"])
    assert len(specials) == n_special and [s["rank"] for s in specials] == list(range(n_special))
    ranks = sorted(t["vocab"], key=lambda v: v["rank"])[: n_vocab - n_special]
    tb = [base64.b64decode(v["token_bytes"]) for v in ranks]
    enc = bytes_to_unicode()
    s = lambda b: "".join(enc[x] for x in b)
    tokens = [sp["token_str"] for sp in specials] + [s(b) for b in tb]
    types = [TT_CONTROL if sp["is_control"] else TT_USER_DEFINED for sp in specials] + [TT_NORMAL] * len(tb)
    # merges as transformers' tiktoken conversion builds them: for every token past the bytes, each split into two
    # tokens of the vocabulary, ordered by (merged rank, left rank, right rank)
    rank = {b: i for i, b in enumerate(tb)}
    pairs = []
    for i in range(256, len(tb)):
        m = tb[i]
        local = [(rank[m[:j]], rank[m[j:]]) for j in range(1, len(m)) if m[:j] in rank and m[j:] in rank]
        if not local:
            raise ValueError(f"no merge for rank {i}")
        local.sort()
        pairs.extend((a, b) for a, b in local)
    merges = [s(tb[a]) + " " + s(tb[b]) for a, b in pairs]
    return tokens, types, merges, t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/.cache/bnk/nemochonk/src"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--trunk", default="q8_0", choices=["q8_0", "f16"])
    ap.add_argument("--template", default="", help="a chat template to embed (tokenizer.chat_template)")
    ap.add_argument("--delete-src", action="store_true", help="remove each source shard once its tensors are written")
    ap.add_argument("--name", default="Mistral-5-Nano-95B-A7B-Preview")
    a = ap.parse_args()

    p = json.load(open(os.path.join(a.src, "params.json")))
    idx = json.load(open(os.path.join(a.src, "consolidated.safetensors.index.json")))["weight_map"]
    pattern = p["hybrid_layer_pattern"]
    blocks = sublayer_blocks(pattern)
    n_blocks = blocks[-1] + 1
    moe, gdp, dsa, mtp = p["moe"], p["gdp"], p["dsa"], p["mtp"]
    trunk = GGML_Q8_0 if a.trunk == "q8_0" else GGML_F16
    E, n_exp, F_exp, LAT = p["dim"], moe["num_experts"], moe["expert_hidden_dim"], moe["expert_latent_dim"]

    shards = {f: Shard(os.path.join(a.src, f)) for f in sorted(set(idx.values()))}
    shape = lambda n: shards[idx[n]].header[n]["shape"]

    # ---- plan: gguf tensors (name -> ne, type) and their sources
    out_t: dict[str, tuple[list[int], int]] = {}
    jobs: list[tuple[str, str, str, int]] = []   # (source name, gguf name, kind, expert index) kind: plain / exp
    vis_t: dict[str, tuple[list[int], int]] = {}
    vis_jobs: list[tuple[str, str]] = []
    for n in idx:
        if n.endswith(("qscale_weight", "qscale_act")):
            continue
        if n.startswith(VISION_PREFIX):
            shp = shape(n)
            t = GGML_F32 if len(shp) == 1 else GGML_F16
            vis_t["v." + n] = (list(reversed(shp)), t)
            vis_jobs.append((n, "v." + n))
            continue
        m = EXPERT.match(n)
        if m:
            pre = f"blk.{blocks[int(m.group(2))]}." if m.group(2) else "mtp."
            g = pre + ("ffn_up_exps" if m.group(4) == "w1" else "ffn_down_exps")
            if m.group(5) == "weight":
                rows, half = shape(n)
                out_t[g] = ([half * 2, rows, n_exp], GGML_MXFP4)
            jobs.append((n, g, "exp", int(m.group(3))))
            continue
        if n in GLOBAL:
            g = GLOBAL[n]
        else:
            mm = re.match(r"^(layers\.(\d+)|mtp_layers\.0)\.(.+)$", n)
            if not mm or mm.group(3) not in LEAF_MAP:
                raise ValueError(f"unmapped tensor {n}")
            pre = f"blk.{blocks[int(mm.group(2))]}." if mm.group(2) else "mtp."
            g = pre + LEAF_MAP[mm.group(3)]
        shp = shape(n)
        leaf = g.split(".")[-1]
        if len(shp) == 1 or leaf in F32_LEAVES:
            t = GGML_F32
        elif g == "token_embd.weight":
            t = GGML_BF16   # exact (rows are only gathered): Q8_0's fp16 scale goes subnormal on ~165 rare tokens' tiny rows
        elif g == "output.weight":
            t = GGML_Q8_0 if trunk == GGML_Q8_0 else GGML_F16
        else:
            t = trunk if shp[-1] % 32 == 0 else GGML_F16
        assert g not in out_t, g
        out_t[g] = (list(reversed(shp)), t)
        jobs.append((n, g, "plain", -1))

    # gguf order: by the first source shard / offset of each tensor (sequential writes, --delete-src)
    first: dict[str, tuple[str, int]] = {}
    for n, g, kind, e in jobs:
        key = (idx[n], shards[idx[n]].header[n]["data_offsets"][0])
        if g not in first or key < first[g]:
            first[g] = key
    order = sorted(out_t, key=lambda g: first[g])

    # ---- metadata
    w = GGUFOut()
    A = "nemochonk"
    w.s("general.architecture", A)
    w.s("general.name", a.name)
    w.u32("general.alignment", ALIGN)
    w.u32("general.file_type", 7 if trunk == GGML_Q8_0 else 1)
    w.s("general.source.repo", "mistralai/NemoChonk-Nano-95B-A7B-Preview")
    w.u32(f"{A}.context_length", p.get("max_position_embeddings", 1048576))
    w.u32(f"{A}.embedding_length", E)
    w.u32(f"{A}.block_count", n_blocks)
    w.s(f"{A}.layer_pattern", pattern)
    w.u32(f"{A}.vocab_size", p["vocab_size"])
    w.u32(f"{A}.feed_forward_length", p["hidden_dim"])
    w.u32(f"{A}.attention.head_count", p["n_heads"])
    w.u32(f"{A}.attention.head_count_kv", p["n_kv_heads"])
    w.u32(f"{A}.attention.key_length", p["head_dim"])
    w.f32(f"{A}.attention.layer_norm_rms_epsilon", p["norm_eps"])
    w.u32(f"{A}.expert_count", n_exp)
    w.u32(f"{A}.expert_used_count", moe["num_experts_per_tok"])
    w.u32(f"{A}.expert_feed_forward_length", F_exp)
    w.u32(f"{A}.expert_latent_length", LAT)
    w.u32(f"{A}.expert_shared_count", moe["num_shared_experts"])
    w.f32(f"{A}.expert_weights_scale", moe["routed_scale"])
    w.f32(f"{A}.relu2_clamp", p["squared_relu_tanh_clamp_scale"])
    w.u32(f"{A}.gdp.head_count", gdp["n_qk_heads"])
    w.u32(f"{A}.gdp.key_length", gdp["qk_head_dim"])
    w.u32(f"{A}.gdp.value_length", gdp["v_head_dim"])
    w.u32(f"{A}.gdp.conv_kernel", gdp["conv_kernel_size"])
    w.u32(f"{A}.gdp.householder", gdp["num_householder"])
    w.u32(f"{A}.wide.streams", p["residual"]["wide_residual"]["num_residuals"])
    w.f32(f"{A}.wide.max_forget", p["residual"]["wide_residual"]["retention"]["max_forget"])
    w.u32(f"{A}.dsa.topk", dsa["topk"])
    w.u32(f"{A}.dsa.head_count", dsa["n_heads"])
    w.u32(f"{A}.dsa.key_length", dsa["head_dim"])
    w.f32(f"{A}.dsa.layer_norm_epsilon", dsa["norm_eps"])
    w.u32(f"{A}.mtp.depth", mtp["depth"])

    tokens, types, merges, tk = tekken_vocab(os.path.join(a.src, "tekken.json"))
    assert len(tokens) == p["vocab_size"], (len(tokens), p["vocab_size"])
    w.s("tokenizer.ggml.model", "gpt2")
    w.s("tokenizer.ggml.pre", "tekken")
    w.arr("tokenizer.ggml.tokens", w.T_STR, tokens)
    w.arr("tokenizer.ggml.token_type", w.T_I32, types)
    w.arr("tokenizer.ggml.merges", w.T_STR, merges)
    sp = {s["token_str"]: s["rank"] for s in tk["special_tokens"]}
    w.u32("tokenizer.ggml.bos_token_id", sp["<s>"])
    w.u32("tokenizer.ggml.eos_token_id", sp["</s>"])
    w.u32("tokenizer.ggml.unknown_token_id", sp["<unk>"])
    w.u32("tokenizer.ggml.padding_token_id", sp["<pad>"])
    w.b("tokenizer.ggml.add_bos_token", True)
    w.b("tokenizer.ggml.add_eos_token", False)
    if a.template:
        w.s("tokenizer.chat_template", open(a.template).read())
    for g in order:
        ne, t = out_t[g]
        w.tensors.append((g, ne, t))
    offs = w.open(a.out)
    print(f"{a.out}: {len(order)} tensors, {sum(nbytes(*out_t[g]) for g in order) / 1e9:.2f} GB", flush=True)

    vw = voffs = None
    if a.mmproj and vis_jobs:
        vw = GGUFOut()
        vw.s("general.architecture", "clip")
        vw.s("general.name", a.name + " vision")
        vw.u32("general.alignment", ALIGN)
        vw.s("clip.projector_type", "nemochonk")
        ve = p["vision_encoder"]
        for k in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "patch_size",
                  "image_size", "spatial_merge_size", "image_token_id", "image_break_token_id", "image_end_token_id"):
            vw.u32(f"clip.vision.{k}", ve[k])
        vw.f32("clip.vision.rope_theta", ve["rope_theta"])
        vw.f32("clip.vision.layer_norm_epsilon", 1e-5)
        vw.u32("clip.vision.text_hidden_size", E)
        for g, (ne, t) in vis_t.items():
            vw.tensors.append((g, ne, t))
        voffs = vw.open(a.mmproj)

    # ---- data, shard by shard
    exp_row_bytes = {}
    pending_scale: dict[tuple[str, int], np.ndarray] = {}
    pending_w: dict[tuple[str, int], np.ndarray] = {}
    by_shard: dict[str, list] = {}
    for j in jobs:
        by_shard.setdefault(idx[j[0]], []).append(("t",) + j)
    for n, g in vis_jobs:
        by_shard.setdefault(idx[n], []).append(("v", n, g))
    done = checked = 0
    for f in sorted(by_shard):
        sh = shards[f]
        items = sorted(by_shard[f], key=lambda it: sh.header[it[1]]["data_offsets"][0])
        for it in items:
            if it[0] == "v":
                _, n, g = it
                ne, t = vis_t[g]
                vw.write_at(voffs[g], encode(sh.get(n), t))
                continue
            _, n, g, kind, e = it
            ne, t = out_t[g]
            if kind == "plain":
                src = sh.get(n)
                data = encode(src, t)
                assert len(data) == nbytes(ne, t), (g, len(data))
                w.write_at(offs[g], data)
                if done % 97 == 0 or g in ("output.weight", "token_embd.weight"):   # read back a sample
                    w.f.flush()
                    with open(a.out, "rb") as rf:
                        rf.seek(offs[g])
                        back = dequant(rf.read(len(data)), t, src.size)
                    ref = to_f32(src).reshape(-1)
                    if t == GGML_Q8_0:
                        d32 = np.abs(ref.reshape(-1, 32)).max(1) / 127   # half a step, plus 127 x the fp16 rounding of d
                        bound = (d32 * 0.5 + 127 * np.abs(d32.astype(np.float16).astype(np.float32) - d32)).repeat(32) * 1.001 + 1e-9
                        bad = np.abs(back - ref) > bound
                    else:
                        bad = np.abs(back - ref) > np.abs(ref) * 1e-3 + 1e-7
                    if bad.any():
                        raise SystemExit(f"read-back check failed for {g}: {int(bad.sum())} values")
                    checked += 1
            else:
                key = (g, e)
                if n.endswith("weight_scale"):
                    pending_scale[key] = np.array(sh.get(n))
                else:
                    pending_w[key] = np.array(sh.get(n))
                if key in pending_scale and key in pending_w:
                    wq, sc = pending_w.pop(key), pending_scale.pop(key)
                    data = mxfp4_repack(wq, sc)
                    per = nbytes(ne, t) // ne[2]
                    assert len(data) == per, (g, len(data), per)
                    w.write_at(offs[g] + e * per, data)
                    if e % 101 == 0:   # read back: bit-exact values
                        w.f.flush()
                        with open(a.out, "rb") as rf:
                            rf.seek(offs[g] + e * per)
                            back = dequant(rf.read(per), t, wq.shape[0] * wq.shape[1] * 2)
                        if not np.array_equal(back, ocp_mxfp4(wq, sc)):
                            raise SystemExit(f"read-back check failed for {g} expert {e}")
                        checked += 1
            done += 1
        w.f.flush()
        print(f"  {f}: {len(items)} tensors written, {checked} read back so far", flush=True)
        if a.delete_src:
            del sh.mm
            shards[f] = None
            os.remove(os.path.join(a.src, f))
            print(f"  removed {f}", flush=True)
    assert not pending_scale and not pending_w, "experts with a missing half"
    w.f.close()
    if vw:
        vw.f.close()
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
