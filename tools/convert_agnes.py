#!/usr/bin/env python3
"""Convert Agnes-AI/Agnes-3.1-Pro safetensors to full-precision BF16 bnk GGUF files.

Produces three outputs in --out-dir:
  1. Agnes-3.1-Pro-BF16-00001-of-00008.gguf .. 00008-of-00008.gguf
     Full-precision BF16 qwen4exp trunk + routed experts (~293 GB total, 7 layers/shard).
  2. Agnes-3.1-Pro-PLE-BF16.gguf
     External full-precision BF16 PLE n-gram embedding table (~102.4 GB, streamed from
     ngram_embedding.shard_0..127 with <1 GB peak RAM; mmap'd on NVMe via BNK_PLE_LOCK=0).
  3. mmproj-Agnes-3.1-Pro-BF16.gguf
     Full-precision BF16 vision encoder (qwen3vl_merger projector, ~0.9 GB).

Zero weight quantization, zero torch/safetensors dependency (uses numpy + mmap directly).

Key architecture transforms matching bnk's qwen4exp engine:
  * RMSNorm +1.0 folding: AgnesProTextRMSNorm computes (1 + w) * rmsnorm(x) -> add +1.0 in FP32
    for all AgnesProTextRMSNorm weights (hc_norm, q_norm, k_norm, indexer.{q,k}_layernorm,
    ple.norm_{key,query,conv}). Do NOT add +1.0 to linear_attn.norm.weight (AgnesProTextRMSNormGated).
  * GatedDeltaNet value-head permutation: HF groups nv=48 value heads as (nk=16, r=3);
    bnk tiles them as (r=3, nk=16) (`hk = h % nk`). Permute v-head axis on in_proj_qkv (V slice),
    in_proj_z, in_proj_b, in_proj_a, conv1d (V slice), dt_bias, A_log (-exp(A_log)), and out_proj cols.
  * Indexer QK split: index_qk_proj [640, 2560] -> indexer.q_proj [512, 2560] + indexer.k_proj [128, 2560].
  * Routed experts split: gate_up_proj [512, 1280, 2560] -> ffn_gate_exps [512, 640, 2560] +
    ffn_up_exps [512, 640, 2560] in raw BF16; down_proj [512, 2560, 640] in raw BF16.
  * YaRN RoPE metadata: rope.scaling.type="yarn", factor=4.0, original_context_length=262144,
    yarn_beta_fast=32.0, yarn_beta_slow=1.0, attention_factor=0.1*ln(4.0)+1.0.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import mmap
import os
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np

# GGUF constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGN = 32

# GGUF value types
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)

# GGML tensor types
GGML_F32, GGML_F16, GGML_Q8_0, GGML_BF16 = 0, 1, 8, 30
BLOCK = {GGML_F32: (1, 4), GGML_F16: (1, 2), GGML_Q8_0: (32, 34), GGML_BF16: (1, 2)}

# Token types
TT_NORMAL, TT_UNKNOWN, TT_CONTROL, TT_USER_DEFINED, TT_UNUSED = 1, 2, 3, 4, 5


# ---------------------------------------------------------------- safetensors mmap reader
class SafetensorsShard:
    DT = {
        "BF16": np.uint16,
        "F32": np.float32,
        "F16": np.float16,
        "I64": np.int64,
        "I32": np.int32,
        "U8": np.uint8,
        "I8": np.int8,
    }

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(hlen))
        self.header.pop("__metadata__", None)
        self.base = 8 + hlen
        self._mm: np.memmap | None = None

    def _open_mm(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        return self._mm

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm._mmap.madvise(mmap.MADV_DONTNEED)
            except Exception:
                pass
            try:
                os.posix_fadvise(self._mm._mmap.fileno() if hasattr(self._mm._mmap, "fileno") else -1, 0, 0, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass
            self._mm._mmap.close()
            self._mm = None
            try:
                fd = os.open(self.path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except Exception:
                pass

    def meta(self, name: str) -> dict[str, Any]:
        return self.header[name]

    def get(self, name: str) -> np.ndarray:
        h = self.header[name]
        a, b = h["data_offsets"]
        mm = self._open_mm()
        return mm[self.base + a : self.base + b].view(self.DT[h["dtype"]]).reshape(h["shape"])

    def raw_bytes_slice(self, name: str) -> tuple[int, int]:
        h = self.header[name]
        a, b = h["data_offsets"]
        return self.base + a, b - a


class SafetensorsRepo:
    def __init__(self, src_dir: str):
        self.src_dir = src_dir
        idx_path = os.path.join(src_dir, "model.safetensors.index.json")
        with open(idx_path, "r", encoding="utf-8") as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self._shards: dict[str, SafetensorsShard] = {}

    def shard_for(self, name: str) -> SafetensorsShard:
        fname = self.weight_map[name]
        sh = self._shards.get(fname)
        if sh is None:
            sh = SafetensorsShard(os.path.join(self.src_dir, fname))
            self._shards[fname] = sh
        return sh

    def get(self, name: str) -> np.ndarray:
        return self.shard_for(name).get(name)

    def meta(self, name: str) -> dict[str, Any]:
        return self.shard_for(name).meta(name)

    def close_all(self) -> None:
        for sh in self._shards.values():
            sh.close()
        self._shards.clear()


# ---------------------------------------------------------------- numeric helpers
def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    return (a.astype(np.uint32) << 16).view(np.float32)


def to_f32(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.uint16:
        return bf16_to_f32(a)
    return a.astype(np.float32, copy=False)


def f32_to_bf16_u16(a: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 uint16."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    # Handle NaN/Inf safely + RNE rounding
    rounding_bias = ((u >> 16) & 1) + 0x7FFF
    out = ((u + rounding_bias) >> 16).astype(np.uint16)
    return out


def as_bf16_bytes(a: np.ndarray) -> bytes:
    if a.dtype == np.uint16:
        return np.ascontiguousarray(a).tobytes()
    return f32_to_bf16_u16(to_f32(a)).tobytes()


def as_f32_bytes(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(to_f32(a), dtype=np.float32).tobytes()


# ---------------------------------------------------------------- fast bit-exact ggml Q8_0 quantizer
_Q8_C_SRC = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef __F16C__
#include <immintrin.h>
#endif

static inline uint16_t f32_to_f16_rne(float f) {
#ifdef __F16C__
    return (uint16_t) _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#else
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t) (14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t res = mant >> shift;
        if (rem > round_bit || (rem == round_bit && (res & 1u))) res++;
        return (uint16_t) (sign | res);
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    uint32_t rem = mant & 0x1FFFu;
    uint32_t res = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) {
        res++;
        if (res == 0x400u) { res = 0; exp++; if (exp >= 31) return (uint16_t) (sign | 0x7C00u); }
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | res);
#endif
}

extern "C" void quantize_bf16_to_q8_0(const uint16_t * src, uint8_t * dst, int64_t n_blocks, int n_threads) {
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint16_t * sp = src + b * 32;
        float vals[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            uint32_t u = ((uint32_t) sp[j]) << 16;
            float v;
            memcpy(&v, &u, 4);
            vals[j] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? (1.0f / d) : 0.0f;
        uint8_t * dp = dst + b * 34;
        uint16_t d16 = f32_to_f16_rne(d);
        memcpy(dp, &d16, 2);
        int8_t * qs = (int8_t *) (dp + 2);
        for (int j = 0; j < 32; ++j) {
            float qf = roundf(vals[j] * id);
            if (qf > 127.0f) qf = 127.0f;
            if (qf < -127.0f) qf = -127.0f;
            qs[j] = (int8_t) qf;
        }
    }
}
"""

_Q8_LIB = None


def _get_q8_lib():
    global _Q8_LIB
    if _Q8_LIB is not None:
        return _Q8_LIB
    h = hashlib.sha256(_Q8_C_SRC.encode("utf-8")).hexdigest()[:12]
    so_path = f"/tmp/bnk_q8_0_quant_{h}.so"
    if not os.path.exists(so_path):
        cpp_path = f"/tmp/bnk_q8_0_quant_{h}.cpp"
        tmp_so = f"{so_path}.{os.getpid()}"
        try:
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(_Q8_C_SRC)
            subprocess.run(
                ["g++", "-O3", "-march=native", "-fno-math-errno", "-fopenmp", "-shared", "-fPIC", cpp_path, "-o", tmp_so],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            os.replace(tmp_so, so_path)
        except Exception:
            _Q8_LIB = False
            return False
    lib = ctypes.CDLL(so_path)
    lib.quantize_bf16_to_q8_0.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
    ]
    lib.quantize_bf16_to_q8_0.restype = None
    _Q8_LIB = lib
    return _Q8_LIB


def q8_0_from_bf16_numpy(arr_u16: np.ndarray) -> np.ndarray:
    """Pure-NumPy fallback matching ggml's quantize_row_q8_0_ref bit-for-bit."""
    b = bf16_to_f32(arr_u16).reshape(-1, 32)
    amax = np.abs(b).max(axis=1)
    d = amax / np.float32(127.0)
    inv = np.divide(np.float32(1.0), d, out=np.zeros_like(d), where=d != 0)
    v = b * inv[:, None]
    q = np.clip(np.sign(v) * np.floor(np.abs(v) + np.float32(0.5)), -127.0, 127.0).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out


def q8_0_from_bf16_into(arr: np.ndarray, out_u8: np.ndarray, threads: int = 8) -> None:
    """Quantize BF16 uint16 array into preallocated uint8 buffer of shape (n_blocks * 34,)."""
    if arr.dtype != np.uint16:
        arr = f32_to_bf16_u16(to_f32(arr))
    src = np.ascontiguousarray(arr, dtype=np.uint16)
    n_elems = src.size
    assert n_elems % 32 == 0, f"q8_0 size {n_elems} not divisible by 32"
    n_blocks = n_elems // 32
    assert out_u8.size >= n_blocks * 34
    lib = _get_q8_lib()
    if lib:
        lib.quantize_bf16_to_q8_0(src.ctypes.data, out_u8.ctypes.data, n_blocks, max(1, int(threads)))
    else:
        q = q8_0_from_bf16_numpy(src).reshape(-1)
        out_u8[: q.size] = q


def perm_vheads(nk: int, nv: int) -> np.ndarray:
    """Map bnk tiled v-head index h_bnk (hk = h_bnk % nk) -> HF grouped index h_hf (hk = h_hf // r)."""
    r = nv // nk
    return np.array([(h % nk) * r + (h // nk) for h in range(nv)], dtype=np.int64)


# ---------------------------------------------------------------- GGUF writer (streaming, zero-RAM-bloat)
def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_val(vtype: int, val: Any) -> bytes:
    if vtype == T_U8:
        return struct.pack("<B", val)
    if vtype == T_I8:
        return struct.pack("<b", val)
    if vtype == T_U16:
        return struct.pack("<H", val)
    if vtype == T_I16:
        return struct.pack("<h", val)
    if vtype == T_U32:
        return struct.pack("<I", val)
    if vtype == T_I32:
        return struct.pack("<i", val)
    if vtype == T_F32:
        return struct.pack("<f", val)
    if vtype == T_BOOL:
        return struct.pack("<B", 1 if val else 0)
    if vtype == T_STR:
        return _pack_str(val)
    if vtype == T_U64:
        return struct.pack("<Q", val)
    if vtype == T_I64:
        return struct.pack("<q", val)
    if vtype == T_F64:
        return struct.pack("<d", val)
    raise ValueError(f"unsupported scalar type {vtype}")


class GGUFWriter:
    def __init__(self):
        self.kv: list[tuple[str, int, Any]] = []
        self.tensors: list[tuple[str, list[int], int]] = []  # (name, gguf_ne, ggml_type)
        self.f = None
        self.data_start = 0

    def add_str(self, k: str, v: str): self.kv.append((k, T_STR, v))
    def add_u16(self, k: str, v: int): self.kv.append((k, T_U16, int(v)))
    def add_u32(self, k: str, v: int): self.kv.append((k, T_U32, int(v)))
    def add_i32(self, k: str, v: int): self.kv.append((k, T_I32, int(v)))
    def add_u64(self, k: str, v: int): self.kv.append((k, T_U64, int(v)))
    def add_f32(self, k: str, v: float): self.kv.append((k, T_F32, float(v)))
    def add_bool(self, k: str, v: bool): self.kv.append((k, T_BOOL, bool(v)))
    def add_arr(self, k: str, etype: int, vals: list[Any]): self.kv.append((k, T_ARR, (etype, vals)))

    def add_tensor(self, name: str, ne: list[int], ttype: int):
        self.tensors.append((name, list(ne), ttype))

    @staticmethod
    def tensor_nbytes(ne: list[int], ttype: int) -> int:
        bs, bsz = BLOCK[ttype]
        assert int(ne[0]) % bs == 0, f"ne[0]={ne[0]} not divisible by block size {bs}"
        rows = 1
        for d in ne[1:]:
            rows *= int(d)
        return rows * (int(ne[0]) // bs) * bsz

    def open(self, path: str) -> dict[str, int]:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        buf = bytearray()
        buf += GGUF_MAGIC
        buf += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kv))
        for k, vt, val in self.kv:
            buf += _pack_str(k)
            buf += struct.pack("<I", vt)
            if vt == T_ARR:
                et, items = val
                buf += struct.pack("<IQ", et, len(items))
                if et == T_STR:
                    for it in items:
                        buf += _pack_str(it)
                elif et == T_I32:
                    buf += np.asarray(items, dtype="<i4").tobytes()
                elif et == T_U32:
                    buf += np.asarray(items, dtype="<u4").tobytes()
                elif et == T_U64:
                    buf += np.asarray(items, dtype="<u8").tobytes()
                elif et == T_I64:
                    buf += np.asarray(items, dtype="<i8").tobytes()
                elif et == T_F32:
                    buf += np.asarray(items, dtype="<f4").tobytes()
                else:
                    for it in items:
                        buf += _pack_val(et, it)
            else:
                buf += _pack_val(vt, val)

        rel_off = 0
        rel_offsets: dict[str, int] = {}
        for name, ne, tt in self.tensors:
            buf += _pack_str(name)
            buf += struct.pack("<I", len(ne))
            for d in ne:
                buf += struct.pack("<Q", int(d))
            buf += struct.pack("<IQ", tt, rel_off)
            rel_offsets[name] = rel_off
            nb = self.tensor_nbytes(ne, tt)
            rel_off = ((rel_off + nb) + ALIGN - 1) // ALIGN * ALIGN

        pad = (ALIGN - (len(buf) % ALIGN)) % ALIGN
        buf += b"\x00" * pad
        self.data_start = len(buf)
        total_size = self.data_start + rel_off

        self.f = open(path, "wb")
        self.f.write(buf)
        # Pre-extend file so random/sequential seek writes work cleanly
        if total_size > self.data_start:
            self.f.seek(total_size - 1)
            self.f.write(b"\x00")
        return {name: self.data_start + ro for name, ro in rel_offsets.items()}

    def write_at(self, offset: int, data: bytes | memoryview) -> None:
        self.f.seek(offset)
        self.f.write(data)

    def drop_written(self, offset: int, length: int) -> None:
        """Flush and advise kernel to drop written output pages from page cache (keeps RAM flat)."""
        if self.f is None or length <= 0:
            return
        self.f.flush()
        fd = self.f.fileno()
        try:
            os.fdatasync(fd)
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass

    def close(self) -> None:
        if self.f is not None:
            self.f.flush()
            try:
                fd = self.f.fileno()
                os.fdatasync(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass
            self.f.close()
            self.f = None


# ---------------------------------------------------------------- PLE hash verification
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def compute_ple_multipliers(vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> list[int]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    return [2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1 for i in range(ngram_size)]


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def compute_ple_primes(base: int, n_heads: int, ple_layer_index: int = 0) -> tuple[list[int], list[int]]:
    sizes, offsets = [], []
    off = 0
    for h in range(n_heads):
        target = ple_layer_index * n_heads + h + 1
        cand = base - 1
        found = 0
        while found < target:
            cand += 1
            if _is_prime(cand):
                found += 1
        sizes.append(cand)
        offsets.append(off)
        off += cand
    return sizes, offsets


# ---------------------------------------------------------------- tokenizer loader
def load_tokenizer(src_dir: str, vocab_size: int):
    with open(os.path.join(src_dir, "tokenizer.json"), "r", encoding="utf-8") as f:
        tj = json.load(f)
    tokens = [""] * vocab_size
    ttypes = [TT_UNUSED] * vocab_size
    for tok, idx in tj["model"]["vocab"].items():
        if 0 <= idx < vocab_size:
            tokens[idx] = tok
            ttypes[idx] = TT_NORMAL
    for a in tj.get("added_tokens", []):
        idx = int(a["id"])
        if 0 <= idx < vocab_size:
            tokens[idx] = a["content"]
            ttypes[idx] = TT_CONTROL if a.get("special", False) else TT_USER_DEFINED
    for i in range(vocab_size):
        if ttypes[i] == TT_UNUSED:
            tokens[i] = f"[PAD{i}]"
    merges_raw = tj["model"]["merges"]
    merges = [" ".join(m) if isinstance(m, list) else str(m) for m in merges_raw]

    tmpl_path = os.path.join(src_dir, "chat_template.jinja")
    chat_template = open(tmpl_path, "r", encoding="utf-8").read() if os.path.exists(tmpl_path) else ""
    return tokens, ttypes, merges, chat_template


# ---------------------------------------------------------------- 1. Vision mmproj conversion
def convert_mmproj(repo: SafetensorsRepo, cfg: dict[str, Any], src_dir: str, out_path: str) -> None:
    t0 = time.time()
    vc = cfg["vision_config"]
    pp_path = os.path.join(src_dir, "preprocessor_config.json")
    pp = json.load(open(pp_path, "r", encoding="utf-8")) if os.path.exists(pp_path) else {}
    mean = pp.get("image_mean", [0.5, 0.5, 0.5])
    std = pp.get("image_std", [0.5, 0.5, 0.5])

    w = GGUFWriter()
    w.add_str("general.architecture", "clip")
    w.add_str("general.name", "Agnes-3.1-Pro vision")
    w.add_u32("general.alignment", ALIGN)
    w.add_bool("clip.has_vision_encoder", True)
    w.add_str("clip.projector_type", "qwen3vl_merger")
    w.add_u32("clip.vision.embedding_length", vc["hidden_size"])
    w.add_u32("clip.vision.feed_forward_length", vc["intermediate_size"])
    w.add_u32("clip.vision.block_count", vc["depth"])
    w.add_u32("clip.vision.attention.head_count", vc["num_heads"])
    w.add_u32("clip.vision.patch_size", vc["patch_size"])
    w.add_u32("clip.vision.spatial_merge_size", vc["spatial_merge_size"])
    w.add_u32("clip.vision.projection_dim", vc["out_hidden_size"])
    w.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    w.add_arr("clip.vision.image_mean", T_F32, [float(x) for x in mean])
    w.add_arr("clip.vision.image_std", T_F32, [float(x) for x in std])

    E = vc["hidden_size"]
    P = vc["patch_size"]
    # Patch embed: Conv3d [E, 3, 2, P, P] -> temporal tap 0 and tap 1 [E, 3, P, P]
    jobs: list[tuple[str, str, int, Any]] = []  # (gguf_name, hf_name, ggml_type, transform)
    w.add_tensor("v.patch_embd.weight", [P, P, 3, E], GGML_BF16)
    w.add_tensor("v.patch_embd.weight.1", [P, P, 3, E], GGML_BF16)
    w.add_tensor("v.patch_embd.bias", [E], GGML_F32)
    jobs.append(("v.patch_embd.weight", "model.visual.patch_embed.proj.weight", GGML_BF16, "tap0"))
    jobs.append(("v.patch_embd.weight.1", "model.visual.patch_embed.proj.weight", GGML_BF16, "tap1"))
    jobs.append(("v.patch_embd.bias", "model.visual.patch_embed.proj.bias", GGML_F32, "plain"))

    pos_shp = repo.meta("model.visual.pos_embed.weight")["shape"]
    w.add_tensor("v.position_embd.weight", list(reversed(pos_shp)), GGML_F32)
    jobs.append(("v.position_embd.weight", "model.visual.pos_embed.weight", GGML_F32, "plain"))

    blk_map = [
        ("attn.qkv.weight", "attn_qkv.weight", GGML_BF16),
        ("attn.qkv.bias", "attn_qkv.bias", GGML_F32),
        ("attn.proj.weight", "attn_out.weight", GGML_BF16),
        ("attn.proj.bias", "attn_out.bias", GGML_F32),
        ("mlp.linear_fc1.weight", "ffn_up.weight", GGML_BF16),
        ("mlp.linear_fc1.bias", "ffn_up.bias", GGML_F32),
        ("mlp.linear_fc2.weight", "ffn_down.weight", GGML_BF16),
        ("mlp.linear_fc2.bias", "ffn_down.bias", GGML_F32),
        ("norm1.weight", "ln1.weight", GGML_F32),
        ("norm1.bias", "ln1.bias", GGML_F32),
        ("norm2.weight", "ln2.weight", GGML_F32),
        ("norm2.bias", "ln2.bias", GGML_F32),
    ]
    for il in range(vc["depth"]):
        for hf_leaf, g_leaf, tt in blk_map:
            hf_n = f"model.visual.blocks.{il}.{hf_leaf}"
            g_n = f"v.blk.{il}.{g_leaf}"
            shp = repo.meta(hf_n)["shape"]
            w.add_tensor(g_n, list(reversed(shp)), tt)
            jobs.append((g_n, hf_n, tt, "plain"))

    merger_map = [
        ("model.visual.merger.norm.weight", "v.post_ln.weight", GGML_F32),
        ("model.visual.merger.norm.bias", "v.post_ln.bias", GGML_F32),
        ("model.visual.merger.linear_fc1.weight", "mm.0.weight", GGML_BF16),
        ("model.visual.merger.linear_fc1.bias", "mm.0.bias", GGML_F32),
        ("model.visual.merger.linear_fc2.weight", "mm.2.weight", GGML_BF16),
        ("model.visual.merger.linear_fc2.bias", "mm.2.bias", GGML_F32),
    ]
    for hf_n, g_n, tt in merger_map:
        shp = repo.meta(hf_n)["shape"]
        w.add_tensor(g_n, list(reversed(shp)), tt)
        jobs.append((g_n, hf_n, tt, "plain"))

    offs = w.open(out_path)
    for g_n, hf_n, tt, mode in jobs:
        arr = repo.get(hf_n)
        if mode == "tap0":
            arr = np.ascontiguousarray(arr[:, :, 0, :, :])
        elif mode == "tap1":
            arr = np.ascontiguousarray(arr[:, :, 1, :, :])
        data = as_bf16_bytes(arr) if tt == GGML_BF16 else as_f32_bytes(arr)
        w.write_at(offs[g_n], data)
    w.close()
    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[mmproj] wrote {out_path} ({sz_mb:.1f} MiB) in {time.time() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- 2. External PLE BF16 GGUF (streamed)
def convert_ple(repo: SafetensorsRepo, cfg: dict[str, Any], out_path: str) -> None:
    t0 = time.time()
    tc = cfg["text_config"]
    ple_layer = tc["ple_layer_ids"][0] - 1  # 0-indexed (layer 1)
    prefix = f"model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding."

    shard_keys = []
    i = 0
    while f"{prefix}shard_{i}.weight" in repo.weight_map:
        shard_keys.append(f"{prefix}shard_{i}.weight")
        i += 1
    if not shard_keys:
        raise RuntimeError(f"no PLE ngram_embedding shards found under {prefix}")

    ple_dim = None
    total_rows = 0
    for k in shard_keys:
        m = repo.meta(k)
        assert m["dtype"] == "BF16", f"expected BF16 for {k}, got {m['dtype']}"
        rows, dim = m["shape"]
        if ple_dim is None:
            ple_dim = dim
        assert dim == ple_dim, f"PLE dim mismatch in {k}: {dim} vs {ple_dim}"
        total_rows += rows

    print(f"[ple] streaming {len(shard_keys)} shards -> {total_rows} x {ple_dim} BF16 ({total_rows * ple_dim * 2 / 1e9:.2f} GB)...", flush=True)
    w = GGUFWriter()
    w.add_str("general.architecture", "qwen4exp")
    w.add_str("general.name", "Agnes-3.1-Pro PLE BF16")
    w.add_u32("general.alignment", ALIGN)
    w.add_tensor("per_layer_token_embd.weight", [ple_dim, total_rows], GGML_BF16)
    offs = w.open(out_path)

    cur_off = offs["per_layer_token_embd.weight"]
    w.f.seek(cur_off)
    chunk_bytes = 64 * 1024 * 1024
    written = 0
    for si, k in enumerate(shard_keys):
        sh = repo.shard_for(k)
        file_off, nbytes = sh.raw_bytes_slice(k)
        with open(sh.path, "rb") as sf:
            sf.seek(file_off)
            rem = nbytes
            while rem > 0:
                buf = sf.read(min(chunk_bytes, rem))
                if not buf:
                    raise EOFError(f"unexpected EOF reading {k}")
                w.f.write(buf)
                rem -= len(buf)
                written += len(buf)
        # Drop shard handle promptly
        sh.close()
        if (si + 1) % 16 == 0 or si + 1 == len(shard_keys):
            dt = time.time() - t0
            print(f"[ple] {si + 1}/{len(shard_keys)} shards ({written / 1e9:.2f} GB, {written / max(dt, 1e-3) / 1e9:.2f} GB/s)", flush=True)
    assert written == total_rows * ple_dim * 2, (written, total_rows * ple_dim * 2)
    w.close()
    print(f"[ple] wrote {out_path} ({written / 1e9:.2f} GB) in {time.time() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- 3. Main multi-shard BF16 / Q8_0 GGUF
def convert_main(
    repo: SafetensorsRepo,
    cfg: dict[str, Any],
    src_dir: str,
    out_dir: str,
    n_shards: int,
    expert_type: str = "bf16",
    threads: int = 8,
    low_mem: bool = False,
) -> None:
    t0 = time.time()
    exp_tt = GGML_Q8_0 if expert_type == "q8_0" else GGML_BF16
    tag = "Q8_0" if expert_type == "q8_0" else "BF16"
    file_type = 7 if expert_type == "q8_0" else 32  # MOSTLY_Q8_0 vs MOSTLY_BF16
    model_name = "Agnes-3.1-Pro-Q8_0" if expert_type == "q8_0" else "Agnes-3.1-Pro"
    if expert_type == "q8_0":
        lib = _get_q8_lib()
        print(f"[main] expert quantization: Q8_0 ({'C++/OpenMP' if lib else 'NumPy fallback'}, threads={threads})", flush=True)
    tc = cfg["text_config"]
    n_layer = tc["num_hidden_layers"]
    E = tc["hidden_size"]
    V = tc["vocab_size"]
    H = tc["num_attention_heads"]
    Hkv = tc["num_key_value_heads"]
    D = tc["head_dim"]
    rope = tc["rope_parameters"]
    n_rot = int(D * rope.get("partial_rotary_factor", 1.0))
    nk = tc["linear_num_key_heads"]
    nv = tc["linear_num_value_heads"]
    S = tc["linear_key_head_dim"]
    F_exp = tc["moe_intermediate_size"]
    F_sh = tc["shared_expert_intermediate_size"]
    n_exp = tc["num_experts"]
    ple_layer = tc["ple_layer_ids"][0] - 1  # 0-indexed (layer 1)
    ngram_size = tc["ngram_size"]
    heads_per_ngram = tc["heads_per_ngram"]
    ple_heads = (ngram_size - 1) * heads_per_ngram
    ple_dim = E // ple_heads
    vp = perm_vheads(nk, nv)

    # Read PLE hash arrays from checkpoint and cross-verify against formula
    ple_pfx = f"model.language_model.layers.{ple_layer}.ple.ple_embedding."
    ple_mult = compute_ple_multipliers(V, ngram_size, 0, tc.get("seed", 1234))
    if f"{ple_pfx}layer_multipliers" in repo.weight_map:
        ckpt_mult = [int(x) for x in repo.get(f"{ple_pfx}layer_multipliers").tolist()]
        assert ckpt_mult == ple_mult, f"PLE multipliers mismatch: {ckpt_mult} vs {ple_mult}"
    ple_vocab, ple_offset = compute_ple_primes(tc["ngram_vocab_size_base"], ple_heads, 0)
    if f"{ple_pfx}ngram_heads_vocab_sizes" in repo.weight_map:
        ckpt_v = [int(x) for x in repo.get(f"{ple_pfx}ngram_heads_vocab_sizes").tolist()]
        assert ckpt_v == ple_vocab, f"PLE vocab mismatch: {ckpt_v} vs {ple_vocab}"
    if f"{ple_pfx}ngram_heads_offsets" in repo.weight_map:
        ckpt_o = [int(x) for x in repo.get(f"{ple_pfx}ngram_heads_offsets").tolist()]
        assert ckpt_o == ple_offset, f"PLE offsets mismatch: {ckpt_o} vs {ple_offset}"
    print(f"[main] verified PLE multipliers={ple_mult}, heads={ple_heads}, total_rows={ple_offset[-1] + ple_vocab[-1]}", flush=True)

    # Build per-layer job descriptors: (gguf_name, gguf_ne, ggml_type, kind, hf_name)
    # kind describes exact transform:
    #   "bf16", "f32", "norm_p1", "gdn_qkv", "gdn_vrows", "gdn_out", "gdn_conv", "gdn_v1d", "gdn_a",
    #   "idx_q", "idx_k", "ple_conv", "exp_gate", "exp_up", "exp_down"
    def layer_jobs(il: int) -> list[tuple[str, list[int], int, str, str]]:
        p = f"model.language_model.layers.{il}."
        b = f"blk.{il}."
        is_attn = (il + 1) % tc["full_attention_interval"] == 0
        out: list[tuple[str, list[int], int, str, str]] = []

        def add(gn, hf, tt, kind, ne=None):
            if ne is None:
                ne = list(reversed(repo.meta(hf)["shape"]))
            out.append((gn, ne, tt, kind, hf))

        # Hyper-connections (attn + ffn)
        for hf_sub, g_sub in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
            add(f"{b}{g_sub}_norm.weight", f"{p}{hf_sub}.hc_norm.weight", GGML_F32, "norm_p1")
            add(f"{b}{g_sub}_down.weight", f"{p}{hf_sub}.input_mix_weight_down.weight", GGML_BF16, "bf16")
            add(f"{b}{g_sub}_up.weight", f"{p}{hf_sub}.input_mix_weight_up.weight", GGML_BF16, "bf16")
            add(f"{b}{g_sub}_inject.weight", f"{p}{hf_sub}.block_inject_weight.weight", GGML_BF16, "bf16")

        if is_attn:
            add(f"{b}attn_q.weight", f"{p}self_attn.q_proj.weight", GGML_BF16, "bf16")
            add(f"{b}attn_k.weight", f"{p}self_attn.k_proj.weight", GGML_BF16, "bf16")
            add(f"{b}attn_v.weight", f"{p}self_attn.v_proj.weight", GGML_BF16, "bf16")
            add(f"{b}attn_output.weight", f"{p}self_attn.o_proj.weight", GGML_BF16, "bf16")
            add(f"{b}attn_q_norm.weight", f"{p}self_attn.q_norm.weight", GGML_F32, "norm_p1")
            add(f"{b}attn_k_norm.weight", f"{p}self_attn.k_norm.weight", GGML_F32, "norm_p1")
            idx_q_rows = tc["indexer_n_heads"] * tc["indexer_head_dim"]
            idx_k_rows = tc["indexer_head_dim"]
            add(f"{b}indexer.q_proj.weight", f"{p}self_attn.indexer.index_qk_proj.weight", GGML_BF16, "idx_q", [E, idx_q_rows])
            add(f"{b}indexer.k_proj.weight", f"{p}self_attn.indexer.index_qk_proj.weight", GGML_BF16, "idx_k", [E, idx_k_rows])
            add(f"{b}indexer.q_norm.weight", f"{p}self_attn.indexer.q_layernorm.weight", GGML_F32, "norm_p1")
            add(f"{b}indexer.k_norm.weight", f"{p}self_attn.indexer.k_layernorm.weight", GGML_F32, "norm_p1")
        else:
            add(f"{b}attn_qkv.weight", f"{p}linear_attn.in_proj_qkv.weight", GGML_BF16, "gdn_qkv")
            add(f"{b}attn_gate.weight", f"{p}linear_attn.in_proj_z.weight", GGML_BF16, "gdn_vrows")
            add(f"{b}ssm_beta.weight", f"{p}linear_attn.in_proj_b.weight", GGML_BF16, "gdn_v1d_mat")
            add(f"{b}ssm_alpha.weight", f"{p}linear_attn.in_proj_a.weight", GGML_BF16, "gdn_v1d_mat")
            add(f"{b}ssm_out.weight", f"{p}linear_attn.out_proj.weight", GGML_BF16, "gdn_out")
            C = 2 * nk * S + nv * S
            K = tc["linear_conv_kernel_dim"]
            add(f"{b}ssm_conv1d.weight", f"{p}linear_attn.conv1d.weight", GGML_F32, "gdn_conv", [K, C])
            add(f"{b}ssm_dt.bias", f"{p}linear_attn.dt_bias", GGML_F32, "gdn_v1d")
            add(f"{b}ssm_a", f"{p}linear_attn.A_log", GGML_F32, "gdn_a")
            # AgnesProTextRMSNormGated initializes at 1.0 -> NO +1.0!
            add(f"{b}ssm_norm.weight", f"{p}linear_attn.norm.weight", GGML_F32, "f32")

        if il == ple_layer:
            add(f"{b}ple_key.weight", f"{p}ple.key_proj.weight", GGML_BF16, "bf16")
            add(f"{b}ple_value.weight", f"{p}ple.value_proj.weight", GGML_BF16, "bf16")
            add(f"{b}ple_norm_key.weight", f"{p}ple.norm_key.weight", GGML_F32, "norm_p1")
            add(f"{b}ple_norm_query.weight", f"{p}ple.norm_query.weight", GGML_F32, "norm_p1")
            add(f"{b}ple_norm_conv.weight", f"{p}ple.norm_conv.weight", GGML_F32, "norm_p1")
            add(f"{b}ple_conv1d.weight", f"{p}ple.conv1d.weight", GGML_F32, "ple_conv", [tc["ple_conv_kernel_size"], tc["hc_count"] * E])

        # MoE: router + shared expert (full precision) + routed experts (BF16 or Q8_0)
        add(f"{b}ffn_gate_inp.weight", f"{p}mlp.gate.weight", GGML_F32, "f32")
        add(f"{b}ffn_gate_inp_shexp.weight", f"{p}mlp.shared_expert_gate.weight", GGML_F32, "f32")
        add(f"{b}ffn_gate_shexp.weight", f"{p}mlp.shared_expert.gate_proj.weight", GGML_BF16, "bf16")
        add(f"{b}ffn_up_shexp.weight", f"{p}mlp.shared_expert.up_proj.weight", GGML_BF16, "bf16")
        add(f"{b}ffn_down_shexp.weight", f"{p}mlp.shared_expert.down_proj.weight", GGML_BF16, "bf16")
        add(f"{b}ffn_gate_exps.weight", f"{p}mlp.experts.gate_up_proj", exp_tt, "exp_gate", [E, F_exp, n_exp])
        add(f"{b}ffn_up_exps.weight", f"{p}mlp.experts.gate_up_proj", exp_tt, "exp_up", [E, F_exp, n_exp])
        add(f"{b}ffn_down_exps.weight", f"{p}mlp.experts.down_proj", exp_tt, "exp_down", [F_exp, E, n_exp])
        return out

    global_jobs = [
        ("token_embd.weight", list(reversed(repo.meta("model.language_model.embed_tokens.weight")["shape"])), GGML_BF16, "bf16", "model.language_model.embed_tokens.weight"),
        ("output_hc_norm.weight", list(reversed(repo.meta("model.language_model.hyper_connection_mixer.hc_norm.weight")["shape"])), GGML_F32, "norm_p1", "model.language_model.hyper_connection_mixer.hc_norm.weight"),
        ("output_hc_down.weight", list(reversed(repo.meta("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")["shape"])), GGML_BF16, "bf16", "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"),
        ("output_hc_up.weight", list(reversed(repo.meta("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")["shape"])), GGML_BF16, "bf16", "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"),
        ("output.weight", list(reversed(repo.meta("lm_head.weight")["shape"])), GGML_BF16, "bf16", "lm_head.weight"),
    ]

    # Partition layers evenly across n_shards
    shard_plans: list[list[tuple[str, list[int], int, str, str]]] = [[] for _ in range(n_shards)]
    shard_plans[0].extend(global_jobs)
    for il in range(n_layer):
        si = min(n_shards - 1, il * n_shards // n_layer)
        shard_plans[si].extend(layer_jobs(il))
    total_tensors = sum(len(sp) for sp in shard_plans)
    print(f"[main] planning {total_tensors} tensors across {n_shards} shards...", flush=True)

    tokens, ttypes, merges, chat_template = load_tokenizer(src_dir, V)
    A = "qwen4exp"

    # Reusable ~27 MiB output buffer for batched Q8_0 expert quantization (zero per-expert allocations)
    q8_exp_bytes = (F_exp * E // 32) * 34
    q8_batch = min(16, n_exp)
    q8_buf = np.empty(q8_batch * q8_exp_bytes, dtype=np.uint8) if exp_tt == GGML_Q8_0 else None

    def write_exp_q8(w: GGUFWriter, offset: int, arr: np.ndarray, slc: str) -> int:
        w.f.seek(offset)
        written = 0
        e = 0
        while e < n_exp:
            n = min(q8_batch, n_exp - e)
            for j in range(n):
                sub = arr[e + j, :F_exp, :] if slc == "gate" else (arr[e + j, F_exp:, :] if slc == "up" else arr[e + j])
                q8_0_from_bf16_into(sub, q8_buf[j * q8_exp_bytes : (j + 1) * q8_exp_bytes], threads=threads)
            nb = n * q8_exp_bytes
            w.f.write(memoryview(q8_buf)[:nb])
            written += nb
            e += n
        return written

    def write_tensor_job(w: GGUFWriter, offset: int, ne: list[int], tt: int, kind: str, hf: str) -> None:
        arr = repo.get(hf)
        expect = GGUFWriter.tensor_nbytes(ne, tt)
        if kind == "bf16":
            data = as_bf16_bytes(arr)
        elif kind == "f32":
            data = as_f32_bytes(arr)
        elif kind == "norm_p1":
            data = np.ascontiguousarray(to_f32(arr) + 1.0, dtype=np.float32).tobytes()
        elif kind == "idx_q":
            q_rows = tc["indexer_n_heads"] * tc["indexer_head_dim"]
            data = as_bf16_bytes(arr[:q_rows, :])
        elif kind == "idx_k":
            q_rows = tc["indexer_n_heads"] * tc["indexer_head_dim"]
            data = as_bf16_bytes(arr[q_rows:, :])
        elif kind == "gdn_qkv":
            out = np.array(arr, copy=True)
            v0 = 2 * nk * S
            v = out[v0:, :].reshape(nv, S, E)[vp].reshape(nv * S, E)
            out[v0:, :] = v
            data = as_bf16_bytes(out)
        elif kind == "gdn_vrows":
            out = arr.reshape(nv, S, E)[vp].reshape(nv * S, E)
            data = as_bf16_bytes(out)
        elif kind == "gdn_v1d_mat":
            out = arr[vp, :]
            data = as_bf16_bytes(out)
        elif kind == "gdn_out":
            out = arr.reshape(E, nv, S)[:, vp, :].reshape(E, nv * S)
            data = as_bf16_bytes(out)
        elif kind == "gdn_conv":
            f = to_f32(arr).reshape(-1, tc["linear_conv_kernel_dim"]).copy()
            v0 = 2 * nk * S
            f[v0:, :] = f[v0:, :].reshape(nv, S, -1)[vp].reshape(nv * S, -1)
            data = np.ascontiguousarray(f, dtype=np.float32).tobytes()
        elif kind == "gdn_v1d":
            data = np.ascontiguousarray(to_f32(arr)[vp], dtype=np.float32).tobytes()
        elif kind == "gdn_a":
            data = np.ascontiguousarray(-np.exp(to_f32(arr))[vp], dtype=np.float32).tobytes()
        elif kind == "ple_conv":
            f = to_f32(arr).reshape(tc["hc_count"] * E, tc["ple_conv_kernel_size"])
            data = np.ascontiguousarray(f, dtype=np.float32).tobytes()
        elif kind == "exp_gate":
            if tt == GGML_Q8_0:
                written = write_exp_q8(w, offset, arr, "gate")
                assert written == expect, f"{hf} ({kind}): got {written}, expected {expect}"
            else:
                w.f.seek(offset)
                for e in range(n_exp):
                    w.f.write(as_bf16_bytes(arr[e, :F_exp, :]))
            if low_mem:
                w.drop_written(offset, expect)
            return
        elif kind == "exp_up":
            if tt == GGML_Q8_0:
                written = write_exp_q8(w, offset, arr, "up")
                assert written == expect, f"{hf} ({kind}): got {written}, expected {expect}"
            else:
                w.f.seek(offset)
                for e in range(n_exp):
                    w.f.write(as_bf16_bytes(arr[e, F_exp:, :]))
            if low_mem:
                w.drop_written(offset, expect)
            return
        elif kind == "exp_down":
            if tt == GGML_Q8_0:
                written = write_exp_q8(w, offset, arr, "down")
                assert written == expect, f"{hf} ({kind}): got {written}, expected {expect}"
            elif arr.dtype == np.uint16:
                w.f.seek(offset)
                for e in range(n_exp):
                    w.f.write(np.ascontiguousarray(arr[e]).tobytes())
            else:
                w.write_at(offset, as_bf16_bytes(arr))
            if low_mem:
                w.drop_written(offset, expect)
                # Evict source safetensors mmap pages after each layer so page cache stays flat
                repo.close_all()
            return
        else:
            raise ValueError(f"unknown kind {kind}")
        assert len(data) == expect, f"{hf} ({kind}): got {len(data)} bytes, expected {expect}"
        w.write_at(offset, data)

    layers_done = 0
    for si in range(n_shards):
        ts = time.time()
        out_path = os.path.join(out_dir, f"Agnes-3.1-Pro-{tag}-{si + 1:05d}-of-{n_shards:05d}.gguf")
        w = GGUFWriter()
        w.add_str("general.architecture", A)
        w.add_str("general.name", model_name)
        w.add_u32("general.alignment", ALIGN)
        w.add_u32("general.file_type", file_type)
        w.add_u16("split.no", si)
        w.add_u16("split.count", n_shards)
        w.add_i32("split.tensors.count", total_tensors)
        if si == 0:
            w.add_u32(f"{A}.block_count", n_layer)
            w.add_u32(f"{A}.context_length", tc["max_position_embeddings"])
            w.add_u32(f"{A}.embedding_length", E)
            w.add_u32(f"{A}.attention.head_count", H)
            w.add_u32(f"{A}.attention.head_count_kv", Hkv)
            w.add_u32(f"{A}.attention.key_length", D)
            w.add_u32(f"{A}.attention.value_length", D)
            w.add_u32(f"{A}.rope.dimension_count", n_rot)
            w.add_f32(f"{A}.rope.freq_base", float(rope["rope_theta"]))
            w.add_arr(f"{A}.rope.dimension_sections", T_I32, [int(x) for x in rope["mrope_section"]])
            if rope.get("rope_type") == "yarn":
                factor = float(rope["factor"])
                w.add_str(f"{A}.rope.scaling.type", "yarn")
                w.add_f32(f"{A}.rope.scaling.factor", factor)
                w.add_u32(f"{A}.rope.scaling.original_context_length", int(rope["original_max_position_embeddings"]))
                w.add_f32(f"{A}.rope.scaling.yarn_beta_fast", float(rope.get("beta_fast", 32.0)))
                w.add_f32(f"{A}.rope.scaling.yarn_beta_slow", float(rope.get("beta_slow", 1.0)))
                mscale = float(rope.get("attention_factor", 0.1 * math.log(factor) + 1.0))
                w.add_f32(f"{A}.rope.scaling.attention_factor", mscale)
            w.add_f32(f"{A}.attention.layer_norm_rms_epsilon", float(tc["rms_norm_eps"]))
            w.add_u32(f"{A}.expert_count", n_exp)
            w.add_u32(f"{A}.expert_used_count", tc["num_experts_per_tok"])
            w.add_u32(f"{A}.expert_feed_forward_length", F_exp)
            w.add_u32(f"{A}.expert_shared_feed_forward_length", F_sh)
            w.add_f32(f"{A}.expert_weights_scale", 0.0)
            w.add_u32(f"{A}.ssm.conv_kernel", tc["linear_conv_kernel_dim"])
            w.add_u32(f"{A}.ssm.state_size", S)
            w.add_u32(f"{A}.ssm.group_count", nk)
            w.add_u32(f"{A}.ssm.time_step_rank", nv)
            w.add_u32(f"{A}.ssm.inner_size", nv * S)
            w.add_u32(f"{A}.full_attention_interval", tc["full_attention_interval"])
            w.add_u32(f"{A}.hyper_connection.count", tc["hc_count"])
            w.add_u32(f"{A}.hyper_connection.low_rank", tc["hc_lowrank"])
            w.add_u32(f"{A}.attention.indexer.head_count", tc["indexer_n_heads"])
            w.add_u32(f"{A}.attention.indexer.key_length", tc["indexer_head_dim"])
            w.add_u32(f"{A}.attention.indexer.top_k", tc["indexer_budget"])
            ratios = [tc["indexer_compress_ratio"] if ((il + 1) % tc["full_attention_interval"] == 0) else 0 for il in range(n_layer)]
            w.add_arr(f"{A}.attention.compress_ratios", T_I32, ratios)
            # PLE metadata
            w.add_arr(f"{A}.ple.layers", T_I32, [ple_layer])
            w.add_u32(f"{A}.ple.ngram_size", ngram_size)
            w.add_u32(f"{A}.ple.heads_per_ngram", heads_per_ngram)
            w.add_u32(f"{A}.ple.conv_kernel", tc["ple_conv_kernel_size"])
            w.add_u32(f"{A}.ple.eos_token_id", int(tc["eos_token_id"]))
            w.add_u32(f"{A}.ple.image_token_id", int(cfg.get("image_token_id", 248056)))
            w.add_u32(f"{A}.embedding_length_per_layer_input", ple_dim)
            w.add_arr(f"{A}.ple.layer_multipliers", T_U64, ple_mult)
            w.add_arr(f"{A}.ple.head_offsets", T_U64, ple_offset)
            w.add_arr(f"{A}.ple.head_vocab_sizes", T_U64, ple_vocab)
            # Tokenizer metadata (exact Qwen4 / Agnes byte-level BPE)
            w.add_str("tokenizer.ggml.model", "gpt2")
            w.add_str("tokenizer.ggml.pre", "qwen4")
            w.add_arr("tokenizer.ggml.tokens", T_STR, tokens)
            w.add_arr("tokenizer.ggml.token_type", T_I32, ttypes)
            w.add_arr("tokenizer.ggml.merges", T_STR, merges)
            w.add_u32("tokenizer.ggml.eos_token_id", 248046)      # <|im_end|>
            w.add_u32("tokenizer.ggml.eot_token_id", 248046)      # <|im_end|>
            w.add_u32("tokenizer.ggml.padding_token_id", 248044)  # <|endoftext|>
            w.add_bool("tokenizer.ggml.add_bos_token", False)
            w.add_bool("tokenizer.ggml.add_eos_token", False)
            if chat_template:
                w.add_str("tokenizer.chat_template", chat_template)

        for gn, ne, tt, _, _ in shard_plans[si]:
            w.add_tensor(gn, ne, tt)
        offs = w.open(out_path)
        for gn, ne, tt, kind, hf in shard_plans[si]:
            write_tensor_job(w, offs[gn], ne, tt, kind, hf)
            if kind == "exp_down":
                layers_done += 1
                if layers_done % 4 == 0 or layers_done == n_layer:
                    print(f"[main] layer {layers_done}/{n_layer} ({time.time() - t0:.1f}s elapsed)", flush=True)
        w.close()
        repo.close_all()
        sz_gb = os.path.getsize(out_path) / 1e9
        print(f"[main] shard {si + 1}/{n_shards}: {out_path} ({sz_gb:.2f} GB, {len(shard_plans[si])} tensors) in {time.time() - ts:.1f}s", flush=True)
    print(f"[main] all {n_shards} shards complete in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Agnes-3.1-Pro safetensors -> BF16 or Q8_0-experts bnk GGUF")
    ap.add_argument("--src", required=True, help="Directory with downloaded Agnes-3.1-Pro safetensors & config.json")
    ap.add_argument("--out-dir", required=True, help="Output directory on NVMe for GGUF files")
    ap.add_argument("--shards", type=int, default=8, help="Number of main GGUF shards (default 8)")
    ap.add_argument("--expert-type", choices=["bf16", "q8_0"], default="bf16", help="Routed expert tensor type (default bf16)")
    ap.add_argument("--threads", type=int, default=16, help="Worker threads for Q8_0 quantization (default 16)")
    ap.add_argument("--low-mem", action="store_true", help="Evict page cache after every tensor/layer (for tight-RAM hosts)")
    ap.add_argument("--only", choices=["all", "mmproj", "ple", "main"], default="all")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = json.load(open(os.path.join(args.src, "config.json"), "r", encoding="utf-8"))
    repo = SafetensorsRepo(args.src)
    try:
        if args.only in ("all", "mmproj"):
            convert_mmproj(repo, cfg, args.src, os.path.join(args.out_dir, "mmproj-Agnes-3.1-Pro-BF16.gguf"))
            repo.close_all()
        if args.only in ("all", "ple"):
            convert_ple(repo, cfg, os.path.join(args.out_dir, "Agnes-3.1-Pro-PLE-BF16.gguf"))
            repo.close_all()
        if args.only in ("all", "main"):
            convert_main(
                repo, cfg, args.src, args.out_dir, args.shards,
                expert_type=args.expert_type, threads=args.threads, low_mem=args.low_mem,
            )
    finally:
        repo.close_all()


if __name__ == "__main__":
    main()
