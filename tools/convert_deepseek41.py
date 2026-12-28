#!/usr/bin/env python3
"""Convert HuggingFace DeepSeek-V4.1-Flash checkpoints to native MXFP4 GGUF (architecture deepseek41).

Supports both local HuggingFace directories (--hf-dir) and low-disk streaming directly from
HuggingFace Hub (--hf-repo deepseek-ai/DeepSeek-V4.1-Flash-1214 --delete-shards), writing
multi-shard GGUFs readable directly by bnk.

Key properties:
  - Routed experts (w1/w2/w3): lossless bit-repack from HF MXFP4 (I8 + F8_E8M0) to ggml MXFP4.
  - FP8 E4M3 + UE8M0 dense projections (32x32 or 128x128 block scales): dequantized to FP32 and
    written as Q8_0 (default, ~1 B/param, maximizes expert VRAM cache) or BF16 (--dense-type bf16).
  - Engram non-table weights (engram.q_weight, k_weight, wkv) are fetched via HTTP Range requests
    in --hf-repo mode so the ~200 GB engram.embed shards do not need to be downloaded when reusing
    an existing DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf file (--meta-from).
  - Optionally writes exp_probs_b_vl.f32 (--vl-bias-out) for vision routing.

Examples:
  # Stream DeepSeek-V4.1-Flash-1214 directly from HF to 7 MXFP4 GGUF shards, reusing tokenizer & Engram metadata:
  ~/.cache/bnk/convert-venv/bin/python tools/convert_deepseek41.py \\
      --hf-repo deepseek-ai/DeepSeek-V4.1-Flash-1214 \\
      --meta-from /path/to/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf \\
      --engram-file DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf \\
      --out /path/to/out/DeepSeek-V4.1-Flash-1214-MXFP4.gguf \\
      --vl-bias-out /path/to/out/exp_probs_b_vl.f32 \\
      --cache-dir /tmp/ds41-shards --delete-shards --resume

  # Convert a local HF directory into a single GGUF (useful for testing):
  ~/.cache/bnk/convert-venv/bin/python tools/convert_deepseek41.py \\
      --hf-dir /path/to/hf --out /path/to/model.gguf --layers-per-shard 0
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import shutil
import struct
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
try:
    from huggingface_hub import hf_hub_download as _hf_hub_download
except ImportError:
    _hf_hub_download = None

try:
    import gguf
except ImportError:
    fallback = os.path.expanduser("~/.cache/bnk/llama.cpp/gguf-py")
    if os.path.isdir(fallback):
        sys.path.insert(0, fallback)
        import gguf
    else:
        raise


# --------------------------------------------------------------------------- FP8 / BF16 / MXFP4 math
def _build_fp8_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0x0F
        m = b & 0x07
        if e == 15 and m == 7:
            lut[b] = np.nan
        elif e == 0:
            lut[b] = s * (m / 8.0) * (2.0 ** -6)
        else:
            lut[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3fn_lut()


def bf16_bytes_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    # Round-to-nearest-even matching PyTorch/ggml BF16 conversion.
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    u32 = u32 + (np.uint32(0x7FFF) + lsb)
    return (u32 >> 16).astype(np.uint16)


def dequant_fp8_e4m3_ue8m0(weight_u8: np.ndarray, scale_u8: np.ndarray, block_size: tuple[int, int] | None = None) -> np.ndarray:
    out_f, in_f = weight_u8.shape
    sr, sc = scale_u8.shape
    if block_size is not None:
        br, bc = block_size
    else:
        br = (out_f + sr - 1) // sr
        bc = (in_f + sc - 1) // sc
    scale_f = np.exp2(scale_u8.astype(np.float32) - 127.0)
    scale_f = np.repeat(np.repeat(scale_f, br, axis=0), bc, axis=1)[:out_f, :in_f]
    return FP8_E4M3_LUT[weight_u8] * scale_f


def repack_mxfp4_np(packed_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Lossless repack from HF MXFP4 (adjacent nibbles + E8M0 scale) to ggml block_mxfp4 (split-half nibbles)."""
    p = np.ascontiguousarray(packed_u8).view(np.uint8)
    s = np.ascontiguousarray(scale_u8).view(np.uint8)
    rows, packed_cols = p.shape
    cols = packed_cols * 2
    if cols % 32 != 0:
        raise ValueError(f"MXFP4 cols={cols} is not divisible by 32")
    n_blocks = cols // 32
    if s.shape != (rows, n_blocks):
        raise ValueError(f"MXFP4 scale shape {s.shape} != {(rows, n_blocks)}")
    src = p.reshape(rows, n_blocks, 16)
    vals = np.empty((rows, n_blocks, 32), dtype=np.uint8)
    vals[:, :, 0::2] = src & 0x0F
    vals[:, :, 1::2] = (src >> 4) & 0x0F
    qs = vals[:, :, :16] | (vals[:, :, 16:] << 4)
    out = np.empty((rows, n_blocks, 17), dtype=np.uint8)
    out[:, :, 0] = s
    out[:, :, 1:] = qs
    return out.reshape(rows, n_blocks * 17)


def quantize_tensor(arr_f32: np.ndarray, qtype: gguf.GGMLQuantizationType) -> np.ndarray:
    arr_f32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if qtype == gguf.GGMLQuantizationType.F32:
        return arr_f32
    if qtype == gguf.GGMLQuantizationType.F16:
        return arr_f32.astype(np.float16)
    if qtype == gguf.GGMLQuantizationType.BF16:
        return f32_to_bf16_u16(arr_f32).view(np.uint8).reshape(*arr_f32.shape[:-1], arr_f32.shape[-1] * 2)
    return gguf.quants.quantize(arr_f32, qtype)


# --------------------------------------------------------------------------- Safetensors reader (local + HTTP Range)
_ST_ITEMSIZE = {
    "F64": 8, "I64": 8, "U64": 8,
    "F32": 4, "I32": 4, "U32": 4,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "BOOL": 1,
}


class SafetensorsHeader:
    """Minimal safetensors reader supporting local mmap/seek and HTTP Range requests without torch."""

    def __init__(self, path: str | None = None, url: str | None = None, token: str | None = None):
        self.path = path
        self.url = url
        self.token = token
        if path is not None:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.header = json.loads(f.read(n))
            self.data_base = 8 + n
        else:
            assert url is not None
            n = struct.unpack("<Q", self._http_get((0, 7)))[0]
            self.header = json.loads(self._http_get((8, 8 + n - 1)))
            self.data_base = 8 + n

    def _http_get(self, rng: tuple[int, int] | None = None, tries: int = 6) -> bytes:
        assert self.url is not None
        for t in range(tries):
            try:
                req = urllib.request.Request(self.url)
                if self.token:
                    req.add_header("Authorization", f"Bearer {self.token}")
                if rng is not None:
                    req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
                with urllib.request.urlopen(req, timeout=180) as r:
                    return r.read()
            except Exception:
                if t == tries - 1:
                    raise
                time.sleep(2 * (t + 1))
        raise RuntimeError("unreachable")

    def read_raw(self, name: str) -> tuple[str, list[int], bytes]:
        meta = self.header[name]
        dtype = meta["dtype"]
        shape = list(meta["shape"])
        a, b = meta["data_offsets"]
        if self.path is not None:
            with open(self.path, "rb") as f:
                f.seek(self.data_base + a)
                data = f.read(b - a)
        else:
            data = self._http_get((self.data_base + a, self.data_base + b - 1))
        if len(data) != b - a:
            raise IOError(f"short read for {name}: got {len(data)}, expected {b - a}")
        return dtype, shape, data


class SourceStore:
    """Provides named tensors from either a local HF directory or a remote HF repo (shard download + range fallback)."""

    def __init__(self, hf_dir: str | None, hf_repo: str | None, cache_dir: str | None,
                 delete_shards: bool, token: str | None):
        self.hf_dir = Path(hf_dir) if hf_dir else None
        self.hf_repo = hf_repo
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.delete_shards = delete_shards
        self.token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self.base_url = f"https://huggingface.co/{hf_repo}/resolve/main/" if hf_repo else None
        self._headers: dict[str, SafetensorsHeader] = {}
        self._downloaded: set[str] = set()
        self._dl_lock = threading.Lock()
        self._dl_futures: dict[str, concurrent.futures.Future] = {}
        self._dl_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2) if hf_repo else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.config = json.loads(self.read_meta_file("config.json"))
        self.weight_map: dict[str, str] = {}
        if self.hf_dir and (self.hf_dir / "model.safetensors").is_file() and not (self.hf_dir / "model.safetensors.index.json").is_file():
            st = SafetensorsHeader(path=str(self.hf_dir / "model.safetensors"))
            self._headers["model.safetensors"] = st
            for k in st.header:
                if k != "__metadata__":
                    self.weight_map[k] = "model.safetensors"
        else:
            idx = json.loads(self.read_meta_file("model.safetensors.index.json"))
            self.weight_map = idx["weight_map"]

    def read_meta_file(self, name: str) -> bytes:
        if self.hf_dir is not None:
            return (self.hf_dir / name).read_bytes()
        assert self.base_url is not None
        if self.cache_dir and (self.cache_dir / name).is_file():
            return (self.cache_dir / name).read_bytes()
        url = self.base_url + name
        for t in range(6):
            try:
                req = urllib.request.Request(url)
                if self.token:
                    req.add_header("Authorization", f"Bearer {self.token}")
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if self.cache_dir:
                    (self.cache_dir / name).write_bytes(data)
                return data
            except Exception:
                if t == 5:
                    raise
                time.sleep(2 * (t + 1))
        raise RuntimeError("unreachable")

    def has_meta_file(self, name: str) -> bool:
        if self.hf_dir is not None:
            return (self.hf_dir / name).is_file()
        try:
            self.read_meta_file(name)
            return True
        except Exception:
            return False

    def prefetch_shard(self, shard: str) -> None:
        if self.hf_dir is not None or self._dl_pool is None:
            return
        with self._dl_lock:
            if shard in self._dl_futures:
                return
            dst = self.cache_dir / shard if self.cache_dir else None
            if dst and dst.is_file():
                return
            self._dl_futures[shard] = self._dl_pool.submit(self._download_shard_impl, shard)

    def _download_shard(self, shard: str) -> Path:
        with self._dl_lock:
            fut = self._dl_futures.get(shard)
        if fut is not None:
            p = fut.result()
            with self._dl_lock:
                self._dl_futures.pop(shard, None)
            return p
        return self._download_shard_impl(shard)

    def _download_shard_impl(self, shard: str) -> Path:
        assert self.cache_dir is not None and self.base_url is not None
        dst = self.cache_dir / shard
        if dst.is_file():
            return dst
        print(f"  downloading {shard} ...", flush=True)
        t0 = time.time()
        for attempt in range(6):
            try:
                if _hf_hub_download is not None and self.hf_repo:
                    out = _hf_hub_download(
                        repo_id=self.hf_repo,
                        filename=shard,
                        local_dir=str(self.cache_dir),
                        token=self.token,
                    )
                    dst = Path(out)
                else:
                    part = self.cache_dir / (shard + ".part")
                    url = self.base_url + shard
                    req = urllib.request.Request(url)
                    if self.token:
                        req.add_header("Authorization", f"Bearer {self.token}")
                    with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
                        while True:
                            chunk = r.read(8 * 1024 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                    os.replace(part, dst)
                with self._dl_lock:
                    self._downloaded.add(shard)
                dt = time.time() - t0
                mb = dst.stat().st_size / 1048576.0
                print(f"  downloaded {shard} ({mb:.0f} MiB in {dt:.1f}s, {mb/max(dt,1e-3):.0f} MiB/s)", flush=True)
                return dst
            except Exception as e:
                print(f"  retry {attempt+1} for {shard}: {e}", flush=True)
                if attempt == 5:
                    raise
                time.sleep(3 * (attempt + 1))
        raise RuntimeError("unreachable")

    def _get_header(self, shard: str, range_only: bool = False) -> SafetensorsHeader:
        if shard in self._headers:
            return self._headers[shard]
        if self.hf_dir is not None:
            st = SafetensorsHeader(path=str(self.hf_dir / shard))
        elif range_only:
            assert self.base_url is not None
            st = SafetensorsHeader(url=self.base_url + shard, token=self.token)
        else:
            p = self._download_shard(shard)
            st = SafetensorsHeader(path=str(p))
        self._headers[shard] = st
        return st

    def release_shards(self, shards: set[str]) -> None:
        for sh in shards:
            self._headers.pop(sh, None)
            if self.delete_shards and sh in self._downloaded and self.cache_dir is not None:
                p = self.cache_dir / sh
                if p.is_file():
                    p.unlink()
                self._downloaded.discard(sh)

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def read_tensor(self, name: str, range_only: bool = False) -> tuple[str, list[int], bytes]:
        shard = self.weight_map[name]
        st = self._get_header(shard, range_only=range_only)
        return st.read_raw(name)

    def read_as_f32(self, name: str, block_size: tuple[int, int] | None = None, range_only: bool = False) -> np.ndarray:
        dtype, shape, data = self.read_tensor(name, range_only=range_only)
        if dtype == "F32":
            return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
        if dtype == "BF16":
            return bf16_bytes_to_f32(np.frombuffer(data, dtype=np.uint16).reshape(shape))
        if dtype == "F16":
            return np.frombuffer(data, dtype=np.float16).reshape(shape).astype(np.float32)
        if dtype == "F8_E4M3":
            scale_name = name[:-7] + ".scale" if name.endswith(".weight") else name + ".scale"
            sdtype, sshape, sdata = self.read_tensor(scale_name, range_only=range_only)
            if sdtype not in ("F8_E8M0", "U8"):
                raise ValueError(f"unexpected scale dtype {sdtype} for {scale_name}")
            w_u8 = np.frombuffer(data, dtype=np.uint8).reshape(shape)
            s_u8 = np.frombuffer(sdata, dtype=np.uint8).reshape(sshape)
            return dequant_fp8_e4m3_ue8m0(w_u8, s_u8, block_size=block_size)
        raise ValueError(f"unsupported dtype {dtype} for {name}")

    def read_bf16_raw(self, name: str, range_only: bool = False) -> tuple[list[int], np.ndarray]:
        dtype, shape, data = self.read_tensor(name, range_only=range_only)
        if dtype == "BF16":
            return shape, np.frombuffer(data, dtype=np.uint8).reshape(*shape[:-1], shape[-1] * 2).copy()
        arr = self.read_as_f32(name, range_only=range_only)
        return list(arr.shape), quantize_tensor(arr, gguf.GGMLQuantizationType.BF16)


# --------------------------------------------------------------------------- Metadata & tokenizer helpers
def parse_qtype(name: str) -> gguf.GGMLQuantizationType:
    m = {
        "q8_0": gguf.GGMLQuantizationType.Q8_0,
        "bf16": gguf.GGMLQuantizationType.BF16,
        "f16": gguf.GGMLQuantizationType.F16,
        "f32": gguf.GGMLQuantizationType.F32,
    }
    if name.lower() not in m:
        raise ValueError(f"unsupported type {name!r}; expected one of {sorted(m)}")
    return m[name.lower()]


def add_kv_from_reader(writer: gguf.GGUFWriter, reader: gguf.GGUFReader, key: str) -> bool:
    if key not in reader.fields:
        return False
    f = reader.fields[key]
    val = f.contents()
    t0 = f.types[0]
    if t0 == gguf.GGUFValueType.ARRAY:
        writer.add_array(key, val)
    elif t0 == gguf.GGUFValueType.STRING:
        writer.add_string(key, str(val))
    elif t0 == gguf.GGUFValueType.BOOL:
        writer.add_bool(key, bool(val))
    elif t0 == gguf.GGUFValueType.UINT32:
        writer.add_uint32(key, int(val))
    elif t0 == gguf.GGUFValueType.INT32:
        writer.add_int32(key, int(val))
    elif t0 == gguf.GGUFValueType.FLOAT32:
        writer.add_float32(key, float(val))
    elif t0 == gguf.GGUFValueType.UINT64:
        writer.add_uint64(key, int(val))
    elif t0 == gguf.GGUFValueType.UINT16:
        writer.add_uint16(key, int(val))
    else:
        raise ValueError(f"unsupported GGUF KV type {f.types} for {key}")
    return True


def add_tokenizer_from_hf(writer: gguf.GGUFWriter, store: SourceStore, tc: dict[str, Any]) -> None:
    vocab_size = int(tc["vocab_size"])
    if store.has_meta_file("tokenizer.json"):
        tok = json.loads(store.read_meta_file("tokenizer.json"))
        vocab_map = tok.get("model", {}).get("vocab", {})
        inv = {int(v): k for k, v in vocab_map.items()}
        special = {}
        for item in tok.get("added_tokens", []):
            inv[int(item["id"])] = item["content"]
            if item.get("special"):
                special[int(item["id"])] = True
        tokens = [inv.get(i, f"[PAD{i}]") for i in range(vocab_size)]
        ttypes = [
            gguf.TokenType.CONTROL if i in special else (gguf.TokenType.UNUSED if i not in inv else gguf.TokenType.NORMAL)
            for i in range(vocab_size)
        ]
        merges = tok.get("model", {}).get("merges", [])
        merges = [" ".join(m) if isinstance(m, list) else str(m) for m in merges]
        writer.add_tokenizer_model("gpt2")
        writer.add_tokenizer_pre("joyai-llm")
        writer.add_token_list(tokens)
        writer.add_token_types(ttypes)
        if merges:
            writer.add_token_merges(merges)
    else:
        tokens = [f"tok{i}" for i in range(vocab_size)]
        writer.add_tokenizer_model("gpt2")
        writer.add_token_list(tokens)
        writer.add_token_types([gguf.TokenType.NORMAL] * vocab_size)
    cfg = store.config
    writer.add_bos_token_id(int(cfg.get("bos_token_id", 0)))
    writer.add_eos_token_id(int(cfg.get("eos_token_id", 1)))
    writer.add_pad_token_id(int(cfg.get("pad_token_id", cfg.get("eos_token_id", 1))))
    if store.has_meta_file("tokenizer_config.json"):
        tcfg = json.loads(store.read_meta_file("tokenizer_config.json"))
        writer.add_add_bos_token(bool(tcfg.get("add_bos_token", False)))
        writer.add_add_eos_token(bool(tcfg.get("add_eos_token", False)))
        if tcfg.get("chat_template"):
            writer.add_chat_template(tcfg["chat_template"])


def write_model_metadata(writer: gguf.GGUFWriter, store: SourceStore, model_name: str,
                         meta_reader: gguf.GGUFReader | None, engram_file: str | None) -> None:
    cfg = store.config
    tc = cfg.get("text_config", cfg)
    n_layer = int(tc["num_hidden_layers"])
    arch = "deepseek41"

    writer.add_name(model_name)
    writer.add_string("general.type", "model")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_MXFP4_MOE)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    writer.add_uint32(f"{arch}.block_count", n_layer)
    writer.add_uint32(f"{arch}.context_length", int(tc.get("max_position_embeddings", 1048576)))
    writer.add_uint32(f"{arch}.embedding_length", int(tc["hidden_size"]))
    writer.add_uint32(f"{arch}.attention.head_count", int(tc["num_attention_heads"]))
    writer.add_uint32(f"{arch}.attention.head_count_kv", int(tc.get("num_key_value_heads", 1)))
    writer.add_uint32(f"{arch}.attention.key_length", int(tc["head_dim"]))
    writer.add_uint32(f"{arch}.attention.value_length", int(tc["head_dim"]))
    writer.add_uint32(f"{arch}.rope.dimension_count", int(tc["qk_rope_head_dim"]))
    writer.add_float32(f"{arch}.rope.freq_base", float(tc.get("rope_theta", 10000.0)))
    writer.add_float32(f"{arch}.attention.compress_rope_freq_base", float(tc.get("compress_rope_theta", 160000.0)))
    rs = tc.get("rope_scaling") or {}
    if rs:
        writer.add_string(f"{arch}.rope.scaling.type", str(rs.get("rope_type", rs.get("type", "yarn"))))
        writer.add_float32(f"{arch}.rope.scaling.factor", float(rs.get("factor", 1.0)))
        writer.add_uint32(f"{arch}.rope.scaling.original_context_length", int(rs.get("original_max_position_embeddings", 0)))
        writer.add_float32(f"{arch}.rope.scaling.yarn_beta_fast", float(rs.get("beta_fast", 32.0)))
        writer.add_float32(f"{arch}.rope.scaling.yarn_beta_slow", float(rs.get("beta_slow", 1.0)))
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", float(tc.get("rms_norm_eps", 1e-20)))
    writer.add_uint32(f"{arch}.attention.q_lora_rank", int(tc["q_lora_rank"]))
    writer.add_uint32(f"{arch}.attention.output_group_count", int(tc["o_groups"]))
    writer.add_uint32(f"{arch}.attention.output_lora_rank", int(tc["o_lora_rank"]))
    writer.add_uint32(f"{arch}.attention.sliding_window", int(tc["sliding_window"]))
    writer.add_uint32(f"{arch}.attention.indexer.head_count", int(tc["index_n_heads"]))
    writer.add_uint32(f"{arch}.attention.indexer.key_length", int(tc["index_head_dim"]))
    writer.add_uint32(f"{arch}.attention.indexer.top_k", int(tc["index_topk"]))
    ratios = [int(x) for x in tc["compress_ratios"][:n_layer]]
    writer.add_array(f"{arch}.attention.compress_ratios", ratios)
    writer.add_array(f"{arch}.kv_source_layer_ids", [int(x) for x in tc["kv_source_layer_ids"]])
    writer.add_array(f"{arch}.index_source_layer_ids", [int(x) for x in tc["index_source_layer_ids"]])
    cand_src = tc.get("candidate_source_layer_id", -1)
    if cand_src is not None and int(cand_src) >= 0:
        writer.add_uint32(f"{arch}.attention.candidate_source_layer_id", int(cand_src))
        writer.add_uint32(f"{arch}.attention.candidate_topk_blocks", int(tc["candidate_topk_blocks"]))
        writer.add_uint32(f"{arch}.attention.candidate_block_size", int(tc["candidate_block_size"]))
    writer.add_uint32(f"{arch}.hyper_connection.count", int(tc["hc_mult"]))
    writer.add_uint32(f"{arch}.hyper_connection.sinkhorn_iterations", int(tc.get("hc_sinkhorn_iters", 20)))
    writer.add_float32(f"{arch}.hyper_connection.epsilon", float(tc.get("hc_eps", 1e-6)))
    writer.add_uint32(f"{arch}.expert_count", int(tc["n_routed_experts"]))
    writer.add_uint32(f"{arch}.expert_used_count", int(tc["num_experts_per_tok"]))
    writer.add_uint32(f"{arch}.expert_shared_count", int(tc.get("n_shared_experts", 1)))
    writer.add_uint32(f"{arch}.expert_feed_forward_length", int(tc["moe_intermediate_size"]))
    writer.add_float32(f"{arch}.expert_weights_scale", float(tc.get("routed_scaling_factor", 1.0)))
    writer.add_bool(f"{arch}.expert_weights_norm", bool(tc.get("norm_topk_prob", True)))
    writer.add_string(f"{arch}.expert_scoring_func", str(tc.get("scoring_func", "sqrtsoftplus")))
    writer.add_uint32(f"{arch}.expert_gating_func", 4)
    clamp = [float(tc.get("swiglu_limit", 10.0))] * n_layer
    writer.add_array(f"{arch}.swiglu_clamp_exp", clamp)
    writer.add_array(f"{arch}.swiglu_clamp_shexp", clamp)
    if tc.get("dspark_target_layer_ids"):
        writer.add_array(f"{arch}.dspark_target_layer_ids", [int(x) for x in tc["dspark_target_layer_ids"]])

    eg_layers = [int(x) for x in tc.get("engram_layer_ids", [])]
    if eg_layers:
        writer.add_bool(f"{arch}.engram.present", True)
        writer.add_array(f"{arch}.engram.layer_ids", eg_layers)
        writer.add_array(f"{arch}.engram.num_embeddings", [int(x) for x in tc["engram_num_embeddings"]])
        writer.add_uint32(f"{arch}.engram_head_dim", int(tc["engram_head_dim"]))
        writer.add_uint32(f"{arch}.engram_n_heads", int(tc["engram_n_heads"]))
        writer.add_uint32(f"{arch}.engram_max_ngram_size", int(tc["engram_max_ngram_size"]))
        writer.add_uint32(f"{arch}.engram_vocab_size", int(tc.get("engram_vocab_size", 16000000)))
        writer.add_uint32(f"{arch}.engram_compressed_vocab_size", int(tc.get("engram_compressed_vocab_size", 0)))
        writer.add_uint32(f"{arch}.engram_pad_token_id", int(tc.get("engram_pad_token_id", 2)))
        if engram_file:
            writer.add_string(f"{arch}.engram.file", engram_file)
        elif meta_reader is not None:
            add_kv_from_reader(writer, meta_reader, f"{arch}.engram.file")

    # Tokenizer KVs: prefer exact copy from --meta-from when supplied.
    if meta_reader is not None:
        for k in meta_reader.fields:
            if k.startswith("tokenizer."):
                add_kv_from_reader(writer, meta_reader, k)
    else:
        add_tokenizer_from_hf(writer, store, tc)


# --------------------------------------------------------------------------- Conversion per layer
def layer_gguf_tensor_count(tc: dict[str, Any], il: int) -> int:
    ratios = tc["compress_ratios"]
    kv_srcs = set(tc["kv_source_layer_ids"])
    idx_srcs = set(tc["index_source_layer_ids"])
    eg_layers = set(tc.get("engram_layer_ids", []))
    # Base: attn_norm, ffn_norm, sinks, q_a, q_a_norm, q_b, kv, kv_norm, o_a, o_b (10)
    #     + hc_attn_{fn,base,scale}, hc_ffn_{fn,base,scale} (6)
    #     + router, probs_b, sh_{gate,up,down}, exps_{gate,up,down} (8) = 24
    n = 24
    if il in kv_srcs:
        n += 4 + (1 if ratios[il] > 1 else 0)  # comp_kv, comp_norm, idx_k, idx_k_norm, (+ comp_gate)
    if il in idx_srcs:
        n += 2  # idx_q_b, idx_proj
    if il in eg_layers:
        n += 3  # engram_wkv, engram_q, engram_k
    return n


def add_typed_tensor(writer: gguf.GGUFWriter, name: str, arr_f32: np.ndarray, qtype: gguf.GGMLQuantizationType) -> None:
    if qtype == gguf.GGMLQuantizationType.F32:
        writer.add_tensor(name, np.ascontiguousarray(arr_f32, dtype=np.float32), raw_dtype=qtype)
    elif qtype == gguf.GGMLQuantizationType.F16:
        writer.add_tensor(name, np.ascontiguousarray(arr_f32, dtype=np.float16), raw_dtype=qtype)
    else:
        raw = quantize_tensor(arr_f32, qtype)
        writer.add_tensor(name, raw, raw_dtype=qtype)


def convert_layer(writer: gguf.GGUFWriter, store: SourceStore, tc: dict[str, Any],
                  block_size: tuple[int, int] | None, il: int,
                  dense_qtype: gguf.GGMLQuantizationType, vl_bias_out: np.ndarray | None,
                  used_shards: set[str] | None = None) -> None:
    t0 = time.time()
    p = f"layers.{il}."
    b = f"blk.{il}."
    n_expert = int(tc["n_routed_experts"])
    o_groups = int(tc["o_groups"])
    o_lora = int(tc["o_lora_rank"])
    kv_srcs = set(tc["kv_source_layer_ids"])
    idx_srcs = set(tc["index_source_layer_ids"])
    eg_layers = set(tc.get("engram_layer_ids", []))
    ratios = tc["compress_ratios"]

    # Track full shards touched for this layer (excluding giant engram.embed shards which use HTTP Range).
    layer_shards: set[str] = set()
    for suffix in ("attn_norm.weight", "ffn.experts.0.w1.weight"):
        if store.has(p + suffix):
            layer_shards.add(store.weight_map[p + suffix])

    # 1. Routed experts -> lossless MXFP4 repack
    for hf_proj, gg_name in (("w1", "ffn_gate_exps.weight"), ("w2", "ffn_down_exps.weight"), ("w3", "ffn_up_exps.weight")):
        stacked = None
        orig_cols = 0
        for eid in range(n_expert):
            wn = f"{p}ffn.experts.{eid}.{hf_proj}.weight"
            sn = f"{p}ffn.experts.{eid}.{hf_proj}.scale"
            wdtype, wshape, wdata = store.read_tensor(wn)
            sdtype, sshape, sdata = store.read_tensor(sn)
            if wdtype not in ("I8", "U8"):
                raise ValueError(f"{wn}: expected I8/U8 packed MXFP4, got {wdtype}")
            if sdtype not in ("F8_E8M0", "U8"):
                raise ValueError(f"{sn}: expected F8_E8M0/U8 scale, got {sdtype}")
            w_u8 = np.frombuffer(wdata, dtype=np.uint8).reshape(wshape)
            s_u8 = np.frombuffer(sdata, dtype=np.uint8).reshape(sshape)
            repacked = repack_mxfp4_np(w_u8, s_u8)
            if stacked is None:
                orig_cols = wshape[1] * 2
                stacked = np.empty((n_expert, repacked.shape[0], repacked.shape[1]), dtype=np.uint8)
            stacked[eid] = repacked
        assert stacked is not None
        writer.add_tensor(b + gg_name, stacked, raw_dtype=gguf.GGMLQuantizationType.MXFP4)

    # 2. 1D F32 norms, sinks, router bias, hyper-connection weights
    f32_map = [
        ("attn_norm.weight", "attn_norm.weight"),
        ("ffn_norm.weight", "ffn_norm.weight"),
        ("attn.attn_sink", "attn_sinks.weight"),
        ("attn.q_norm.weight", "attn_q_a_norm.weight"),
        ("attn.kv_norm.weight", "attn_kv_a_norm.weight"),
        ("ffn.gate.bias", "exp_probs_b.bias"),
        ("hc_attn_fn", "hc_attn_fn.weight"),
        ("hc_attn_base", "hc_attn_base.weight"),
        ("hc_attn_scale", "hc_attn_scale.weight"),
        ("hc_ffn_fn", "hc_ffn_fn.weight"),
        ("hc_ffn_base", "hc_ffn_base.weight"),
        ("hc_ffn_scale", "hc_ffn_scale.weight"),
    ]
    for hf_s, gg_s in f32_map:
        arr = store.read_as_f32(p + hf_s, block_size=block_size)
        writer.add_tensor(b + gg_s, arr, raw_dtype=gguf.GGMLQuantizationType.F32)

    if vl_bias_out is not None and store.has(p + "ffn.gate.bias_vl"):
        vl_bias_out[il] = store.read_as_f32(p + "ffn.gate.bias_vl")

    # 3. Router weight (BF16 -> DsModel promotes to F32 on upload)
    _rshape, rraw = store.read_bf16_raw(p + "ffn.gate.weight")
    writer.add_tensor(b + "ffn_gate_inp.weight", rraw, raw_dtype=gguf.GGMLQuantizationType.BF16)

    # 4. Dense attention & shared-expert projections (FP8 E4M3 or BF16 -> dense_qtype)
    dense_map = [
        ("attn.wq_a.weight", "attn_q_a.weight", None),
        ("attn.wq_b.weight", "attn_q_b.weight", None),
        ("attn.wkv.weight", "attn_kv.weight", None),
        ("attn.wo_a.weight", "attn_output_a.weight", (o_groups, o_lora, -1)),
        ("attn.wo_b.weight", "attn_output_b.weight", None),
        ("ffn.shared_experts.w1.weight", "ffn_gate_shexp.weight", None),
        ("ffn.shared_experts.w2.weight", "ffn_down_shexp.weight", None),
        ("ffn.shared_experts.w3.weight", "ffn_up_shexp.weight", None),
    ]
    for hf_s, gg_s, reshape in dense_map:
        arr = store.read_as_f32(p + hf_s, block_size=block_size)
        if reshape is not None:
            arr = arr.reshape(reshape)
        add_typed_tensor(writer, b + gg_s, arr, dense_qtype)

    # 5. KV-source compressor & indexer keys (kept BF16 so idx_k uploads as F16 as required by ds_compress)
    if il in kv_srcs:
        writer.add_tensor(b + "attn_compressor_norm.weight", store.read_as_f32(p + "attn.compressor.norm.weight"),
                          raw_dtype=gguf.GGMLQuantizationType.F32)
        writer.add_tensor(b + "indexer.k_norm.weight", store.read_as_f32(p + "attn.indexer.k_norm.weight"),
                          raw_dtype=gguf.GGMLQuantizationType.F32)
        for hf_s, gg_s in (("attn.compressor.wkv.weight", "attn_compressor_kv.weight"),
                           ("attn.indexer.wk.weight", "indexer.attn_k.weight")):
            arr = store.read_as_f32(p + hf_s, block_size=block_size)
            add_typed_tensor(writer, b + gg_s, arr, gguf.GGMLQuantizationType.BF16)
        if ratios[il] > 1:
            arr = store.read_as_f32(p + "attn.compressor.wgate.weight", block_size=block_size)
            add_typed_tensor(writer, b + "attn_compressor_gate.weight", arr, gguf.GGMLQuantizationType.BF16)

    # 6. Index-source query & weight projections (BF16)
    if il in idx_srcs:
        for hf_s, gg_s in (("attn.indexer.wq_b.weight", "indexer.attn_q_b.weight"),
                           ("attn.indexer.weights_proj.weight", "indexer.proj.weight")):
            arr = store.read_as_f32(p + hf_s, block_size=block_size)
            add_typed_tensor(writer, b + gg_s, arr, gguf.GGMLQuantizationType.BF16)

    # 7. Engram projection & gate weights (read via HTTP Range in --hf-repo mode to skip 100 GB embed tables!)
    if il in eg_layers:
        range_only = store.hf_dir is None
        arr_wkv = store.read_as_f32(p + "engram.wkv.weight", block_size=block_size, range_only=range_only)
        add_typed_tensor(writer, b + "engram_wkv.weight", arr_wkv, dense_qtype)
        # ds_model.cpp strictly requires engram_q / engram_k to be BF16.
        for hf_s, gg_s in (("engram.q_weight", "engram_q.weight"), ("engram.k_weight", "engram_k.weight")):
            _sh, raw = store.read_bf16_raw(p + hf_s, range_only=range_only)
            writer.add_tensor(b + gg_s, raw, raw_dtype=gguf.GGMLQuantizationType.BF16)

    if used_shards is not None:
        used_shards.update(layer_shards)
    else:
        store.release_shards(layer_shards)
    print(f"  layer {il:2d} converted in {time.time() - t0:.2f}s", flush=True)


# --------------------------------------------------------------------------- Engram metadata builder
def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def build_engram_meta_tensors(tc: dict[str, Any], meta_reader: gguf.GGUFReader | None) -> dict[str, tuple[np.ndarray, gguf.GGMLQuantizationType]] | None:
    """Return the 4 bnk Engram metadata tensors (engram_token_map/primes/offsets/multipliers).

    Accepts either an existing deepseek41 GGUF carrying those 4 tensors directly, or a newer llama.cpp/Unsloth
    GGUF carrying the `deepseek41.engram.token_map` KV array (computing primes/offsets/multipliers deterministically
    per DeepSeek's inference/engram.py).
    """
    eg_layers = [int(x) for x in tc.get("engram_layer_ids", [])]
    if not eg_layers:
        return None
    eg_meta_names = ("engram_token_map.weight", "engram_primes.weight", "engram_offsets.weight", "engram_multipliers.weight")
    if meta_reader is not None:
        tmap = {t.name: t for t in meta_reader.tensors}
        if all(n in tmap for n in eg_meta_names):
            return {n: (np.array(tmap[n].data, copy=True), tmap[n].tensor_type) for n in eg_meta_names}
        if "deepseek41.engram.token_map" in meta_reader.fields:
            tm = np.array(meta_reader.fields["deepseek41.engram.token_map"].contents(), dtype=np.int32)
            max_ngram = int(tc["engram_max_ngram_size"])
            n_heads = int(tc["engram_n_heads"])
            eg_vocab = int(tc.get("engram_vocab_size", 16000000))
            comp_vocab = int(tc.get("engram_compressed_vocab_size", 0)) or int(tm.max()) + 1
            seen: set[int] = set()
            primes_rows = []
            for _lid in eg_layers:
                row = []
                for _ in range(max_ngram - 1):
                    cur = eg_vocab - 1
                    for _ in range(n_heads):
                        cur += 1
                        while not _is_prime(cur) or cur in seen:
                            cur += 1
                        seen.add(cur)
                        row.append(cur)
                primes_rows.append(row)
            primes = np.array(primes_rows, dtype=np.int64)
            offsets = np.array([np.cumsum([0, *row[:-1]]) for row in primes_rows], dtype=np.int64)
            max_long = np.iinfo(np.int64).max
            mult_bound = max(1, (max_long // comp_vocab) // 2)
            mult_rows = []
            for lid in eg_layers:
                gen = np.random.default_rng(10007 * lid)
                vals = gen.integers(low=0, high=mult_bound, size=(max_ngram,), dtype=np.int64)
                mult_rows.append(vals * 2 + 1)
            mults = np.array(mult_rows, dtype=np.int64)
            # Sanity check against config's engram_num_embeddings
            want_rows = [int(x) for x in tc["engram_num_embeddings"]]
            for i, want in enumerate(want_rows):
                if int(primes[i].sum()) != want:
                    raise RuntimeError(f"Engram prime sum mismatch for layer {eg_layers[i]}: {int(primes[i].sum())} != {want}")
            return {
                "engram_token_map.weight": (tm, gguf.GGMLQuantizationType.I32),
                "engram_primes.weight": (primes, gguf.GGMLQuantizationType.I64),
                "engram_offsets.weight": (offsets, gguf.GGMLQuantizationType.I64),
                "engram_multipliers.weight": (mults, gguf.GGMLQuantizationType.I64),
            }
    return None


# --------------------------------------------------------------------------- Main driver
def shard_path(out_path: str, idx: int, total: int) -> str:
    if total == 1:
        return out_path
    p = Path(out_path)
    stem = p.stem
    return str(p.with_name(f"{stem}-{idx + 1:05d}-of-{total:05d}{p.suffix}"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert DeepSeek-V4.1-Flash safetensors to native MXFP4 GGUF")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-dir", help="Local directory containing HF config.json and safetensors")
    src.add_argument("--hf-repo", help="HuggingFace repo ID (e.g. deepseek-ai/DeepSeek-V4.1-Flash-1214)")
    ap.add_argument("--out", required=True, help="Output GGUF path (or base path when multi-shard)")
    ap.add_argument("--meta-from", default="", help="Copy tokenizer and Engram metadata from an existing deepseek41 GGUF")
    ap.add_argument("--engram-file", default="", help="Override deepseek41.engram.file metadata string")
    ap.add_argument("--dense-type", default="q8_0", choices=["q8_0", "bf16", "f16"], help="Quantization for FP8 dense matrices (default: q8_0)")
    ap.add_argument("--embed-type", default="q8_0", choices=["q8_0", "bf16", "f16"], help="Quantization for token_embd & output (default: q8_0)")
    ap.add_argument("--layers-per-shard", type=int, default=6, help="Layers per GGUF shard (0 = single file; default: 6 -> ~45 GB/shard)")
    ap.add_argument("--name", default="", help="Override general.name metadata")
    ap.add_argument("--vl-bias-out", default="", help="Optional output path for exp_probs_b_vl.f32 (vision routing bias)")
    ap.add_argument("--cache-dir", default="", help="Scratch directory for downloaded shards in --hf-repo mode")
    ap.add_argument("--delete-shards", action="store_true", help="Delete each downloaded safetensors shard immediately after conversion")
    ap.add_argument("--resume", action="store_true", help="Skip output GGUF shards that already exist")
    ap.add_argument("--token", default="", help="HuggingFace token (or set HF_TOKEN)")
    args = ap.parse_args()

    if args.hf_repo and not args.cache_dir:
        args.cache_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), ".ds41-shard-cache")

    store = SourceStore(args.hf_dir, args.hf_repo, args.cache_dir or None, args.delete_shards, args.token or None)
    cfg = store.config
    tc = cfg.get("text_config", cfg)
    n_layer = int(tc["num_hidden_layers"])
    n_expert = int(tc["n_routed_experts"])
    qc = cfg.get("quantization_config") or {}
    wbs = qc.get("weight_block_size")
    block_size = (int(wbs[0]), int(wbs[1])) if isinstance(wbs, list) and len(wbs) == 2 else None
    dense_qtype = parse_qtype(args.dense_type)
    embed_qtype = parse_qtype(args.embed_type)
    meta_reader = gguf.GGUFReader(args.meta_from) if args.meta_from else None
    model_name = args.name or (args.hf_repo.split("/")[-1] if args.hf_repo else Path(args.hf_dir).name) + "-MXFP4"

    # Plan shards
    if args.layers_per_shard <= 0 or args.layers_per_shard >= n_layer:
        shard_layers = [list(range(n_layer))]
    else:
        shard_layers = [list(range(i, min(n_layer, i + args.layers_per_shard))) for i in range(0, n_layer, args.layers_per_shard)]
    n_shards = len(shard_layers)

    # Count total tensors across all shards (for split.tensors.count)
    eg_meta = build_engram_meta_tensors(tc, meta_reader)
    has_eg_meta = eg_meta is not None
    if tc.get("engram_layer_ids") and not has_eg_meta:
        raise RuntimeError(
            "Model config enables Engram layers, which require engram_token_map/primes/offsets/multipliers. "
            "Pass --meta-from pointing to an existing deepseek41 GGUF shard 1."
        )
    total_tensors = 3 + (4 if has_eg_meta else 0) + sum(layer_gguf_tensor_count(tc, il) for il in range(n_layer))

    vl_bias = np.zeros((n_layer, n_expert), dtype=np.float32) if args.vl_bias_out else None
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    print(f"Converting {model_name}: {n_layer} layers, {n_expert} experts (MXFP4), dense={args.dense_type}, "
          f"embed={args.embed_type}, {n_shards} GGUF shard(s), {total_tensors} tensors", flush=True)

    for s_idx, layers in enumerate(shard_layers):
        dst = shard_path(args.out, s_idx, n_shards)
        if args.resume and os.path.isfile(dst):
            print(f"[shard {s_idx + 1}/{n_shards}] exists, skipping: {dst}", flush=True)
            if vl_bias is not None:
                for il in layers:
                    if store.has(f"layers.{il}.ffn.gate.bias_vl"):
                        vl_bias[il] = store.read_as_f32(f"layers.{il}.ffn.gate.bias_vl", range_only=True)
            continue
        tmp = dst + ".tmp"
        print(f"[shard {s_idx + 1}/{n_shards}] writing {dst} (layers {layers[0]}-{layers[-1]})", flush=True)
        writer = gguf.GGUFWriter(tmp, arch="deepseek41")
        if n_shards > 1:
            writer.add_uint16("split.no", s_idx)
            writer.add_uint16("split.count", n_shards)
            writer.add_int32("split.tensors.count", total_tensors)

        shard_used: set[str] = set()
        if s_idx == 0:
            write_model_metadata(writer, store, model_name, meta_reader, args.engram_file or None)
            if eg_meta is not None:
                for name, (arr, qtype) in eg_meta.items():
                    writer.add_tensor(name, arr, raw_dtype=qtype)
            emb_shard = store.weight_map["embed.weight"]
            if layers:
                store.prefetch_shard(store.weight_map[f"layers.{layers[0]}.ffn.experts.0.w1.weight"])
            emb = store.read_as_f32("embed.weight", block_size=block_size)
            add_typed_tensor(writer, "token_embd.weight", emb, embed_qtype)
            del emb
            shard_used.add(emb_shard)

        for li, il in enumerate(layers):
            # Prefetch up to 2 upcoming layer shards while converting current layer
            for ahead in (1, 2):
                nxt_il = il + ahead
                if nxt_il < n_layer:
                    k = f"layers.{nxt_il}.ffn.experts.0.w1.weight"
                    if store.has(k):
                        store.prefetch_shard(store.weight_map[k])
                elif nxt_il == n_layer and store.has("head.weight"):
                    store.prefetch_shard(store.weight_map["head.weight"])
            convert_layer(writer, store, tc, block_size, il, dense_qtype, vl_bias, used_shards=shard_used)

        if s_idx == n_shards - 1:
            head_shards = {store.weight_map["norm.weight"], store.weight_map["head.weight"]}
            writer.add_tensor("output_norm.weight", store.read_as_f32("norm.weight"), raw_dtype=gguf.GGMLQuantizationType.F32)
            out_w = store.read_as_f32("head.weight", block_size=block_size)
            add_typed_tensor(writer, "output.weight", out_w, embed_qtype)
            del out_w
            shard_used.update(head_shards)

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        os.replace(tmp, dst)
        store.release_shards(shard_used)
        gb = os.path.getsize(dst) / 1073741824.0
        print(f"[shard {s_idx + 1}/{n_shards}] done: {dst} ({gb:.2f} GiB)", flush=True)
        del writer
        gc.collect()

    if vl_bias is not None:
        os.makedirs(os.path.dirname(os.path.abspath(args.vl_bias_out)), exist_ok=True)
        vl_bias.tofile(args.vl_bias_out)
        print(f"wrote vision routing bias: {args.vl_bias_out} ({vl_bias.nbytes} bytes)", flush=True)

    if store._dl_pool is not None:
        store._dl_pool.shutdown(wait=True)
    if args.delete_shards and args.cache_dir and os.path.isdir(args.cache_dir):
        shutil.rmtree(args.cache_dir, ignore_errors=True)

    print("conversion complete!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
